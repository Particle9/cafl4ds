"""Initialize new online MoE experts while preserving existing parameters and optimizer state."""

import copy
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from time import perf_counter
from typing import Any

import torch
import torch.nn.functional as F

POLICIES = ("random", "parent", "nearest", "parent_noise", "parent_moments", "distill")


@contextmanager
def capture_birth_inputs(
    model: torch.nn.Module, blocks: Sequence[int], limit: int, enabled: bool = True
) -> Iterator[dict[int, torch.Tensor]]:
    """Retain a bounded deterministic sample of current-batch patch tokens, without CLS or a graph."""
    captured: dict[int, torch.Tensor] = {}

    def capture(block: int, _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        tokens = inputs[0].detach()[:, 1:].reshape(-1, inputs[0].shape[-1])
        if len(tokens) > limit:
            indices = torch.linspace(0, len(tokens) - 1, limit, device=tokens.device).long()
            tokens = tokens[indices]
        captured[block] = tokens.clone()

    hooks = []
    try:
        if enabled:
            if limit < 1:
                raise ValueError("The birth-token limit must be positive.")
            for block in blocks:
                hooks.append(model.encoder.blocks[block].mlp.register_forward_pre_hook(partial(capture, block)))
        yield captured
    finally:
        for hook in hooks:
            hook.remove()


def distill_child(
    child: torch.nn.Module,
    teachers: Sequence[torch.nn.Module],
    weights: torch.Tensor,
    tokens: torch.Tensor,
    steps: int,
    learning_rate: float,
) -> dict[str, float | int]:
    """Fit only the child to frozen teacher outputs on already observed hidden tokens."""
    modes = [(module, module.training) for root in [child, *teachers] for module in root.modules()]
    try:
        for root in [child, *teachers]:
            root.eval()
        with torch.no_grad():
            target = sum(weight * teacher(tokens) for weight, teacher in zip(weights, teachers, strict=True))
            before = float(F.mse_loss(child(tokens), target))
            best_loss, best_state = before, copy.deepcopy(child.state_dict())
        with torch.enable_grad():
            optimizer = torch.optim.AdamW(child.parameters(), lr=learning_rate, weight_decay=0.0)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(child(tokens), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite child distillation loss.")
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    candidate_loss = float(F.mse_loss(child(tokens), target))
                    if math.isfinite(candidate_loss) and candidate_loss < best_loss:
                        best_loss, best_state = candidate_loss, copy.deepcopy(child.state_dict())
            optimizer.zero_grad(set_to_none=True)
        child.load_state_dict(best_state)
        with torch.no_grad():
            after = float(F.mse_loss(child(tokens), target))
        return {"loss_before": before, "loss_after": after, "tokens": len(tokens), "steps": steps}
    finally:
        for module, training in modes:
            module.training = training


@torch.no_grad()  # type: ignore[misc]  # Torch has no stubs in the pre-commit mypy environment.
def resize_experts(  # noqa: C901 - expert, router and optimizer migration must remain coordinated.
    model: torch.nn.Module,
    blocks: Sequence[int],
    mapping: list[int],
    optimizer: torch.optim.Optimizer | None = None,
    split_parent: int | None = None,
    source_centers: Any = None,  # noqa: ANN401 - accept notebook NumPy arrays or nested lists.
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a birth policy to a single appended child; shape-only checkpoint restores simply clone."""
    settings = settings or {}
    policy = model.online_spec.get("initialization", "parent") if optimizer is not None else "parent"
    if policy not in POLICIES:
        raise ValueError(f"Unknown expert initialization: {policy}")
    birth = split_parent is not None and optimizer is not None
    donor = 0 if split_parent is None else split_parent
    weights = None
    if birth:
        count = len(model.encoder.blocks[blocks[0]].mlp.experts)
        if mapping != [*range(count), split_parent]:
            raise ValueError("Initialization experiments require exactly one appended child.")
        if policy in {"nearest", "distill"}:
            centers = torch.as_tensor(source_centers, dtype=torch.float64)
            target = centers.new_tensor(model.adaptive_state["recipe"]["centers"][-1])
            distances = (centers - target).square().sum(-1)
            donor = int(distances.argmin())
            temperature = settings.get("teacher_temperature", 1.0)
            if temperature <= 0:
                raise ValueError("Teacher temperature must be positive.")
            weights = (-distances / temperature).softmax(-1)
    started = perf_counter()
    routers: list[tuple[torch.Tensor, torch.Tensor]] = []
    child_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    details: list[dict[str, float | int]] = []
    for block in blocks:
        layer = model.encoder.blocks[block].mlp
        old_router, old_experts = layer.router, list(layer.experts)
        seen, experts = set(), []
        for index in mapping:
            experts.append(copy.deepcopy(old_experts[index]) if index in seen else old_experts[index])
            seen.add(index)
        if birth:
            child = copy.deepcopy(old_experts[donor])
            parameter = next(child.parameters())
            # A local seed makes births independent of evaluation and distillation RNG consumption.
            devices = [parameter.device.index] if parameter.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(
                    int(model.online_spec.get("birth_seed", 0))
                    + 1000003 * int(model.adaptive_state.get("updates", 0))
                    + 10007 * block
                )
                if policy == "random":
                    for module in child.modules():
                        if isinstance(module, torch.nn.Linear):
                            module.reset_parameters()
                elif policy == "parent_noise":
                    scale = settings.get("noise_scale", 0.02)
                    for value in child.parameters():
                        rms = value.square().mean().sqrt().clamp_min(1e-8)
                        value.add_(torch.randn_like(value) * rms * scale)
            if policy == "distill":
                if weights is None:
                    raise ValueError("Distillation requires teacher weights.")
                tokens = model._birth_inputs[block]
                details.append(
                    distill_child(
                        child,
                        old_experts,
                        weights.to(tokens),
                        tokens,
                        settings.get("distill_steps", 10),
                        settings.get("distill_lr", 1e-4),
                    )
                )
            experts[-1] = child
            child_pairs.extend(zip(old_experts[donor].parameters(), child.parameters(), strict=True))
        with torch.random.fork_rng(devices=[]):
            router = torch.nn.Linear(old_router.in_features, len(mapping)).to(old_router.weight)
        rows = torch.as_tensor(mapping, device=old_router.weight.device)
        router.weight.copy_(old_router.weight[rows])
        router.bias.copy_(old_router.bias[rows])
        if split_parent is not None:
            for row, old in enumerate(mapping):
                if old == split_parent:
                    router.bias[row] -= math.log(2)
        layer.experts, layer.router = torch.nn.ModuleList(experts), router
        layer.num_experts = layer.top_k = len(mapping)
        routers.extend([(old_router.weight, router.weight), (old_router.bias, router.bias)])
    if optimizer is not None:
        if len(optimizer.param_groups) != 1:
            raise ValueError("The comparison expects a single optimizer parameter group.")
        old_state = dict(optimizer.state)
        parameters = list(model.parameters())
        optimizer.param_groups[0]["params"] = parameters
        optimizer.state.clear()
        for parameter in parameters:
            if parameter in old_state:
                optimizer.state[parameter] = old_state[parameter]
        for old, new in routers:
            if old not in old_state:
                continue
            restored = {}
            for key, value in old_state[old].items():
                if torch.is_tensor(value) and value.shape == old.shape:
                    migrated, seen = torch.zeros_like(new), set()
                    for row, index in enumerate(mapping):
                        if index not in seen:
                            migrated[row].copy_(value[index])
                        seen.add(index)
                    restored[key] = migrated
                else:
                    restored[key] = copy.deepcopy(value)
            optimizer.state[new] = restored
        if birth and policy == "parent_moments":
            for old, new in child_pairs:
                if old in old_state:
                    optimizer.state[new] = copy.deepcopy(old_state[old])
    return {
        "initialization": policy,
        "donor_index": donor,
        "teacher_weights": None if weights is None else weights.tolist(),
        "birth_seconds": perf_counter() - started,
        "distill_optimizer_updates": sum(row["steps"] for row in details),
        "distill_tokens": sum(row["tokens"] for row in details),
        "distill_loss_before": None if not details else sum(row["loss_before"] for row in details) / len(details),
        "distill_loss_after": None if not details else sum(row["loss_after"] for row in details) / len(details),
    }
