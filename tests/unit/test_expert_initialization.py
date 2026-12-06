"""Check knowledge transfer, optimizer migration, paired births and real notebook checkpoint replay."""

import ast
import copy
import json
from itertools import groupby
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import nbformat
import pandas as pd
import pytest
import torch
from scipy.optimize import linear_sum_assignment

from cafl4ds.models.vit import MoEMlp
from scripts.expert_initialization import POLICIES, capture_birth_inputs, resize_experts

from . import test_moe_router_dino_notebook as base_tests
from . import test_moe_router_online_clustering_notebook as online_tests

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_expert_initialization_comparison.ipynb"
SETTINGS = {
    "noise_scale": 0.02,
    "teacher_temperature": 10.0,
    "distill_steps": 30,
    "distill_lr": 0.005,
    "distill_tokens": 8,
}


def test_notebook_is_valid_and_unexecuted() -> None:
    """Validate the deliverable and every code cell without datasets or teacher downloads."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.execution_count is None and not cell.outputs
    source = "\n".join(cell.source for cell in notebook.cells)
    assert "outputs/moe-expert-initialization" in source
    assert "notebook_code_sha256" in source
    assert "extra_child_optimizer_updates" in source


def small_model(policy: str) -> tuple[torch.nn.Module, torch.optim.AdamW, torch.Tensor]:
    """Create and train two real full-mixture layers so survivor and moment checks are nontrivial."""
    torch.manual_seed(9)
    model = torch.nn.Module()
    model.encoder = torch.nn.Module()
    model.encoder.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for block in model.encoder.blocks:
        block.mlp = MoEMlp(4, 8, num_experts=2, top_k=2, router_noise_std=0.0)
    model.online_spec = {"initialization": policy, "birth_seed": 13}
    model.adaptive_state = {"updates": 7, "recipe": {"centers": [[-0.5, 0], [4, 0], [3.8, 0]]}}
    inputs = torch.randn(2, 7, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss = sum(block.mlp(inputs).features.square().mean() for block in model.encoder.blocks)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return model, optimizer, inputs


@pytest.mark.parametrize("policy", POLICIES)
def test_birth_transfers_correct_weights_without_mutating_survivors(  # noqa: C901 - verify all migration invariants together.
    policy: str,
) -> None:
    """Compare actual tensors and AdamW states, including exact function preservation for parent copies."""
    model, optimizer, inputs = small_model(policy)
    layers = [block.mlp for block in model.encoder.blocks]
    experts = [list(layer.experts) for layer in layers]
    values = [[copy.deepcopy(expert.state_dict()) for expert in bank] for bank in experts]
    old_outputs = [layer(inputs).features.detach().clone() for layer in layers]
    old_states = {p: copy.deepcopy(state) for p, state in optimizer.state.items()}
    model._birth_inputs = {block: inputs[:, 1:].reshape(-1, 4).clone() for block in [0, 1]}
    rng = torch.random.get_rng_state().clone()
    audit = resize_experts(model, [0, 1], [0, 1, 0], optimizer, 0, [[0, 0], [4, 0]], SETTINGS)
    torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
    donor = 1 if policy in {"nearest", "distill"} else 0
    assert audit["donor_index"] == donor
    for block, layer in enumerate(layers):
        for index, original in enumerate(experts[block]):
            assert layer.experts[index] is original
            for key, tensor in values[block][index].items():
                torch.testing.assert_close(original.state_dict()[key], tensor, rtol=0, atol=0)
            for parameter in original.parameters():
                for key, tensor in old_states[parameter].items():
                    torch.testing.assert_close(optimizer.state[parameter][key], tensor, rtol=0, atol=0)
        child = layer.experts[-1]
        for old, new in zip(experts[block][donor].parameters(), child.parameters(), strict=True):
            assert old.data_ptr() != new.data_ptr()
            if policy in {"parent", "nearest", "parent_moments"}:
                torch.testing.assert_close(old, new, rtol=0, atol=0)
            if policy == "parent_moments":
                for key, tensor in old_states[old].items():
                    torch.testing.assert_close(optimizer.state[new][key], tensor, rtol=0, atol=0)
                    assert optimizer.state[new][key].data_ptr() != tensor.data_ptr()
            else:
                assert new not in optimizer.state
        if policy in {"random", "parent_noise"}:
            assert any(
                not torch.equal(a, b) for a, b in zip(child.parameters(), experts[block][0].parameters(), strict=True)
            )
        if policy in {"parent", "parent_moments"}:
            torch.testing.assert_close(layer(inputs).features, old_outputs[block], rtol=1e-5, atol=1e-7)
        router_state = optimizer.state[layer.router.weight]
        torch.testing.assert_close(router_state["exp_avg"][-1], torch.zeros_like(layer.router.weight[-1]))
    assert {id(p) for p in optimizer.param_groups[0]["params"]} == {id(p) for p in model.parameters()}
    if policy == "distill":
        assert audit["distill_optimizer_updates"] == 60
        assert audit["distill_loss_after"] < audit["distill_loss_before"]
        assert sum(audit["teacher_weights"]) == pytest.approx(1)
        assert all(weight > 0 for weight in audit["teacher_weights"])
    else:
        assert audit["distill_optimizer_updates"] == 0
    # Migration must also support an actual subsequent main optimizer update.
    loss = sum(layer(inputs).features.square().mean() for layer in layers)
    loss.backward()
    optimizer.step()


def test_capture_excludes_cls_bounds_tokens_and_removes_hooks_on_failure() -> None:
    """Use identifiable tokens to reject CLS leakage, graph retention and stale hooks."""
    model, _optimizer, _inputs = small_model("distill")
    inputs = torch.arange(2 * 7 * 4, dtype=torch.float32).reshape(2, 7, 4).requires_grad_()
    with torch.no_grad():
        inputs[:, 0] = -1000
    layer = model.encoder.blocks[0].mlp
    with pytest.raises(RuntimeError, match="intentional"), capture_birth_inputs(model, [0], 5) as captured:
        layer(inputs)
        assert len(captured[0]) == 5 and not captured[0].requires_grad
        assert captured[0].min() >= 0
        raise RuntimeError("intentional")
    assert not layer._forward_pre_hooks
    with capture_birth_inputs(model, [0], 5, enabled=False) as captured:
        layer(inputs)
    assert not captured


def test_shape_restore_never_distills_or_requires_birth_data() -> None:
    """Resuming a larger architecture must not train children before checkpoint tensors are loaded."""
    model, _optimizer, _inputs = small_model("distill")
    audit = resize_experts(model, [0, 1], [0, 1, 0, 0], settings=SETTINGS)
    assert audit["distill_optimizer_updates"] == 0
    assert len(model.encoder.blocks[0].mlp.experts) == 4


@pytest.fixture
def initialization_namespace(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Load the notebook's actual functions, including its GMM and train loop, without running data cells."""
    monkeypatch.setattr(base_tests, "NOTEBOOK", NOTEBOOK)
    namespace: dict[str, Any] = base_tests.dino_notebook.__wrapped__()  # type: ignore[attr-defined]
    namespace.update(
        groupby=groupby,
        linear_sum_assignment=linear_sum_assignment,
        novelty_quantile=0.95,
        cluster_seed=13,
        cluster_n_init=1,
        enabled_methods=["gmm_dynamic"],
        reuse_settings=SETTINGS.copy(),
        capture_birth_inputs=capture_birth_inputs,
        resize_experts=resize_experts,
    )
    return namespace


@pytest.mark.parametrize(
    ("policy", "birth_step"), [*((policy, 1) for policy in POLICIES), ("distill", 2), ("parent_moments", 2)]
)
def test_real_training_with_a_birth_and_exact_resume(
    initialization_namespace: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    birth_step: int,
) -> None:
    """Exercise real reconstruction gradients, GMM splits, child initialization and optimizer replay."""
    original = online_tests.method_model

    def make_model(namespace: dict[str, Any], _algorithm: str) -> torch.nn.Module:
        model = original(namespace, "gmm_dynamic")
        model.online_spec.update(name=policy, initialization=policy, birth_seed=13)
        model.adaptive_state["settings"].update(
            allow_pruning=False,
            structure_start=birth_step,
            structure_interval=1,
            cooldown_steps=1,
            patience=1,
            split_mass=0.0,
            split_trace=0.0,
        )
        return model

    monkeypatch.setattr(online_tests, "method_model", make_model)
    online_tests.test_actual_training_loop_with_phase_shifts_and_resume(initialization_namespace, tmp_path, policy)
    events = pd.read_csv(tmp_path / "seed_13" / policy / "adaptive_events.csv")
    assert events.action.tolist() == ["split"]
    assert events.initialization.tolist() == [policy]
    if policy == "distill":
        assert events.distill_optimizer_updates.iloc[0] > 0


def test_pairing_audit_rejects_changed_capacity_and_missing_birth(
    initialization_namespace: dict[str, Any], tmp_path: Path
) -> None:
    """Ensure real saved files cannot silently support a comparison with different growth schedules."""
    audit = initialization_namespace["audit_initialization_pairing"]
    for method in ["parent", "random"]:
        folder = tmp_path / "seed_13" / method
        folder.mkdir(parents=True)
        pd.DataFrame({"global_step": [1], "trained_experts": [2], "active_experts": [3]}).to_csv(
            folder / "adaptive_steps.csv", index=False
        )
        pd.DataFrame({"global_step": [1], "sha256": ["same"]}).to_csv(folder / "pairing_fingerprints.csv", index=False)
    assert audit(tmp_path, ["parent", "random"], [13]).births.tolist() == [0, 0]
    pd.DataFrame({"global_step": [1], "trained_experts": [2], "active_experts": [4]}).to_csv(
        tmp_path / "seed_13/random/adaptive_steps.csv", index=False
    )
    with pytest.raises(ValueError, match="capacity"):
        audit(tmp_path, ["parent", "random"], [13])


def test_pairwise_report_uses_only_common_seeds_and_correct_direction(initialization_namespace: dict[str, Any]) -> None:
    """Check differences against a hand-calculated reference, including lower-is-better metrics."""
    rows = []
    for arm, seed, accuracy in [("parent", 13, 70), ("nearest", 13, 75), ("nearest", 99, 100)]:
        rows.append(
            {
                "arm": arm,
                "seed": seed,
                "linear_accuracy_pct": accuracy,
                "knn_accuracy_pct": accuracy,
                "masked_rgb_mse": 1 / accuracy,
                "rankme": accuracy,
                "forgetting_pp": 100 - accuracy,
                "regime_exit_accuracy_pct": accuracy,
            }
        )
    result = initialization_namespace["paired_initialization_effects"](pd.DataFrame(rows), "parent")
    assert result.paired_seeds.eq(1).all()
    assert result.set_index("metric").loc["linear_accuracy_pct", "improvement"] == 5
    assert result.improvement.gt(0).all()
    assert result.ci95_low.isna().all()


def test_split_schedules_match_across_all_policies(initialization_namespace: dict[str, Any]) -> None:
    """Verify the actual GMM chooses identical parents even after different child weights and updates."""
    ns = initialization_namespace
    torch.manual_seed(21)
    raw = torch.randn(2, 8, 27)
    events = []
    for policy in POLICIES:
        model = online_tests.method_model(ns, "gmm_dynamic")
        model.online_spec.update(initialization=policy, birth_seed=13)
        model.adaptive_state["settings"].update(
            allow_pruning=False,
            structure_start=1,
            structure_interval=1,
            cooldown_steps=1,
            patience=1,
            split_mass=0.0,
            split_trace=0.0,
        )
        model._birth_inputs = {
            block: torch.randn(8, model.encoder.blocks[block].mlp.router.in_features) for block in ns["moe_blocks"]
        }
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        _stats, event = ns["update_online_method"](model, optimizer, raw, 1, torch.ones(2) / 2)
        events.append({key: event[key] for key in ["global_step", "component_id", "child_id", "before", "after"]})
    assert all(event == events[0] for event in events)


def test_saved_result_report_renders_all_strategies(
    initialization_namespace: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute the actual reporting cell on complete synthetic CSVs, including its PNG/SVG exports."""
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    methods = pd.DataFrame(
        [{"name": policy, "label": policy, "initialization": policy, "num_experts": 4} for policy in POLICIES]
    )
    methods.to_csv(tmp_path / "methods_and_baselines.csv", index=False)
    (tmp_path / "protocol.json").write_text(
        json.dumps({"protocol": {"initialization_settings": SETTINGS, "seeds": [13, 42], "moe_blocks": [0, 1]}}),
        encoding="utf-8",
    )
    phases = pd.DataFrame(
        {"regime": ["daytime", "dawn/dusk", "night"], "start_batch": [0, 2, 4], "end_batch": [2, 4, 6]}
    )
    phases.to_csv(tmp_path / "stream_phases.csv", index=False)
    measurements, capacities = [], []
    for policy in POLICIES:
        for seed in [13, 42]:
            folder = tmp_path / f"seed_{seed}" / policy
            folder.mkdir(parents=True)
            capacity = pd.DataFrame(
                {
                    "global_step": [1, 2, 3, 4, 5, 6],
                    "trained_experts": [4, 4, 5, 5, 5, 5],
                    "active_experts": [4, 5, 5, 5, 5, 5],
                }
            )
            capacity.to_csv(folder / "adaptive_steps.csv", index=False)
            capacities.append(capacity.assign(arm=policy, seed=seed))
            pd.DataFrame({"global_step": [1, 6], "sha256": ["first", "last"]}).to_csv(
                folder / "pairing_fingerprints.csv", index=False
            )
            pd.DataFrame(
                [
                    {
                        "global_step": 2,
                        "action": "split",
                        "component_id": 0,
                        "child_id": 4,
                        "before": 4,
                        "after": 5,
                        "birth_seconds": 0.1,
                        "distill_optimizer_updates": 20 if policy == "distill" else 0,
                        "distill_tokens": 512 if policy == "distill" else 0,
                    }
                ]
            ).to_csv(folder / "adaptive_events.csv", index=False)
            for regime in ["all", "daytime", "dawn/dusk", "night"]:
                for step in [0, 2, 4, 6]:
                    measurements.append(
                        {
                            "arm": policy,
                            "seed": seed,
                            "regime": regime,
                            "global_step": step,
                            "linear_accuracy": 0.5 + step / 100,
                            "knn_accuracy": 0.4 + step / 100,
                            "masked_rgb_mse": 0.1,
                            "rankme": 8.0,
                            "active_experts": 4 if step == 0 else 5,
                        }
                    )
    pd.DataFrame(measurements).to_csv(tmp_path / "external_metrics_by_step.csv", index=False)
    pd.DataFrame(measurements).to_csv(tmp_path / "training_metrics_by_step.csv", index=False)
    pd.concat(capacities).to_csv(tmp_path / "online_capacity_history.csv", index=False)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    report = next("".join(cell["source"]) for cell in notebook["cells"] if cell["id"] == "reuse-report")
    report = report.replace("report_run_dir = None", f"report_run_dir = {str(tmp_path)!r}")
    exec(compile(report, str(NOTEBOOK), "exec"), initialization_namespace)  # noqa: S102
    directory = tmp_path / "initialization_report"
    assert len(pd.read_csv(directory / "first_pass_per_seed.csv")) == 12
    assert pd.read_csv(directory / "compute_costs_per_seed.csv").extra_child_optimizer_updates.sum() == 40
    assert (directory / "held_out_initialization_metrics.png").stat().st_size > 1000
    assert (directory / "training_seen_initialization_metrics.svg").stat().st_size > 1000
