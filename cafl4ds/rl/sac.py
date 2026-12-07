"""TorchRL Asymmetric Soft Actor-Critic (SAC) for sample-efficient continual adaptation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from tensordict import TensorDict
from tensordict.nn import InteractionType, TensorDictModule
from torch import nn
from torchrl.data import Bounded, LazyTensorStorage, ReplayBuffer
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import SACLoss, SoftUpdate, ValueEstimators


class SquashedGaussianActorNet(nn.Module):  # type: ignore[misc]
    """Lean 2-layer MLP mapping strictly online features to ``TanhNormal(low=0, high=1)`` params."""

    def __init__(self, obs_dim: int, hidden_dim: int = 64) -> None:
        """Build the SAC actor network."""
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden_dim, 2)
        nn.init.orthogonal_(self.head.weight, gain=0.05)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(loc, scale)`` for ``TanhNormal(low=0.0, high=1.0)``."""
        raw = self.head(self.backbone(obs))
        loc = raw[..., :1].clamp(-4.0, 4.0)
        scale = F.softplus(raw[..., 1:]).clamp(1e-2, 2.0)
        return loc, scale


class AsymmetricQNet(nn.Module):  # type: ignore[misc]
    """Training-time Q-network reading privileged ``critic_obs`` + scalar ``action``."""

    def __init__(self, critic_obs_dim: int, action_dim: int = 1, hidden_dim: int = 64) -> None:
        """Build the Q-value MLP."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(critic_obs_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        last = self.net[-1]
        assert isinstance(last, nn.Linear)  # noqa: S101
        nn.init.orthogonal_(last.weight, gain=0.1)
        nn.init.zeros_(last.bias)

    def forward(self, critic_obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Estimate ``Q(critic_obs, action)`` with shape ``[*, 1]``."""
        x = torch.cat([critic_obs, action], dim=-1)
        return cast(torch.Tensor, self.net(x))


@dataclass
class SACBundle:
    """Container holding TorchRL asymmetric SAC modules, optimizers, and replay buffer."""

    actor: ProbabilisticActor
    loss_module: SACLoss
    target_updater: SoftUpdate
    replay_buffer: ReplayBuffer
    actor_opt: torch.optim.Adam
    qvalue_opt: torch.optim.Adam
    alpha_opt: torch.optim.Adam
    min_alpha: float | None = None


def build_asymmetric_sac(
    obs_dim: int,
    critic_obs_dim: int,
    hidden_dim: int = 64,
    gamma: float = 0.998,
    tau: float = 0.005,
    alpha_init: float = 0.2,
    min_alpha: float | None = 0.05,
    target_entropy: float = -1.0,
    lr: float = 3e-4,
    buffer_size: int = 60_000,
    batch_size: int = 128,
    device: torch.device | str = "cpu",
) -> SACBundle:
    """Assemble TorchRL asymmetric SAC (deployable holdout-free actor + privileged twin Q-critics)."""
    dev = torch.device(device)
    policy_module = TensorDictModule(
        SquashedGaussianActorNet(obs_dim=obs_dim, hidden_dim=hidden_dim).to(dev),
        in_keys=["observation"],
        out_keys=["loc", "scale"],
    )
    action_spec = Bounded(low=0.0, high=1.0, shape=(1,), dtype=torch.float32, device=dev)
    actor = ProbabilisticActor(
        module=policy_module,
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=TanhNormal,
        distribution_kwargs={"low": 0.0, "high": 1.0},
        spec=action_spec,
        return_log_prob=False,
        default_interaction_type=InteractionType.RANDOM,
    )
    qvalue = ValueOperator(
        module=AsymmetricQNet(critic_obs_dim=critic_obs_dim, action_dim=1, hidden_dim=hidden_dim).to(dev),
        in_keys=["critic_obs", "action"],
        out_keys=["state_action_value"],
    )
    loss_module = SACLoss(
        actor_network=actor,
        qvalue_network=qvalue,
        num_qvalue_nets=2,
        loss_function="smooth_l1",
        delay_qvalue=True,
        alpha_init=alpha_init,
        min_alpha=min_alpha,
        target_entropy=target_entropy,
        action_spec=action_spec,
    )
    loss_module.make_value_estimator(ValueEstimators.TD0, gamma=gamma)
    target_updater = SoftUpdate(loss_module, eps=1.0 - tau)

    actor_params = list(loss_module.actor_network_params.flatten_keys().values())
    qvalue_params = list(loss_module.qvalue_network_params.flatten_keys().values())
    alpha_params = [loss_module.log_alpha]

    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(max_size=buffer_size, device=dev),
        batch_size=batch_size,
    )
    return SACBundle(
        actor=actor,
        loss_module=loss_module,
        target_updater=target_updater,
        replay_buffer=replay_buffer,
        actor_opt=torch.optim.Adam(actor_params, lr=lr),
        qvalue_opt=torch.optim.Adam(qvalue_params, lr=lr),
        alpha_opt=torch.optim.Adam(alpha_params, lr=lr),
        min_alpha=min_alpha,
    )


def sac_update_steps(
    bundle: SACBundle,
    num_updates: int = 40,
    min_buffer_size: int = 256,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Run ``num_updates`` off-policy SAC gradient steps from ``bundle.replay_buffer``."""
    if len(bundle.replay_buffer) < min_buffer_size:
        alpha_val = float(bundle.loss_module.log_alpha.exp().item())
        return {"loss_actor": 0.0, "loss_qvalue": 0.0, "loss_alpha": 0.0, "alpha": alpha_val}

    totals = {"loss_actor": 0.0, "loss_qvalue": 0.0, "loss_alpha": 0.0, "alpha": 0.0}
    actor_params = list(bundle.loss_module.actor_network_params.flatten_keys().values())
    qvalue_params = list(bundle.loss_module.qvalue_network_params.flatten_keys().values())

    for _ in range(num_updates):
        batch: TensorDict = bundle.replay_buffer.sample()
        losses = bundle.loss_module(batch)

        # 1. Actor update FIRST (loss_actor reads qvalue_params, so step actor before mutating Q).
        bundle.actor_opt.zero_grad(set_to_none=True)
        losses["loss_actor"].backward()
        torch.nn.utils.clip_grad_norm_(actor_params, max_norm=max_grad_norm)
        bundle.actor_opt.step()

        # 2. Twin Q-value update (zero any Q grads accumulated from loss_actor first).
        bundle.qvalue_opt.zero_grad(set_to_none=True)
        losses["loss_qvalue"].backward()
        torch.nn.utils.clip_grad_norm_(qvalue_params, max_norm=max_grad_norm)
        bundle.qvalue_opt.step()

        # 3. Entropy temperature alpha update (enforce min_alpha floor if configured).
        bundle.alpha_opt.zero_grad(set_to_none=True)
        losses["loss_alpha"].backward()
        bundle.alpha_opt.step()
        if bundle.min_alpha is not None:
            min_log_alpha = math.log(bundle.min_alpha)
            with torch.no_grad():
                bundle.loss_module.log_alpha.clamp_(min=min_log_alpha)

        bundle.target_updater.step()

        totals["loss_actor"] += float(losses["loss_actor"].detach().item())
        totals["loss_qvalue"] += float(losses["loss_qvalue"].detach().item())
        totals["loss_alpha"] += float(losses["loss_alpha"].detach().item())
        totals["alpha"] += float(bundle.loss_module.log_alpha.detach().exp().item())

    denom = max(num_updates, 1)
    return {k: v / denom for k, v in totals.items()}


def save_sac_checkpoint(
    path: str | Path,
    bundle: SACBundle,
    episode: int,
    config: dict[str, Any],
    replay_path: str | Path | None = None,
) -> None:
    """Save SAC training state plus standalone deployable actor weights (zero holdout dependency)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "episode": episode,
            "config": config,
            "actor_state_dict": bundle.actor.state_dict(),
            "loss_module_state_dict": bundle.loss_module.state_dict(),
            "actor_opt_state_dict": bundle.actor_opt.state_dict(),
            "qvalue_opt_state_dict": bundle.qvalue_opt.state_dict(),
            "alpha_opt_state_dict": bundle.alpha_opt.state_dict(),
        },
        out,
    )
    if replay_path is not None and len(bundle.replay_buffer) > 0:
        rp = Path(replay_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        stored = bundle.replay_buffer._storage[: len(bundle.replay_buffer)]  # noqa: SLF001
        torch.save(stored.clone(), rp)


def load_sac_checkpoint(
    path: str | Path,
    bundle: SACBundle,
    replay_path: str | Path | None = None,
) -> int:
    """Restore SAC weights, optimizers, and optional replay buffer; returns saved episode number."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    bundle.loss_module.load_state_dict(ckpt["loss_module_state_dict"])
    bundle.actor.load_state_dict(ckpt["actor_state_dict"])
    if "actor_opt_state_dict" in ckpt:
        bundle.actor_opt.load_state_dict(ckpt["actor_opt_state_dict"])
    if "qvalue_opt_state_dict" in ckpt:
        bundle.qvalue_opt.load_state_dict(ckpt["qvalue_opt_state_dict"])
    if "alpha_opt_state_dict" in ckpt:
        bundle.alpha_opt.load_state_dict(ckpt["alpha_opt_state_dict"])
    if replay_path is not None and Path(replay_path).is_file():
        stored = torch.load(replay_path, map_location="cpu", weights_only=False)
        bundle.replay_buffer.extend(stored)
    return int(ckpt["episode"])
