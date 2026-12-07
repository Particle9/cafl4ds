"""TorchRL asymmetric Beta-PPO actor, critic, GAE, and update utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from tensordict import TensorDict
from tensordict.nn import InteractionType, TensorDictModule
from torch import nn
from torchrl.modules import ProbabilisticActor, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

_BETA_EPS = 1e-5


class SafeBeta(torch.distributions.Beta):  # type: ignore[misc]
    """``Beta`` distribution with boundary-clamped ``log_prob`` and ``mean`` deterministic sample.

    Prevents ``-inf``/``NaN`` log-probabilities if float32 rounding produces an exact ``0.0``
    or ``1.0`` sample during PPO ratio computation.
    """

    @property
    def deterministic_sample(self) -> torch.Tensor:
        """Return distribution mean ``alpha / (alpha + beta)`` for deterministic evaluation."""
        return self.mean

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Evaluate ``log_prob`` on values safely clamped to ``(eps, 1 - eps)``."""
        return cast(torch.Tensor, super().log_prob(value.clamp(_BETA_EPS, 1.0 - _BETA_EPS)))

    def rsample(self, sample_shape: torch.Size | list[int] | tuple[int, ...] = torch.Size()) -> torch.Tensor:  # noqa: B008
        """Sample and clamp away from exact 0/1 endpoints."""
        return super().rsample(sample_shape).clamp(_BETA_EPS, 1.0 - _BETA_EPS)


class BetaActorNet(nn.Module):  # type: ignore[misc]
    """Lean 2-layer MLP mapping the online z-score window to unimodal ``Beta(alpha, beta)`` params."""

    def __init__(self, obs_dim: int, hidden_dim: int = 64) -> None:
        """Build the actor network."""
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
        # Small head init starts near Beta(1.7, 1.7): unimodal, centered at 0.5, broad exploration.
        nn.init.orthogonal_(self.head.weight, gain=0.05)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(concentration1=alpha, concentration0=beta)``, each ``>= 1.0``."""
        raw = self.head(self.backbone(obs))
        alpha = F.softplus(raw[..., :1]) + 1.0
        beta = F.softplus(raw[..., 1:]) + 1.0
        return alpha, beta


class AsymmetricCriticNet(nn.Module):  # type: ignore[misc]
    """Training-time value network reading online z-scores + privileged holdout diagnostics."""

    def __init__(self, critic_obs_dim: int, hidden_dim: int = 64) -> None:
        """Build the critic MLP."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(critic_obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        last = self.net[-1]
        assert isinstance(last, nn.Linear)  # noqa: S101
        nn.init.orthogonal_(last.weight, gain=0.1)
        nn.init.zeros_(last.bias)

    def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
        """Estimate scalar state value ``[*, 1]``."""
        return cast(torch.Tensor, self.net(critic_obs))


def build_asymmetric_ppo(
    obs_dim: int,
    critic_obs_dim: int,
    hidden_dim: int = 64,
    gamma: float = 0.998,
    gae_lambda: float = 0.95,
    clip_epsilon: float = 0.2,
    entropy_coeff: float = 0.01,
    critic_coeff: float = 0.5,
    lr: float = 3e-4,
    device: torch.device | str = "cpu",
) -> tuple[ProbabilisticActor, ValueOperator, GAE, ClipPPOLoss, torch.optim.Adam]:
    """Assemble TorchRL asymmetric Beta-PPO actor, critic, GAE module, loss, and optimizer."""
    dev = torch.device(device)
    policy_module = TensorDictModule(
        BetaActorNet(obs_dim=obs_dim, hidden_dim=hidden_dim).to(dev),
        in_keys=["observation"],
        out_keys=["concentration1", "concentration0"],
    )
    actor = ProbabilisticActor(
        module=policy_module,
        in_keys=["concentration1", "concentration0"],
        out_keys=["action"],
        distribution_class=SafeBeta,
        return_log_prob=True,
        default_interaction_type=InteractionType.RANDOM,
    )
    critic = ValueOperator(
        module=AsymmetricCriticNet(critic_obs_dim=critic_obs_dim, hidden_dim=hidden_dim).to(dev),
        in_keys=["critic_obs"],
        out_keys=["state_value"],
    )
    advantage_module = GAE(
        gamma=gamma,
        lmbda=gae_lambda,
        value_network=critic,
        average_gae=True,
    )
    loss_module = ClipPPOLoss(
        actor_network=actor,
        critic_network=critic,
        clip_epsilon=clip_epsilon,
        entropy_bonus=True,
        entropy_coeff=entropy_coeff,
        critic_coeff=critic_coeff,
        loss_critic_type="smooth_l1",
        normalize_advantage=True,
    )
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=lr, eps=1e-5)
    return actor, critic, advantage_module, loss_module, optimizer


def ppo_update_batch(
    rollouts: list[TensorDict],
    advantage_module: GAE,
    loss_module: ClipPPOLoss,
    optimizer: torch.optim.Optimizer,
    ppo_epochs: int = 4,
    minibatch_size: int = 64,
    max_grad_norm: float = 0.5,
) -> dict[str, float]:
    """Compute per-episode GAE, flatten transitions, and run clipped PPO minibatch updates."""
    processed: list[TensorDict] = []
    with torch.no_grad():
        for ep_td in rollouts:
            advantage_module(ep_td)
            processed.append(ep_td)

    flat = TensorDict.cat(processed, dim=0)
    n_samples = int(flat.batch_size[0])
    device = flat.device

    totals = {"loss_objective": 0.0, "loss_critic": 0.0, "loss_entropy": 0.0, "kl_approx": 0.0}
    n_updates = 0

    for _ in range(ppo_epochs):
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, minibatch_size):
            idx = perm[start : start + minibatch_size]
            if idx.numel() < 4:
                continue
            mb = flat[idx]
            loss_vals = loss_module(mb)
            total_loss = loss_vals["loss_objective"] + loss_vals["loss_critic"] + loss_vals["loss_entropy"]

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            totals["loss_objective"] += float(loss_vals["loss_objective"].detach().item())
            totals["loss_critic"] += float(loss_vals["loss_critic"].detach().item())
            totals["loss_entropy"] += float(loss_vals["loss_entropy"].detach().item())
            if "kl_approx" in loss_vals:
                totals["kl_approx"] += float(loss_vals["kl_approx"].detach().item())
            n_updates += 1

    denom = max(n_updates, 1)
    return {k: v / denom for k, v in totals.items()}


def save_ppo_checkpoint(
    path: str | Path,
    actor: ProbabilisticActor,
    critic: ValueOperator,
    optimizer: torch.optim.Optimizer,
    episode: int,
    config: dict[str, Any],
) -> None:
    """Save full PPO training state plus standalone deployable actor weights (zero holdout dependency)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "episode": episode,
            "config": config,
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        out,
    )
