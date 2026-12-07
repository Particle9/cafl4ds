"""Lean, scale-invariant online z-score observation tracker for the deployable RL actor."""

from __future__ import annotations

import math
from collections import deque

import numpy as np


class _OnlineEMAStat:
    """Bias-corrected online EMA mean and variance with a clipped minimum standard deviation."""

    def __init__(self, beta: float = 0.95, min_std: float = 1e-3, clip_z: float = 5.0) -> None:
        if not 0.0 < beta < 1.0:
            raise ValueError(f"beta must be in (0, 1); got {beta}.")
        if min_std <= 0.0:
            raise ValueError(f"min_std must be > 0; got {min_std}.")
        self.beta = beta
        self.min_std = min_std
        self.clip_z = clip_z
        self._m: float = 0.0
        self._v: float = 0.0
        self._step: int = 0

    def reset(self) -> None:
        """Reset running statistics at episode start."""
        self._m = 0.0
        self._v = 0.0
        self._step = 0

    def update_and_zscore(self, value: float) -> float:
        """Update running EMA moments with ``value`` and return its clipped z-score."""
        if self._step == 0:
            self._m = (1.0 - self.beta) * value
            self._v = 0.0
            self._step = 1
            return 0.0

        # Compute z-score against current (pre-update) bias-corrected baseline so a sudden
        # spike registers cleanly before shifting the mean.
        bc = 1.0 - (self.beta**self._step)
        mean_hat = self._m / bc
        var_hat = max(self._v / bc, 0.0)
        std_hat = max(math.sqrt(var_hat), self.min_std)
        z = (value - mean_hat) / std_hat
        z_clipped = max(-self.clip_z, min(self.clip_z, z))

        # Update EMA mean and variance (Welford-style EMA around pre-update mean).
        self._step += 1
        delta = value - mean_hat
        self._m = self.beta * self._m + (1.0 - self.beta) * value
        self._v = self.beta * self._v + (1.0 - self.beta) * (delta * delta)
        return z_clipped


class _FastEMARatio:
    """Tracks ``EMA_fast(v) / v_0`` — a dimensionless, holdout-free adaptation-phase ratio."""

    def __init__(self, beta: float = 0.8, clip_max: float = 5.0, eps: float = 1e-6) -> None:
        if not 0.0 < beta < 1.0:
            raise ValueError(f"beta must be in (0, 1); got {beta}.")
        self.beta = beta
        self.clip_max = clip_max
        self.eps = eps
        self._init_val: float | None = None
        self._ema: float = 0.0
        self._step: int = 0

    def reset(self) -> None:
        """Clear initial baseline and running fast EMA at episode start."""
        self._init_val = None
        self._ema = 0.0
        self._step = 0

    def update_and_ratio(self, value: float) -> float:
        """Update fast EMA with ``value`` and return clipped ``EMA_fast(value) / value_0``."""
        v = max(value, 0.0)
        if self._step == 0:
            self._init_val = max(v, self.eps)
            self._ema = (1.0 - self.beta) * v
            self._step = 1
            return 1.0

        self._step += 1
        self._ema = self.beta * self._ema + (1.0 - self.beta) * v
        ema_hat = self._ema / (1.0 - (self.beta**self._step))
        assert self._init_val is not None  # noqa: S101
        ratio = ema_hat / self._init_val
        return max(0.0, min(self.clip_max, ratio))


class OnlineZScoreTracker:
    """Maintains the lean, strictly online feature window for the deployable actor.

    Default per-step vector (6 dimensionless, holdout-free scalars):
    ``[z_rankme, z_loss, z_grad_norm, loss_to_init, grad_to_init, prev_w]``
    where ``loss_to_init = EMA_fast(loss) / loss_0`` and ``grad_to_init = EMA_fast(grad) / grad_0``
    restore adaptation-phase observability without leaking episode progress ``t/T``.
    """

    def __init__(
        self,
        window_size: int = 8,
        ema_beta: float = 0.95,
        fast_ema_beta: float = 0.8,
        min_std_rankme: float = 0.5,
        min_std_loss: float = 0.02,
        min_std_grad: float = 0.05,
        clip_z: float = 5.0,
        clip_ratio: float = 5.0,
        include_init_ratios: bool = True,
        include_ema_action: bool = False,
        action_ema_beta: float = 0.9,
    ) -> None:
        """Configure the online observation tracker.

        Args:
            window_size: Historical window length ``H`` fed to the actor.
            ema_beta: Decay factor for running mean/variance EMAs.
            fast_ema_beta: Decay factor for fast EMA used in ``loss_to_init`` / ``grad_to_init``.
            min_std_rankme: Clipped minimum SD floor for batch RankMe z-scoring.
            min_std_loss: Clipped minimum SD floor for batch MAE loss z-scoring.
            min_std_grad: Clipped minimum SD floor for unscaled grad norm z-scoring.
            clip_z: Symmetric clip bound on all z-scores (default ``5.0``).
            clip_ratio: Upper clip bound on ``loss_to_init`` and ``grad_to_init`` (default ``5.0``).
            include_init_ratios: Append ``EMA_fast(loss)/loss_0`` and ``EMA_fast(grad)/grad_0``.
            include_ema_action: Whether to append ``EMA(w)`` as an extra per-step feature.
            action_ema_beta: Decay factor for ``EMA(w)`` when ``include_ema_action=True``.
        """
        self.window_size = window_size
        self.include_init_ratios = include_init_ratios
        self.include_ema_action = include_ema_action
        self.action_ema_beta = action_ema_beta
        self._rankme = _OnlineEMAStat(beta=ema_beta, min_std=min_std_rankme, clip_z=clip_z)
        self._loss = _OnlineEMAStat(beta=ema_beta, min_std=min_std_loss, clip_z=clip_z)
        self._grad = _OnlineEMAStat(beta=ema_beta, min_std=min_std_grad, clip_z=clip_z)
        self._loss_ratio = _FastEMARatio(beta=fast_ema_beta, clip_max=clip_ratio)
        self._grad_ratio = _FastEMARatio(beta=fast_ema_beta, clip_max=clip_ratio)
        self._prev_action: float = 1.0
        self._ema_action: float = 1.0
        self._window: deque[tuple[float, ...]] = deque(maxlen=window_size)
        self.reset()

    @property
    def step_dim(self) -> int:
        """Number of scalar features per minibatch step."""
        return 4 + (2 if self.include_init_ratios else 0) + (1 if self.include_ema_action else 0)

    @property
    def obs_dim(self) -> int:
        """Flattened observation dimensionality ``window_size * step_dim``."""
        return self.window_size * self.step_dim

    def reset(self, init_action: float = 1.0) -> None:
        """Clear running EMAs and zero-pad the history window for a new episode."""
        self._rankme.reset()
        self._loss.reset()
        self._grad.reset()
        self._loss_ratio.reset()
        self._grad_ratio.reset()
        self._prev_action = float(init_action)
        self._ema_action = float(init_action)
        self._window.clear()
        zero_step = (0.0,) * self.step_dim
        for _ in range(self.window_size):
            self._window.append(zero_step)

    def observe(self, batch_rankme: float, batch_loss: float, unscaled_grad_norm: float) -> np.ndarray:
        """Update online trackers for the incoming batch and return the flattened window ``[obs_dim]``."""
        z_rm = self._rankme.update_and_zscore(batch_rankme)
        z_loss = self._loss.update_and_zscore(batch_loss)
        z_grad = self._grad.update_and_zscore(unscaled_grad_norm)
        feats: list[float] = [z_rm, z_loss, z_grad]
        if self.include_init_ratios:
            feats.append(self._loss_ratio.update_and_ratio(batch_loss))
            feats.append(self._grad_ratio.update_and_ratio(unscaled_grad_norm))
        feats.append(self._prev_action)
        if self.include_ema_action:
            feats.append(self._ema_action)
        self._window.append(tuple(feats))
        return np.asarray(self._window, dtype=np.float32).reshape(-1)

    def record_action(self, w_t: float) -> None:
        """Record the action ``w_t`` taken on the current batch for the next step's observation."""
        self._prev_action = float(w_t)
        self._ema_action = self.action_ema_beta * self._ema_action + (1.0 - self.action_ema_beta) * float(w_t)
