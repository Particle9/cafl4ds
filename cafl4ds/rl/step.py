"""Scaled continual-adaptation optimizer step (Option 2: AdamW update scaling + skip threshold)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Literal

import torch

ScalingMode = Literal["update_scale", "loss_scale", "sgd_loss_scale"]


def grad_l2_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    """Compute the global L2 norm of existing ``.grad`` tensors across ``parameters``."""
    sq_sum = 0.0
    for p in parameters:
        if p.grad is not None:
            sq_sum += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq_sum)


def apply_scaled_step(
    optimizer: torch.optim.Optimizer,
    parameters: Iterable[torch.nn.Parameter],
    w_t: float,
    base_lr: float,
    scaling_mode: ScalingMode = "update_scale",
    skip_threshold: float = 0.05,
    grad_clip: float | None = 1.0,
) -> bool:
    """Apply (or skip) a continual-adaptation optimizer step modulated by ``w_t in [0, 1]``.

    Assumes ``loss.backward()`` has already been called on the **unscaled** batch loss so that
    ``unscaled_grad_norm`` could be observed before choosing ``w_t``.

    Modes:
        - ``"update_scale"`` *(default, Option 2)*: Skip ``optimizer.step()`` when
          ``w_t < skip_threshold`` (no AdamW moment contamination); otherwise scale the
          effective step size via ``group["lr"] = base_lr * w_t`` so sustained low ``w_t``
          genuinely slows adaptation instead of being canceled by AdamW's ``sqrt(v_t)``.
        - ``"loss_scale"`` *(Option 1)*: Skip below ``skip_threshold``, else scale ``.grad``
          by ``w_t`` before stepping AdamW.
        - ``"sgd_loss_scale"`` *(Option 3)*: Skip below ``skip_threshold``, else scale
          ``.grad`` by ``w_t`` before stepping SGD+momentum.

    Returns:
        ``True`` if the optimizer stepped, ``False`` if skipped (``w_t < skip_threshold``).
    """
    w = float(max(0.0, min(1.0, w_t)))
    if w < skip_threshold:
        optimizer.zero_grad(set_to_none=True)
        return False

    params = [p for p in parameters if p.grad is not None]
    if scaling_mode == "update_scale":
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
        for group in optimizer.param_groups:
            group["lr"] = base_lr * w
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = base_lr
    elif scaling_mode in ("loss_scale", "sgd_loss_scale"):
        for p in params:
            assert p.grad is not None  # noqa: S101
            p.grad.mul_(w)
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
        optimizer.step()
    else:
        raise ValueError(f"Unsupported scaling_mode: {scaling_mode!r}")

    optimizer.zero_grad(set_to_none=True)
    return True
