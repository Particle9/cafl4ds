"""Fast GPU closed-form Ridge Regression probe and RankMe evaluation for every-batch rewards."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias

from cafl4ds import measurements
from cafl4ds.ssl.mae import MAE


@dataclass(frozen=True)
class HoldoutMetrics:
    """Per-step holdout diagnostics used to compute RL rewards and log baselines."""

    probe_loss: float
    probe_acc: float
    rankme: float


def ridge_probe_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    alpha: float = 1.0,
) -> tuple[float, float]:
    """Fit a closed-form Ridge probe on the first half of ``embeddings`` and score the second half.

    Solves ``(X^T X + alpha * I) W = X^T Y`` in ``float32`` on the embeddings' device (~1 ms
    on GPU for ViT-Tiny ``embed_dim=192``). Returns continuous MSE loss on one-hot targets
    (smooth at 1-step resolution) alongside top-1 classification accuracy.

    Args:
        embeddings: Frozen encoder representations ``[N, D]``, where ``[:N//2]`` is the
            stratified fit half and ``[N//2:]`` is the stratified eval half.
        labels: Integer class labels ``[N]`` in ``0..num_classes-1``.
        num_classes: Number of target classes ``C``.
        alpha: L2 regularization strength.

    Returns:
        ``(eval_mse_loss, eval_top1_acc)``.
    """
    z = embeddings.detach().float()
    y = labels.to(device=z.device, dtype=torch.long)
    n, d = z.shape
    mid = n // 2
    if mid < 2 or n - mid < 2:
        raise ValueError(f"Need at least 4 holdout samples for 50/50 Ridge probe; got {n}.")

    x_fit, x_eval = z[:mid], z[mid:]
    y_fit, y_eval = y[:mid], y[mid:]

    # Standardize features using fit-half statistics only.
    mean = x_fit.mean(dim=0, keepdim=True)
    std = x_fit.std(dim=0, keepdim=True).clamp_min(1e-6)
    x_fit = (x_fit - mean) / std
    x_eval = (x_eval - mean) / std

    # Append bias column (unregularized).
    ones_fit = torch.ones((x_fit.shape[0], 1), device=z.device, dtype=z.dtype)
    ones_eval = torch.ones((x_eval.shape[0], 1), device=z.device, dtype=z.dtype)
    xf = torch.cat([x_fit, ones_fit], dim=1)  # [N_fit, D + 1]
    xe = torch.cat([x_eval, ones_eval], dim=1)  # [N_eval, D + 1]

    y_fit_oh = F.one_hot(y_fit, num_classes=num_classes).float()
    y_eval_oh = F.one_hot(y_eval, num_classes=num_classes).float()

    reg = torch.eye(d + 1, device=z.device, dtype=z.dtype) * alpha
    reg[-1, -1] = 1e-6  # keep bias essentially unregularized
    lhs = xf.T @ xf + reg
    rhs = xf.T @ y_fit_oh
    weights = torch.linalg.solve(lhs, rhs)  # [D + 1, C]

    preds = xe @ weights  # [N_eval, C]
    mse_loss = float(F.mse_loss(preds, y_eval_oh).item())
    acc = float((preds.argmax(dim=-1) == y_eval).float().mean().item())
    return mse_loss, acc


@torch.no_grad()  # type: ignore[misc]
def evaluate_holdout(
    mae: MAE,
    holdout_images: torch.Tensor,
    holdout_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    ridge_alpha: float = 1.0,
    eval_batch_size: int = 256,
    use_bf16: bool = False,
    amp_dtype: torch.dtype | None = None,
) -> HoldoutMetrics:
    """Extract frozen encoder embeddings on the holdout set and compute Ridge probe + RankMe.

    Accepts ``holdout_images`` as either CPU/GPU ``uint8`` in ``[0, 255]`` or pre-staged GPU
    ``float`` in ``[0, 1]`` to avoid repeated host-to-device copies every step.
    """
    was_training = mae.training
    mae.eval()
    try:
        chunks: list[torch.Tensor] = []
        n = holdout_images.shape[0]
        resolved_amp = amp_dtype if amp_dtype is not None else (torch.bfloat16 if use_bf16 else None)
        autocast_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=resolved_amp)
            if resolved_amp is not None and device.type == "cuda"
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )
        with autocast_ctx:
            for start in range(0, n, eval_batch_size):
                batch = holdout_images[start : start + eval_batch_size]
                if batch.device != device:
                    batch = batch.to(device, non_blocking=True)
                batch_f = batch.float().div_(255.0) if batch.dtype == torch.uint8 else batch
                chunks.append(mae.encoder.embed(batch_f).float())
        z = torch.cat(chunks, dim=0)
        if not torch.isfinite(z).all():
            return HoldoutMetrics(probe_loss=float("nan"), probe_acc=0.0, rankme=float("nan"))
        probe_loss, probe_acc = ridge_probe_loss(z, holdout_labels, num_classes=num_classes, alpha=ridge_alpha)
        rm = measurements.rankme(z)
        return HoldoutMetrics(probe_loss=probe_loss, probe_acc=probe_acc, rankme=rm)
    finally:
        if was_training:
            mae.train()
