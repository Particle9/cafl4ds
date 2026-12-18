"""Blended stream ordering and orthogonal stratified holdout sampling for BDD100k."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from cafl4ds.rl.cache import BDDAttributeCache

StreamRegime = Literal["iid", "weather_blocked", "timeofday_blocked"]
TargetAttr = Literal["timeofday", "weather", "scene"]

ALL_REGIMES: tuple[StreamRegime, ...] = ("iid", "weather_blocked", "timeofday_blocked")
_IID_TARGETS: tuple[TargetAttr, ...] = ("timeofday", "weather", "scene")


@dataclass(frozen=True)
class EpisodeSplit:
    """One episode's ordered training stream and stratified orthogonal holdout set.

    Attributes:
        regime: Stream ordering regime for this episode.
        target_name: Attribute predicted by the holdout Ridge Regression probe (orthogonal
            to the stream blocking axis).
        train_indices: Ordered 1-D ``int64`` index array into the cache for streaming batches.
        holdout_indices: 1-D ``int64`` index array for the holdout set (disjoint from
            ``train_indices``), ordered so alternating / 50-50 splits preserve class balance.
        holdout_labels: Contiguous ``0..C-1`` ``int64`` target labels aligned to
            ``holdout_indices``.
        num_classes: Number of active target classes in ``holdout_labels``.
    """

    regime: StreamRegime
    target_name: TargetAttr
    train_indices: np.ndarray
    holdout_indices: np.ndarray
    holdout_labels: torch.Tensor
    num_classes: int


def orthogonal_target(regime: StreamRegime, rng: np.random.Generator) -> TargetAttr:
    """Select the holdout probe target orthogonal to the stream's blocking attribute."""
    if regime == "weather_blocked":
        return "timeofday"
    if regime == "timeofday_blocked":
        return "weather"
    if regime == "iid":
        return _IID_TARGETS[int(rng.integers(0, len(_IID_TARGETS)))]
    raise ValueError(f"Unsupported stream regime: {regime!r}")


def _stratified_holdout(
    labels: np.ndarray,
    holdout_size: int,
    rng: np.random.Generator,
    min_per_class: int = 4,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample a stratified holdout set, returning ``(holdout_idx, remapped_labels, num_classes)``.

    Classes with fewer than ``min_per_class`` total samples are excluded from the holdout
    so both the 50/50 probe-fit and probe-eval halves always contain every active class.
    """
    unique_cls, counts = np.unique(labels, return_counts=True)
    eligible = [int(c) for c, cnt in zip(unique_cls, counts, strict=True) if int(cnt) >= min_per_class]
    if len(eligible) < 2:
        raise ValueError(f"Need at least 2 classes with >= {min_per_class} samples for stratified holdout.")

    eligible_counts = np.array([int(np.sum(labels == c)) for c in eligible], dtype=np.float64)
    # Allocate at least min_per_class per eligible class, distributing the rest proportionally.
    alloc = np.full(len(eligible), min_per_class, dtype=np.int64)
    remaining = max(0, holdout_size - int(alloc.sum()))
    if remaining > 0:
        cap = np.array([int(c) for c in eligible_counts], dtype=np.int64) - alloc
        weights = eligible_counts / eligible_counts.sum()
        extra = np.floor(weights * remaining).astype(np.int64)
        extra = np.minimum(extra, cap)
        alloc += extra
        leftover = remaining - int(extra.sum())
        if leftover > 0:
            order = np.argsort(-(cap - extra))
            for i in order:
                if leftover <= 0:
                    break
                avail = int(cap[i] - extra[i])
                take = min(avail, leftover)
                alloc[i] += take
                leftover -= take

    # Interleave per-class samples so even/odd (fit/eval) halves are identically class-balanced.
    per_class_picks: list[tuple[int, np.ndarray]] = []
    for new_id, (orig_cls, k) in enumerate(zip(eligible, alloc, strict=True)):
        pool = np.flatnonzero(labels == orig_cls)
        chosen = rng.choice(pool, size=int(k), replace=False)
        per_class_picks.append((new_id, chosen))

    fit_idx: list[int] = []
    fit_lbl: list[int] = []
    eval_idx: list[int] = []
    eval_lbl: list[int] = []
    for new_id, chosen in per_class_picks:
        mid = len(chosen) // 2
        fit_idx.extend(chosen[:mid].tolist())
        fit_lbl.extend([new_id] * mid)
        eval_idx.extend(chosen[mid:].tolist())
        eval_lbl.extend([new_id] * (len(chosen) - mid))

    # Shuffle within fit and eval halves separately, then concatenate [fit | eval].
    fit_perm = rng.permutation(len(fit_idx))
    eval_perm = rng.permutation(len(eval_idx))
    holdout_idx = np.concatenate(
        [
            np.asarray(fit_idx, dtype=np.int64)[fit_perm],
            np.asarray(eval_idx, dtype=np.int64)[eval_perm],
        ]
    )
    remapped = np.concatenate(
        [
            np.asarray(fit_lbl, dtype=np.int64)[fit_perm],
            np.asarray(eval_lbl, dtype=np.int64)[eval_perm],
        ]
    )
    return holdout_idx, remapped, len(eligible)


def _order_train_stream(
    train_indices: np.ndarray,
    cache: BDDAttributeCache,
    regime: StreamRegime,
    rng: np.random.Generator,
) -> np.ndarray:
    """Order training indices according to ``iid``, ``weather_blocked``, or ``timeofday_blocked``."""
    if regime == "iid":
        return rng.permutation(train_indices)

    block_attr = "weather" if regime == "weather_blocked" else "timeofday"
    block_labels, _ = cache.get_labels(block_attr)
    block_np = block_labels.numpy()[train_indices]
    unique_blocks = np.unique(block_np)
    block_order = rng.permutation(unique_blocks)

    chunks: list[np.ndarray] = []
    for blk in block_order:
        blk_idx = train_indices[block_np == blk]
        chunks.append(rng.permutation(blk_idx))
    return np.concatenate(chunks)


def sample_episode_split(
    cache: BDDAttributeCache,
    regime: StreamRegime | None = None,
    holdout_size: int = 512,
    rng: np.random.Generator | None = None,
    min_per_class: int = 4,
    holdout_target_override: TargetAttr | None = None,
) -> EpisodeSplit:
    """Sample a fresh episode split with a randomized holdout and ordered training stream.

    Args:
        cache: Pre-resized attribute cache (BDD100k or CIFAR-100).
        regime: Stream regime; if ``None``, samples uniformly from
            ``("iid", "weather_blocked", "timeofday_blocked")``.
        holdout_size: Target number of holdout images (default ``512``).
        rng: NumPy random generator for reproducibility.
        min_per_class: Minimum samples per target class in the holdout set.
        holdout_target_override: Optional fixed holdout probe attribute (e.g., ``"scene"``
            for global 20-superclass retention probes on CIFAR-100).

    Returns:
        :class:`EpisodeSplit` with disjoint ``train_indices`` and ``holdout_indices``.
    """
    gen = rng if rng is not None else np.random.default_rng()
    chosen_regime: StreamRegime = regime if regime is not None else ALL_REGIMES[int(gen.integers(0, len(ALL_REGIMES)))]
    target_name = (
        holdout_target_override if holdout_target_override is not None else orthogonal_target(chosen_regime, gen)
    )
    target_tensor, _ = cache.get_labels(target_name)
    target_np = target_tensor.numpy()

    holdout_idx, holdout_lbl, num_classes = _stratified_holdout(
        target_np,
        holdout_size=min(holdout_size, len(cache) // 2),
        rng=gen,
        min_per_class=min_per_class,
    )

    mask = np.ones(len(cache), dtype=bool)
    mask[holdout_idx] = False
    raw_train_idx = np.flatnonzero(mask)
    ordered_train = _order_train_stream(raw_train_idx, cache, chosen_regime, gen)

    return EpisodeSplit(
        regime=chosen_regime,
        target_name=target_name,
        train_indices=ordered_train,
        holdout_indices=holdout_idx,
        holdout_labels=torch.from_numpy(holdout_lbl),
        num_classes=num_classes,
    )
