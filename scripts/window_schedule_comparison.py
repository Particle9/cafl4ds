"""Plans, bounded teacher-feature reuse and saved-result plots for TinyViT schedule comparisons."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from cafl4ds.jsonio import dumps_valid
from scripts.report_expert_creation import PERFORMANCE_METRICS


def training_conditions(window_sizes: list[int], epoch_counts: list[int], batch_size: int) -> list[dict]:
    """Include a strict single pass and apply the same local epoch grid to batch and window replay."""
    for name, values in [("window_sizes", window_sizes), ("epoch_counts", epoch_counts)]:
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be a nonempty list without duplicates.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in values):
            raise ValueError(f"{name} must contain positive integers.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if 1 not in epoch_counts:
        raise ValueError("epoch_counts must include 1 for the strict single-pass reference.")
    if any(size < batch_size or size % batch_size for size in window_sizes):
        raise ValueError(
            "Window sizes must be positive multiples of batch_size to preserve identical arriving batches."
        )
    conditions = []
    for epochs in epoch_counts:
        for size in [None, *window_sizes]:
            mode = "batch" if size is None else "window"
            label = (
                ("Single pass" if epochs == 1 else f"Batch replay · {epochs} epochs")
                if size is None
                else (f"Window {size} · {epochs} epoch{'s' if epochs != 1 else ''}")
            )
            conditions.append(
                {
                    "condition_id": f"{mode}{'' if size is None else '_' + str(size)}_e{epochs}",
                    "mode": mode,
                    "window_size": size,
                    "epochs": epochs,
                    "label": label,
                }
            )
    return conditions


def build_training_plan(batches: list[list[int]], phases: list[dict], condition: dict, batch_size: int) -> dict:
    """Repeat each current batch/buffer before advancing; phase and window positions use optimizer updates."""
    epochs = condition["epochs"]
    size = condition["window_size"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    if size is not None and (
        isinstance(size, bool) or not isinstance(size, int) or size < batch_size or size % batch_size
    ):
        raise ValueError("Window size must be a positive multiple of batch_size.")
    batches_per_buffer = 1 if size is None else size // batch_size
    scheduled, positions, windows, expanded_phases = [], [], [], []
    images_seen = unique_seen = 0
    for phase in phases:
        phase_start = len(scheduled)
        for start in range(phase["start_batch"], phase["end_batch"], batches_per_buffer):
            stop = min(start + batches_per_buffer, phase["end_batch"])
            source_ids = list(range(start, stop))
            if any(not batches[index] or len(batches[index]) > batch_size for index in source_ids):
                raise ValueError("Canonical batches must contain between 1 and batch_size images.")
            window_id, window_start = len(windows), len(scheduled)
            for visit in range(1, epochs + 1):
                for local_step, source_id in enumerate(source_ids):
                    batch = batches[source_id]
                    images_seen += len(batch)
                    if visit == 1:
                        unique_seen += len(batch)
                    scheduled.append(list(batch))
                    positions.append(
                        {
                            "global_step": len(scheduled),
                            "source_batch_id": source_id,
                            "visit": visit,
                            "window_id": window_id,
                            "window_epoch": visit,
                            "window_batch": local_step + 1,
                            "window_batches": len(source_ids),
                            "first_visit": visit == 1,
                            "first_batch_of_window": visit == 1 and local_step == 0,
                            "last_batch_of_window": visit == epochs and local_step + 1 == len(source_ids),
                            "images_seen": images_seen,
                            "unique_images_seen": unique_seen,
                        }
                    )
            windows.append(
                {
                    "window_id": window_id,
                    "phase_id": phase["phase_id"],
                    "phase_key": phase["phase_key"],
                    "start_batch": window_start,
                    "end_batch": len(scheduled),
                    "start_image": batches[start][0],
                    "end_image": batches[stop - 1][-1] + 1,
                    "images": sum(len(batches[index]) for index in source_ids),
                    "epochs": epochs,
                    "batches_per_epoch": len(source_ids),
                }
            )
        expanded_phases.append({**phase, "start_batch": phase_start, "end_batch": len(scheduled)})
    if not scheduled:
        raise ValueError("The training schedule is empty.")
    return {
        "condition": dict(condition),
        "batches": scheduled,
        "phases": expanded_phases,
        "windows": windows,
        "positions": positions,
        "total_updates": len(scheduled),
    }


def paired_view_seed(seed: int, source_batch_id: int, visit: int) -> int:
    """Give the same source batch/visit the same augmentation and MAE masks regardless of schedule order."""
    payload = f"tinyvit-schedule-views-v1|{seed}|{source_batch_id}|{visit}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") % (2**62)


class TeacherFeatureCache:
    """Bound the disk footprint of exact-view projected teacher descriptors shared across schedule conditions."""

    def __init__(self, root: Path, max_gib: float = 8.0) -> None:
        """Recover an LRU index; a zero budget computes descriptors without caching."""
        if isinstance(max_gib, bool) or not np.isfinite(max_gib) or max_gib < 0:
            raise ValueError("Teacher cache budget must be finite and nonnegative.")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_gib * 1024**3)
        self.entries: OrderedDict[str, int] = OrderedDict()
        for path in sorted(self.root.glob("*.npy"), key=lambda path: path.stat().st_mtime_ns):
            self.entries[path.name] = path.stat().st_size
        self.bytes = sum(self.entries.values())
        self.hits = self.misses = 0
        if self.max_bytes:
            self._evict()

    def _evict(self) -> None:
        """Remove only indexed cache files until this cache is within its configured budget."""
        while self.bytes > self.max_bytes and self.entries:
            name, size = self.entries.popitem(last=False)
            (self.root / name).unlink(missing_ok=True)
            self.bytes -= size

    def get(
        self,
        images: torch.Tensor,
        contract: dict,
        expected_shape: tuple[int, ...],
        compute: Callable[[], torch.Tensor],
    ) -> torch.Tensor:
        """A hit requires identical float32 views, teacher identity, alignment and prefix-fit projection."""
        digest = hashlib.sha256(dumps_valid(contract).encode())
        values = images.detach().cpu().contiguous().numpy()
        digest.update(str((values.shape, values.dtype)).encode())
        digest.update(values.tobytes())
        path = self.root / f"{digest.hexdigest()}.npy"
        if self.max_bytes and path.exists():
            features = np.load(path, allow_pickle=False)
            if tuple(features.shape) == expected_shape and np.isfinite(features).all():
                self.hits += 1
                if path.name in self.entries:
                    self.entries.move_to_end(path.name)
                path.touch()
                return torch.from_numpy(features).to(images.device)
        self.misses += 1
        features = compute().detach().float()
        if tuple(features.shape) != expected_shape or not torch.isfinite(features).all():
            raise ValueError("Invalid projected teacher descriptors.")
        if self.max_bytes and features.numel() * features.element_size() + 256 <= self.max_bytes:
            temporary = path.with_suffix(".partial.npy")
            np.save(temporary, features.cpu().numpy(), allow_pickle=False)
            temporary.replace(path)
            self.bytes -= self.entries.pop(path.name, 0)
            self.entries[path.name] = path.stat().st_size
            self.bytes += self.entries[path.name]
            self._evict()
        return features


def _saved_observations(experiment: Path, arm: str, x_axis: str) -> tuple[pd.DataFrame, list[dict], list[str]]:
    """Join each condition to its own recorded progress and keep incomplete final measurements explicit."""
    manifest = json.loads((experiment / "sweep_manifest.json").read_text(encoding="utf-8"))
    frames, endpoints, notes = [], [], []
    for condition in manifest["conditions"]:
        folder = experiment / condition["condition_id"]
        metrics_path = folder / "external_metrics_by_step.csv"
        if not metrics_path.exists():
            notes.append(f"{condition['label']}: no saved evaluation yet.")
            continue
        metrics = pd.read_csv(metrics_path)
        metrics = metrics.loc[metrics.arm.eq(arm)].copy()
        if metrics.empty:
            notes.append(f"{condition['label']}: no saved evaluation for {arm}.")
            continue
        progress = pd.read_csv(folder / "stream_update_schedule.csv")
        positions = progress[["global_step", "images_seen", "unique_images_seen"]]
        positions = pd.concat([pd.DataFrame([dict.fromkeys(positions.columns, 0)]), positions], ignore_index=True)
        # Metrics store these positions too; the saved schedule is the authoritative report-time lookup.
        metrics = metrics.drop(columns=["images_seen", "unique_images_seen"], errors="ignore").merge(
            positions,
            on="global_step",
            how="left",
            validate="many_to_one",
        )
        if metrics[x_axis].isna().any():
            raise ValueError(f"Evaluation positions do not match {condition['condition_id']}'s saved schedule.")
        for key in ["condition_id", "label", "mode", "window_size", "epochs"]:
            metrics[key] = condition[key]
        frames.append(metrics)
        final = metrics.loc[metrics.regime.eq("all") & metrics.global_step.eq(len(progress))]
        endpoints.extend(final.to_dict("records"))
        if final.seed.nunique() != len(manifest["seeds"]):
            notes.append(
                f"{condition['label']}: final results are incomplete; partial endpoints are not labeled final."
            )
    if not frames:
        raise FileNotFoundError("No saved evaluations in this sweep. Reporting never starts training.")
    return pd.concat(frames, ignore_index=True), endpoints, notes


def report_schedule_comparison(
    experiment: Path,
    *,
    arm: str = "gmm_dynamic",
    x_axis: str = "unique_images_seen",
    regimes: tuple[str, ...] = ("all", "daytime", "dawn/dusk", "night"),
) -> dict:
    """Plot saved held-out trajectories within each epoch budget, without loading or retraining a network."""
    if x_axis not in {"unique_images_seen", "images_seen", "global_step"}:
        raise ValueError("Select unique_images_seen, images_seen or global_step.")
    experiment = Path(experiment).resolve()
    measured, endpoints, notes = _saved_observations(experiment, arm, x_axis)
    destination = experiment / "reports" / x_axis / arm
    destination.mkdir(parents=True, exist_ok=True)
    measured.to_csv(destination / "held_out_observations.csv", index=False)
    pd.DataFrame(endpoints, columns=measured.columns).to_csv(destination / "final_per_seed.csv", index=False)
    figures = []
    for epochs in sorted(measured.epochs.unique()):
        epoch_frame = measured.loc[measured.epochs.eq(epochs)]
        for regime in regimes:
            part = epoch_frame.loc[epoch_frame.regime.eq(regime)]
            if part.empty:
                continue
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
            for ax, (metric, label, factor) in zip(axes.flat, PERFORMANCE_METRICS, strict=True):
                for _, group in part.groupby("condition_id", sort=False):
                    values = group.groupby("global_step", sort=True).agg(
                        x=(x_axis, "first"),
                        mean=(metric, "mean"),
                        std=(metric, "std"),
                    )
                    # Preserve update ordering: replay can yield several points at the same unique-image count.
                    x = values.x.to_numpy(dtype=float)
                    y = values["mean"].to_numpy(dtype=float) * factor
                    spread = values["std"].fillna(0).to_numpy(dtype=float) * factor
                    (line,) = ax.plot(x, y, marker="o", markersize=3, label=group.label.iloc[0])
                    ax.fill_between(x, y - spread, y + spread, alpha=0.10, color=line.get_color())
                ax.set_ylabel(label)
                ax.grid(alpha=0.2)
            axis_labels = {
                "unique_images_seen": "Unique training images observed",
                "images_seen": "Training image presentations (including repeats)",
                "global_step": "Optimizer updates",
            }
            for ax in axes[-1]:
                ax.set_xlabel(axis_labels[x_axis])
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.92))
            fig.suptitle(
                f"TinyViT + frozen DINO · {epochs} local epoch(s) · held-out {regime}\n"
                "Mean ±1 seed SD · exact measured checkpoints"
            )
            fig.tight_layout(rect=(0, 0, 1, 0.84))
            path = destination / f"epochs_{epochs}_{regime.replace('/', '_')}.png"
            fig.savefig(path, dpi=140)
            plt.close(fig)
            figures.append(str(path))
    result = {
        "experiment": str(experiment),
        "figures": figures,
        "notes": notes,
        "observations": str(destination / "held_out_observations.csv"),
        "final_per_seed": str(destination / "final_per_seed.csv"),
        "training_rerun": False,
    }
    (destination / "manifest.json").write_text(dumps_valid(result), encoding="utf-8")
    return result
