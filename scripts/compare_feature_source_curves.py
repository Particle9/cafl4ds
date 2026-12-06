"""Compare saved held-out trajectories for student-feature and teacher-feature routing, without model loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cafl4ds.jsonio import dumps_valid
from scripts.report_expert_creation import PERFORMANCE_METRICS

SOURCE_LABELS = {"student": "Student network features", "teacher": "DINO teacher features"}
COLORS = {"student": "#e87518", "teacher": "#2874b8"}
REGIMES = ("all", "daytime", "dawn/dusk", "night")


def find_feature_run(root: Path, source: str, arm: str = "gmm_dynamic") -> Path | None:
    """Find the newest measured run in one protocol family, including partially evaluated runs."""
    if source not in SOURCE_LABELS:
        raise ValueError("source must be 'student' or 'teacher'.")
    for candidate in sorted(Path(root).glob("*"), reverse=True):
        protocol_path = candidate / "protocol.json"
        metrics_path = candidate / "external_metrics_by_step.csv"
        if not protocol_path.is_file() or not metrics_path.is_file():
            continue
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))["protocol"]
        student = protocol.get("routing_feature_source") == "current_student_shared_trunk"
        teacher = "dino_teacher" in protocol or "dino" in protocol.get("clustering_settings", {})
        if (source == "student" and not student) or (source == "teacher" and (student or not teacher)):
            continue
        metrics = pd.read_csv(metrics_path, usecols=["arm"])
        if metrics.arm.eq(arm).any():
            return candidate.resolve()
    return None


def _read_metrics(run: Path, arm: str, seeds: list[int] | None) -> pd.DataFrame:
    """Read exact measured checkpoints and reject ambiguous duplicate observations."""
    frame = pd.read_csv(run / "external_metrics_by_step.csv")
    required = {"arm", "seed", "regime", "global_step", *(metric[0] for metric in PERFORMANCE_METRICS)}
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing held-out columns in {run}: {sorted(missing)}")
    frame = frame.loc[frame.arm.eq(arm)].copy()
    if seeds is not None:
        frame = frame.loc[frame.seed.isin(seeds)]
    if frame.duplicated(["seed", "regime", "global_step"]).any():
        raise ValueError(f"Duplicate held-out measurements in {run}; resolve them before comparing.")
    if not frame.empty and not np.isfinite(frame[["seed", "global_step"]].to_numpy(dtype=float)).all():
        raise ValueError(f"Invalid seed/update positions in {run}.")
    return frame


def _protocol_notes(student: Path | None, teacher: Path | None) -> list[str]:
    """Disclose actual schedule/data differences before interpreting a cross-run comparison."""
    if student is None or teacher is None:
        return []
    left = json.loads((student / "protocol.json").read_text(encoding="utf-8"))["protocol"]
    right = json.loads((teacher / "protocol.json").read_text(encoding="utf-8"))["protocol"]
    fields = (
        "epochs",
        "epochs_per_window",
        "window_size",
        "batch_size",
        "total_updates",
        "student_architecture",
        "img_size",
        "patch_size",
        "moe_blocks",
        "learning_rate",
        "weight_decay",
        "balance_weight",
        "router_guidance_weight",
        "mask_ratio",
        "data_ids",
    )
    changed = [field for field in fields if left.get(field) != right.get(field)]
    if changed:
        return [
            "Saved protocols differ in "
            + ", ".join(changed)
            + ". Curves are descriptive, not an isolated feature-source effect."
        ]
    return []


def paired_held_out_rows(student: pd.DataFrame, teacher: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Use only exact seed/regime/update observations available in both runs; never interpolate."""
    keys = ["seed", "regime", "global_step"]
    shared = student[keys].merge(teacher[keys], on=keys, validate="one_to_one")
    notes = []
    if shared.empty:
        raise ValueError("The saved runs have no common seed/regime/update observations; no paired curve can be drawn.")
    frames = []
    for source, frame in [("student", student), ("teacher", teacher)]:
        selected = frame.merge(shared, on=keys, validate="one_to_one")
        frames.append(selected.assign(feature_source=source))
        discarded = len(frame) - len(selected)
        if discarded:
            notes.append(
                f"{SOURCE_LABELS[source]}: {discarded} unpaired observations omitted; no interpolation was used."
            )
    notes.append("Each point averages matching seed/regime/update observations from both runs; bands show ±1 seed SD.")
    return pd.concat(frames, ignore_index=True), notes


def plot_held_out_feature_curves(frame: pd.DataFrame, regime: str, target: Path, arm: str, incomplete: bool) -> Path:
    """Overlay the four measured held-out metrics on the optimizer-update axis."""
    selected = frame.loc[frame.regime.eq(regime)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, (metric, label, factor) in zip(axes.flat, PERFORMANCE_METRICS, strict=True):
        for source, source_label in SOURCE_LABELS.items():
            values = (
                selected.loc[selected.feature_source.eq(source)]
                .groupby("global_step")[metric]
                .agg(["mean", "std", "count"])
            )
            values = values.loc[values["count"].gt(0)].sort_index()
            if values.empty:
                continue
            x = values.index.to_numpy(dtype=float)
            y = values["mean"].to_numpy(dtype=float) * factor
            spread = values["std"].fillna(0).to_numpy(dtype=float) * factor
            ax.plot(
                x,
                y,
                label=source_label,
                color=COLORS[source],
                linestyle="-" if source == "student" else "--",
                marker="o",
                markersize=3,
            )
            ax.fill_between(x, y - spread, y + spread, color=COLORS[source], alpha=0.13)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel("Optimizer updates (exact saved checkpoints)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.92))
    detail = (
        "Only one feature source is measured; comparison incomplete"
        if incomplete
        else "Paired saved observations · mean ±1 seed SD"
    )
    fig.suptitle(f"Held-out {regime}: {arm}\n{detail}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def _cache_key(runs: dict[str, Path | None], arm: str, seeds: list[int] | None, regimes: tuple[str, ...]) -> str:
    """Invalidate cached plots when settings, helper code or either saved measurement file changes."""
    contract = {
        "arm": arm,
        "seeds": seeds,
        "regimes": list(regimes),
        "files": {},
        "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for source, run in runs.items():
        if run is not None:
            for name in ["external_metrics_by_step.csv", "protocol.json"]:
                path = run / name
                stat = path.stat()
                contract["files"][f"{source}/{name}"] = [str(path), stat.st_size, stat.st_mtime_ns]
    return hashlib.sha256(dumps_valid(contract).encode()).hexdigest()[:16]


def compare_saved_feature_curves(
    student_run: Path | str | None,
    teacher_run: Path | str | None,
    output_dir: Path | str,
    *,
    arm: str = "gmm_dynamic",
    seeds: list[int] | None = None,
    regimes: tuple[str, ...] = REGIMES,
) -> dict:
    """Reuse saved evaluations, or cached plots; this function never loads or trains any network."""
    runs = {
        "student": Path(student_run).resolve() if student_run is not None else None,
        "teacher": Path(teacher_run).resolve() if teacher_run is not None else None,
    }
    if all(run is None for run in runs.values()):
        raise FileNotFoundError(
            "No saved held-out results found. Select existing runs; training is never launched here."
        )
    if not regimes or set(regimes) - set(REGIMES):
        raise ValueError("Select all, daytime, dawn/dusk or night for held-out curves.")
    key = _cache_key(runs, arm, seeds, regimes)
    output = Path(output_dir).resolve() / key
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(Path(path).is_file() for path in [*cached["figures"], cached["observations"], cached["summary"]]):
            return {**cached, "cache_reused": True}
    notes, measured = [], {}
    for source, run in runs.items():
        frame = _read_metrics(run, arm, seeds) if run is not None else pd.DataFrame()
        if frame.empty:
            notes.append(
                f"{SOURCE_LABELS[source]}: no saved measurements for this selection. No substitute curve is inferred."
            )
        else:
            measured[source] = frame
    if not measured:
        raise ValueError(f"No saved held-out observations for arm={arm}, seeds={seeds}.")
    paired = len(measured) == 2
    if paired:
        frame, paired_notes = paired_held_out_rows(measured["student"], measured["teacher"])
        notes.extend(paired_notes)
        notes.extend(_protocol_notes(runs["student"], runs["teacher"]))
    else:
        source = next(iter(measured))
        frame = measured[source].assign(feature_source=source)
        notes.append("Only the available reference is shown. This is not a measured two-source comparison.")
    frame = frame.loc[frame.regime.isin(regimes)].sort_values(["feature_source", "regime", "seed", "global_step"])
    if frame.empty:
        raise ValueError("No saved measurements for the selected held-out regimes.")
    output.mkdir(parents=True, exist_ok=True)
    observations = output / "paired_observations.csv"
    frame.to_csv(observations, index=False)
    metrics = [item[0] for item in PERFORMANCE_METRICS]
    summary = frame.groupby(["feature_source", "regime", "global_step"])[metrics].agg(["mean", "std", "count"])
    summary_path = output / "held_out_curve_summary.csv"
    summary.to_csv(summary_path)
    figures = [
        str(
            plot_held_out_feature_curves(
                frame, regime, output / f"held_out_{regime.replace('/', '_')}.png", arm, not paired
            )
        )
        for regime in regimes
        if frame.regime.eq(regime).any()
    ]
    result = {
        "runs": {source: str(run) if run else None for source, run in runs.items()},
        "arm": arm,
        "paired": paired,
        "notes": notes,
        "figures": figures,
        "observations": str(observations),
        "summary": str(summary_path),
        "output_dir": str(output),
        "training_rerun": False,
        "models_loaded": False,
        "cache_reused": False,
    }
    manifest_path.write_text(dumps_valid(result), encoding="utf-8")
    return result
