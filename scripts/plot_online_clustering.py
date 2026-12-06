"""Render readable online-clustering figures from saved CSVs, without loading models or datasets."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TypedDict

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

METRICS = [
    ("linear_accuracy", "Linear probe accuracy (%)", 100, True),
    ("knn_accuracy", "Frozen kNN accuracy (%)", 100, True),
    ("masked_rgb_mse", "Reconstruction MSE", 1, False),
    ("rankme", "RankMe", 1, True),
]
LABELS = {
    "frozen_gmm": "Frozen GMM (warm-up clusters)",
    "gmm_fixed": "Online GMM · fixed K",
    "gmm_dynamic": "Online GMM · grow/prune",
    "periodic_offline_gmm": "Patch GMM · phase-end refit",
    "minibatch_kmeans": "Mini-batch k-means",
    "ema_kmeans": "EMA k-means",
    "spherical_kmeans": "Spherical k-means",
    "dpmeans": "Bounded DP-means",
    "dense": "Dense ViT",
}
COLORS = {
    "frozen_gmm": "#7b8ba4",
    "gmm_fixed": "#2378ae",
    "gmm_dynamic": "#d15b23",
    "periodic_offline_gmm": "#8056a3",
    "minibatch_kmeans": "#298c68",
    "ema_kmeans": "#088d99",
    "spherical_kmeans": "#b34785",
    "dpmeans": "#ac870e",
    "dense": "#222222",
}
REGIMES = {"daytime": ("Day", "#f4cc60"), "dawn/dusk": ("Dusk", "#cf96bb"), "night": ("Night", "#87a4d2")}


class PlotManifest(TypedDict):
    """Record exactly which saved run and rendered artifacts the notebook displays."""

    run_dir: str
    output_dir: str
    training_rerun: bool
    methods: list[str]
    figures: list[str]
    test_method: str


def is_baseline(arm: str) -> bool:
    """Architectural baselines are Dense and self-routing, separate from clustering alternatives."""
    return arm == "dense" or arm.startswith("self_k")


def method_role(arm: str) -> str:
    """Comparison role is independent of how much future knowledge a method receives."""
    return "Architectural baseline" if is_baseline(arm) else "Clustering alternative"


def knowledge_role(arm: str) -> str:
    """Keep retrospective capacity matching distinct from oracle clustering before training."""
    if arm.startswith("self_k"):
        return "Capacity-matched (retrospective K)"
    return "Minimum (same knowledge)"


def export_method_roles(methods: pd.DataFrame, output: Path) -> None:
    """Keep plotted reference categories explicit in the exported results."""
    roles = methods[["name", "label"]].copy()
    roles["plot_label"] = roles.name.map(lambda arm: method_label(arm, methods))
    roles["role"] = roles.name.map(method_role)
    roles["knowledge_level"] = roles.name.map(knowledge_role)
    roles["uses_future_knowledge"] = roles.name.str.startswith("self_k")
    roles["future_expert_count"] = roles.name.str.startswith("self_k")
    roles["future_anchors"] = False
    roles["full_data_oracle_clustering"] = False
    roles["knowledge_scope"] = roles.name.map(
        lambda arm: (
            "K selected from completed growing-method trajectories; no future anchors"
            if arm.startswith("self_k")
            else "First-situation warm-up only"
            if arm == "frozen_gmm"
            else "Completed regime x scene phases only"
            if arm == "periodic_offline_gmm"
            else "Observed stream only"
        )
    )
    roles.to_csv(output / "method_roles.csv", index=False)


def ordered_roles(methods: pd.DataFrame) -> pd.DataFrame:
    """Keep clustering alternatives above architectural baselines."""
    return pd.concat(
        [
            methods.loc[~methods.name.map(is_baseline)],
            methods.loc[methods.name.str.startswith("self_k")],
            methods.loc[methods.name.eq("dense")],
        ],
        ignore_index=True,
    )


def plot_final_metric(
    metrics: pd.DataFrame, methods: pd.DataFrame, metric_spec: tuple[str, str, int, bool], output: Path, panel: str
) -> Path:
    """Show a single metric with a visible tested-method/baseline divider and seed uncertainty."""
    metric, title, scale, higher = metric_spec
    ordered = ordered_roles(methods)
    tested_count = int((~ordered.name.map(is_baseline)).sum())
    fig, ax = plt.subplots(figsize=(14, max(6, len(ordered) * 0.39 + 1.7)), layout="constrained")
    data = metrics.loc[metrics.regime.eq("all")]
    ax.axhspan(tested_count - 0.5, len(ordered) - 0.5, color="#f0f0f0", zorder=0)
    if 0 < tested_count < len(ordered):
        ax.axhline(tested_count - 0.5, color="#aaaaaa", linewidth=1)
    for i, arm in enumerate(ordered.name):
        values = data.loc[data.arm.eq(arm)].groupby("seed")[metric].last().dropna() * scale
        if values.empty:
            continue
        shade = "#707070" if is_baseline(arm) else color(arm)
        marker = "s" if is_baseline(arm) else "o"
        ax.scatter(values, i + np.linspace(-0.08, 0.08, len(values)), color=shade, alpha=0.3, s=22)
        ax.errorbar(
            values.mean(),
            i,
            xerr=values.std() if len(values) > 1 else None,
            fmt=marker,
            color=shade,
            capsize=4,
            markersize=7,
        )
    ax.set_yticks(
        range(len(ordered)),
        [
            ("BASELINE" if is_baseline(arm) else "ALTERNATIVE") + "  ·  " + method_label(arm, methods)
            for arm in ordered.name
        ],
    )
    ax.invert_yaxis()
    ax.set_xlabel(title)
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"{panel.capitalize()} panel · {title}\n{'Higher' if higher else 'Lower'} is better",
        fontsize=16,
        fontweight="bold",
    )
    fig.supxlabel(
        "Circles: clustering alternatives. Gray squares and shaded rows: Dense / self-routing baselines. "
        "Seed means ± SD.",
        fontsize=10,
    )
    return save_figure(fig, output, f"final_{panel}_{metric}")


def comparison_series(
    ax: Axes,
    source: pd.DataFrame,
    column: str,
    scale: int,
    test_method: str,
    methods: pd.DataFrame,
    capacity: bool = False,
    include_all: bool = False,
    short_labels: bool = False,
) -> None:
    """Highlight the test and distinguish architectural baselines from clustering alternatives."""
    names = [
        name
        for name in ordered_roles(methods).name
        if (include_all or is_baseline(name) or name in {"frozen_gmm", "periodic_offline_gmm"}) and name != test_method
    ] + [test_method]
    self_index = 0
    for arm in names:
        part = source.loc[source.arm.eq(arm)]
        if part.empty or not part[column].notna().any():
            continue
        selected = arm == test_method
        baseline = is_baseline(arm)
        stats = part.groupby("global_step")[column].agg(["mean", "std", "median", "min", "max"])
        x = stats.index.to_numpy() - (1 if capacity else 0)
        y = stats["median" if capacity else "mean"] * scale
        prefix = "TESTED: " if selected else "BASELINE: " if baseline else "ALTERNATIVE [same knowledge]: "
        label = prefix + method_label(arm, methods)
        if short_labels:
            label = ("TESTED: " if selected else "") + method_label(arm, methods)
        if selected:
            shade = color(arm)
            style = "-"
        elif arm.startswith("self_k"):
            shade = ["#555555", "#999999"][self_index % 2]
            style = "--"
            self_index += 1
        else:
            shade = {"frozen_gmm": "#687d93", "periodic_offline_gmm": "#a57b42", "dense": "#333333"}.get(
                arm, color(arm)
            )
            style = "--"
        linewidth = 2.9 if selected else 1.4
        opacity = 1 if selected else 0.9
        if capacity:
            ax.step(x, y, where="post", color=shade, linestyle=style, linewidth=linewidth, alpha=opacity, label=label)
        else:
            ax.plot(
                x,
                y,
                color=shade,
                linestyle=style,
                linewidth=linewidth,
                alpha=opacity,
                label=label,
                zorder=4 if selected else 2,
            )
        if selected:
            low = stats["min"] if capacity else stats["mean"] - stats["std"].fillna(0)
            high = stats["max"] if capacity else stats["mean"] + stats["std"].fillna(0)
            ax.fill_between(
                x,
                low * scale,
                high * scale,
                color=shade,
                alpha=0.13,
                step="post" if capacity else None,
            )


def plot_test_metric(
    metrics: pd.DataFrame,
    methods: pd.DataFrame,
    phases: pd.DataFrame,
    steps: int,
    epochs: int,
    output: Path,
    test_method: str,
    metric_spec: tuple[str, str, int, bool],
    first_epoch: bool,
) -> Path:
    """One metric per figure, with independent comparison-role and future-knowledge labels."""
    metric, title, scale, higher = metric_spec
    horizon = steps if first_epoch else steps * epochs
    data = metrics.loc[metrics.regime.eq("all") & metrics.global_step.le(horizon)]
    fig, ax = plt.subplots(figsize=(13, 5.1), layout="constrained")
    comparison_series(ax, data, metric, scale, test_method, methods)
    decorate_time(ax, phases, steps, epochs, horizon, scenes=first_epoch)
    add_regime_header(ax, phases, steps, epochs, horizon)
    if metric == "masked_rgb_mse":
        ax.set_yscale("log")
    ax.set(xlabel="Optimizer update", ylabel=title + (" · log scale" if metric == "masked_rgb_mse" else ""))
    handles, labels = ax.get_legend_handles_labels()
    order = [i for i, label in enumerate(labels) if label.startswith("TESTED:")] + [
        i for i, label in enumerate(labels) if not label.startswith("TESTED:")
    ]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=9,
    )
    window = "First epoch" if first_epoch else "Complete training"
    fig.suptitle(
        f"{title} · {window}\n{method_label(test_method, methods)} versus baselines and clustering alternatives",
        fontsize=15,
        fontweight="bold",
    )
    fig.supxlabel(
        f"{'Higher' if higher else 'Lower'} is better. Bold = tested; dashed = comparison methods and baselines. "
        "Band = tested seed SD.",
        fontsize=9,
    )
    return save_figure(fig, output, f"trace_{'first_epoch' if first_epoch else 'full'}_{test_method}_{metric}")


def plot_test_capacity(
    diagnostics: pd.DataFrame,
    methods: pd.DataFrame,
    phases: pd.DataFrame,
    steps: int,
    epochs: int,
    output: Path,
    test_method: str,
) -> Path:
    """Keep expert counts in a dedicated figure, with reference capacities labeled as baselines."""
    fig, ax = plt.subplots(figsize=(13, 5.1), layout="constrained")
    comparison_series(ax, diagnostics, "trained_experts", 1, test_method, methods, capacity=True)
    decorate_time(ax, phases, steps, epochs, steps * epochs, scenes=True, scene_shading=True)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Optimizer update", ylabel="Active experts")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    fig.suptitle("Active experts", fontsize=15, fontweight="bold")
    fig.supxlabel(
        "Test curve: seed median; colored band: min–max across seeds. Counts are before each batch update.", fontsize=9
    )
    return save_figure(fig, output, f"experts_{test_method}")


def first_epoch_domains(phases: pd.DataFrame, by_scene: bool) -> pd.DataFrame:
    """Keep evaluation cohorts distinct from the domain currently arriving in the training stream."""
    if by_scene:
        domains = phases.copy()
        domains["evaluation_domain"] = "phase:" + domains.phase_key
        domains["domain_label"] = domains.apply(phase_label, axis=1)
        return domains
    domains = phases.groupby("regime", sort=False, as_index=False).agg(
        start_batch=("start_batch", "min"), end_batch=("end_batch", "max")
    )
    domains["evaluation_domain"] = domains.regime
    domains["domain_label"] = domains.regime.map(lambda regime: REGIMES.get(regime, (regime, ""))[0])
    return domains


def plot_first_epoch_domains(
    metrics: pd.DataFrame,
    methods: pd.DataFrame,
    phases: pd.DataFrame,
    domains: pd.DataFrame,
    output: Path,
    test_method: str,
    metric_spec: tuple[str, str, int, bool],
    group: str,
) -> Path:
    """Give every held-out cohort a roomy axis across the same first-epoch training timeline."""
    metric, title, scale, higher = metric_spec
    steps = int(phases.end_batch.max())
    fig, axes = plt.subplots(
        len(domains), 1, figsize=(14, 3.7 * len(domains) + 2.6), squeeze=False, layout="constrained"
    )
    for ax, (_, domain) in zip(axes[:, 0], domains.iterrows(), strict=True):
        part = metrics.loc[metrics.regime.eq(domain.evaluation_domain) & metrics.global_step.between(0, steps)]
        comparison_series(ax, part, metric, scale, test_method, methods)
        decorate_time(ax, phases, steps, 1, steps, scenes=True, scene_shading=True)
        add_regime_header(ax, phases, steps, 1, steps)
        ax.axvline(
            domain.start_batch,
            color="#b32129",
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label="Evaluated group: training entry / exit",
        )
        ax.axvline(domain.end_batch, color="#b32129", linestyle="--", linewidth=1.4, zorder=5)
        if metric == "masked_rgb_mse":
            ax.set_yscale("log")
        ax.set_ylabel(title + (" (log scale)" if metric == "masked_rgb_mse" else ""))
        ax.set_xlabel("Optimizer update in epoch 1")
        ax.set_title(
            f"Evaluate: {domain.domain_label}  |  Train on this group: "
            f"updates {int(domain.start_batch):,}-{int(domain.end_batch):,}",
            loc="left",
            pad=28,
            fontweight="bold",
        )
        # Show actual evaluation checkpoints, without making a sparse curve look batch-dense.
        for line in ax.lines:
            if line.get_label().startswith("TESTED:"):
                line.set_marker("o")
                line.set_markersize(3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: not labels[i].startswith("TESTED:"))
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="outside lower center",
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    group_title = {
        "by_regime": "By regime",
        "by_scene_daytime": "Day scenes",
        "by_scene_dawn_dusk": "Dusk scenes",
        "by_scene_night": "Night scenes",
    }.get(group, group.replace("_", " "))
    fig.suptitle(f"{title} | First epoch | {group_title}", fontsize=16, fontweight="bold")
    return save_figure(fig, output, f"first_epoch_{group}_{test_method}_{metric}")


def render_first_epoch_domains(
    run_dir: Path, output_dir: Path | None = None, test_method: str = "gmm_dynamic", include_scenes: bool = False
) -> PlotManifest:
    """Add first-epoch regime and regime-by-scene plots using saved held-out metrics only."""
    run_dir = Path(run_dir).resolve()
    output = Path(output_dir) if output_dir is not None else run_dir / "visualizations_readable/first_epoch_domains"
    output.mkdir(parents=True, exist_ok=True)
    methods = pd.read_csv(run_dir / "methods_and_baselines.csv")
    tested = [str(name) for name in methods.name if not is_baseline(str(name))]
    if test_method not in tested:
        raise ValueError(f"Select one tested online method: {tested}")
    phases = pd.read_csv(run_dir / "stream_phases.csv").sort_values("phase_id").reset_index(drop=True)
    metrics = pd.read_csv(run_dir / "external_metrics_by_step.csv")
    metrics = metrics.loc[metrics.global_step.between(0, int(phases.end_batch.max()))]
    coverage = first_epoch_domains(phases, by_scene=True)
    available = set(metrics.loc[metrics.arm.eq(test_method), "regime"])
    coverage["has_saved_evaluation"] = coverage.evaluation_domain.isin(available)
    coverage.to_csv(output / "evaluation_coverage.csv", index=False)
    export_method_roles(methods, output)
    # Retain raw per-seed values and explicit exposure state for independent checks.
    domain_metadata = pd.concat([first_epoch_domains(phases, by_scene=False), coverage], ignore_index=True)[
        ["evaluation_domain", "domain_label", "start_batch", "end_batch"]
    ]
    selected = metrics.merge(domain_metadata, left_on="regime", right_on="evaluation_domain", how="inner")
    selected["training_exposure"] = np.select(
        [selected.global_step.le(selected.start_batch), selected.global_step.le(selected.end_batch)],
        ["before exposure", "learning this group"],
        default="after exposure",
    )
    selected.to_csv(output / "first_epoch_domain_metrics.csv", index=False)
    figures = []
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        groups = [("by_regime", first_epoch_domains(phases, by_scene=False))]
        if include_scenes:
            groups.extend(
                ("by_scene_" + str(regime).replace("/", "_"), part)
                for regime, part in coverage.loc[coverage.has_saved_evaluation].groupby("regime", sort=False)
            )
        for group, group_domains in groups:
            domains = group_domains.loc[group_domains.evaluation_domain.isin(available)]
            if domains.empty:
                continue
            for metric_spec in METRICS:
                figures.append(
                    plot_first_epoch_domains(metrics, methods, phases, domains, output, test_method, metric_spec, group)
                )
    manifest: PlotManifest = {
        "run_dir": str(run_dir),
        "output_dir": str(output.resolve()),
        "training_rerun": False,
        "methods": methods.name.tolist(),
        "figures": [str(path.resolve()) for path in figures],
        "test_method": test_method,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def intuitive_groups(methods: pd.DataFrame, test_method: str) -> list[tuple[str, str, str, pd.DataFrame]]:
    """Partition references into separate visual spaces, with the same tested model in every space."""
    definitions = [
        ("gmm", "GMM alternatives", "#5f6f91", {"frozen_gmm", "gmm_fixed", "periodic_offline_gmm"}),
        (
            "online",
            "Other online clustering",
            "#99628b",
            {"minibatch_kmeans", "ema_kmeans", "spherical_kmeans", "dpmeans"},
        ),
        ("dense", "Dense baseline | same knowledge", "#666666", {"dense"}),
        (
            "self",
            "Self-routing baselines",
            "#777f8c",
            set(methods.loc[methods.name.str.startswith("self_k"), "name"]),
        ),
    ]
    return [
        (key, title, shade, methods.loc[methods.name.isin(names | {test_method})])
        for key, title, shade, names in definitions
    ]


def intuitive_panel(
    ax: Axes,
    source: pd.DataFrame,
    methods: pd.DataFrame,
    test_method: str,
    metric_spec: tuple[str, str, int, bool],
    phases: pd.DataFrame,
    heading: str,
    shade: str,
    exposure: tuple[int, int] | None = None,
    epochs: int = 1,
) -> None:
    """Use panel placement, a colored frame and short legends instead of lengthy role prefixes."""
    metric, title, scale, _higher = metric_spec
    steps = int(phases.end_batch.max())
    comparison_series(ax, source, metric, scale, test_method, methods, include_all=True, short_labels=True)
    horizon = steps * epochs
    decorate_time(ax, phases, steps, epochs, horizon, scenes=True, scene_shading=True)
    add_regime_header(ax, phases, steps, epochs, horizon)
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_color(shade)
    ax.spines["top"].set_linewidth(4)
    ax.set_facecolor("white")
    if exposure is not None:
        start, end = exposure
        ax.axvline(start, color="#b32129", linestyle="--", linewidth=1.2, zorder=5)
        ax.axvline(end, color="#b32129", linestyle="--", linewidth=1.2, zorder=5)
    if metric == "masked_rgb_mse":
        ax.set_yscale("log")
    ax.set_title(heading, loc="left", color=shade, fontweight="bold", fontsize=12, pad=27)
    ax.set(
        xlabel="Update in epoch 1" if epochs == 1 else "Optimizer update",
        ylabel=title + (" (log)" if metric == "masked_rgb_mse" else ""),
    )
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: not labels[i].startswith("TESTED:"))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=9, loc="best", framealpha=0.9)
    for line in ax.lines:
        if line.get_label().startswith("TESTED:"):
            line.set_marker("o")
            line.set_markersize(3)


def render_compact_report(
    run_dir: Path,
    output_dir: Path | None = None,
    test_method: str = "gmm_dynamic",
    window: str = "first_epoch",
    evaluation: str = "all",
) -> PlotManifest:
    """Render five figures for the overall query set or one regime; scenes only annotate the training timeline."""
    if window not in {"first_epoch", "full_training"}:
        raise ValueError("window must be 'first_epoch' or 'full_training'")
    run_dir = Path(run_dir).resolve()
    methods = pd.read_csv(run_dir / "methods_and_baselines.csv")
    if test_method not in set(methods.loc[~methods.name.map(is_baseline), "name"]):
        raise ValueError("Select a clustering method to highlight.")
    phases = pd.read_csv(run_dir / "stream_phases.csv").sort_values("phase_id").reset_index(drop=True)
    if evaluation not in {"all", *phases.regime.unique()}:
        raise ValueError("Choose evaluation='all' or a regime; regime x scene graphs are not part of this report.")
    output = (
        Path(output_dir)
        if output_dir is not None
        else (run_dir / "visualizations_readable/compact_report" / window / evaluation.replace("/", "_"))
    )
    output.mkdir(parents=True, exist_ok=True)
    saved_metrics = pd.read_csv(run_dir / "external_metrics_by_step.csv")
    overall = saved_metrics.loc[saved_metrics.regime.eq(evaluation)].copy()
    if overall.empty:
        raise ValueError(f"No saved evaluation rows for {evaluation!r}; scene scores are not a substitute.")
    steps = int(phases.end_batch.max())
    epochs = 1 if window == "first_epoch" else math.ceil(overall.global_step.max() / steps)
    overall = overall.loc[overall.global_step.between(0, steps * epochs)]
    overall.to_csv(output / "evaluation_metrics_plotted.csv", index=False)
    groups = intuitive_groups(methods, test_method)
    figures = []
    window_title = "First epoch" if window == "first_epoch" else "Full training"
    evaluation_title = (
        "Overall evaluation" if evaluation == "all" else f"{REGIMES.get(evaluation, (evaluation, ''))[0]} evaluation"
    )
    with plt.rc_context({"font.size": 11, "pdf.fonttype": 42}):
        for metric_spec in METRICS:
            metric, title, _scale, _higher = metric_spec
            fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True, layout="constrained")
            for ax, (_key, heading, shade, selected_methods) in zip(axes.flat, groups, strict=True):
                intuitive_panel(
                    ax, overall, selected_methods, test_method, metric_spec, phases, heading, shade, epochs=epochs
                )
            fig.suptitle(f"{title} | {evaluation_title} | {window_title}", fontsize=16, fontweight="bold")
            figures.append(save_figure(fig, output, f"overall_{test_method}_{metric}"))
        diagnostic_path = run_dir / "stream_diagnostics.csv"
        if diagnostic_path.is_file():
            diagnostics = pd.read_csv(diagnostic_path)
        else:
            diagnostics = pd.concat(
                [
                    pd.read_csv(path).assign(arm=path.parent.name)
                    for path in sorted(run_dir.glob("seed_*/*/stream_diagnostics.csv"))
                ],
                ignore_index=True,
            )
        diagnostics = diagnostics.loc[diagnostics.global_step.between(0, steps * epochs)]
        figures.append(plot_test_capacity(diagnostics, methods, phases, steps, epochs, output, test_method))
    export_method_roles(methods, output)
    manifest: PlotManifest = {
        "run_dir": str(run_dir),
        "output_dir": str(output.resolve()),
        "training_rerun": False,
        "methods": methods.name.tolist(),
        "figures": [str(p.resolve()) for p in figures],
        "test_method": test_method,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def capacity_baseline_roles(capacity: pd.DataFrame) -> pd.DataFrame:
    """Choose fixed self-routing capacities from observed counts, without consulting metric scores."""
    growing = capacity.loc[capacity.arm.isin(["gmm_dynamic", "dpmeans"])]
    source = capacity if growing.empty else growing
    counts = pd.to_numeric(source.active_experts, errors="raise")
    if counts.empty or not np.isfinite(counts).all() or (counts < 1).any() or (counts % 1 != 0).any():
        raise ValueError("Capacity history must contain positive integer active expert counts.")
    values = {"minimum": counts.min(), "average": counts.mean(), "maximum": counts.max()}
    return pd.DataFrame(
        [
            {
                "role": role,
                "observed_experts": float(value),
                "num_experts": int(np.floor(value + 0.5)),
                "arm": f"self_k{int(np.floor(value + 0.5))}",
                "source_methods": ", ".join(sorted(source.arm.unique())),
                "policy": "Pooled post-update active K; arithmetic mean rounded half up; no metric-score selection",
            }
            for role, value in values.items()
        ]
    )


def load_capacity_history(run_dir: Path) -> pd.DataFrame:
    """Read completed or in-progress trajectories without requiring an aggregate report."""
    aggregate = run_dir / "online_capacity_history.csv"
    if aggregate.is_file():
        return pd.read_csv(aggregate)
    paths = sorted(run_dir.glob("seed_*/*/adaptive_steps.csv"))
    if not paths:
        raise FileNotFoundError("No capacity history found; run clustering training before selecting baselines.")
    return pd.concat([pd.read_csv(path).assign(arm=path.parent.name) for path in paths], ignore_index=True)


def plot_capacity_baseline_metric(
    metrics: pd.DataFrame,
    methods: pd.DataFrame,
    roles: pd.DataFrame,
    phases: pd.DataFrame,
    output: Path,
    test_method: str,
    metric_spec: tuple[str, str, int, bool],
    horizon: int,
) -> Path:
    """Compare one online learner to the same fixed capacities on overall and regime-held-out populations."""
    metric, title, scale, higher = metric_spec
    if metric == "masked_rgb_mse":
        title = "MAE reconstruction MSE"
    steps = int(phases.end_batch.max())
    epochs = max(1, math.ceil(horizon / steps))
    styles = [
        (test_method, method_label(test_method, methods), color(test_method), "-"),
        ("dense", "Dense baseline", "#222222", "--"),
    ]
    for i, (arm, group) in enumerate(roles.groupby("arm", sort=False)):
        role_label = " / ".join(group.role)
        styles.append(
            (
                str(arm),
                f"Self-routing {role_label} K={int(group.num_experts.iloc[0])}",
                ["#8056a3", "#ac740e", "#347e83"][i],
                ["--", "-.", ":"][i],
            )
        )
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), sharex=True, layout="constrained")
    for ax, cohort in zip(axes.flat, ["all", *REGIMES], strict=True):
        source = metrics.loc[metrics.regime.eq(cohort)]
        decorate_time(ax, phases, steps, epochs, horizon, scenes=True, scene_shading=True)
        add_regime_header(ax, phases, steps, epochs, horizon)
        # Full runs can have many epochs: keep the hue key readable when individual spans are too narrow.
        for offset, (name, shade) in enumerate(REGIMES.values()):
            ax.text(
                0.67 + offset * 0.115,
                1.085,
                name,
                color="#555555",
                fontsize=9,
                transform=ax.transAxes,
                ha="center",
                va="center",
                bbox={"facecolor": shade, "alpha": 0.5, "edgecolor": "none", "pad": 2},
            )
        missing = []
        for arm, label, shade, linestyle in styles:
            part = source.loc[source.arm.eq(arm) & source[metric].notna()]
            if part.empty:
                missing.append(label)
                continue
            stats = part.groupby("global_step")[metric].agg(["mean", "std"])
            ax.plot(
                stats.index,
                stats["mean"] * scale,
                label=label,
                color=shade,
                linestyle=linestyle,
                linewidth=2.8 if arm == test_method else 1.6,
                marker="o",
                markersize=3,
                zorder=5 if arm == test_method else 3,
            )
            spread = stats["std"].fillna(0)
            ax.fill_between(
                stats.index,
                (stats["mean"] - spread) * scale,
                (stats["mean"] + spread) * scale,
                color=shade,
                alpha=0.10 if arm == test_method else 0.045,
            )
        if missing:
            ax.text(
                0.02,
                0.98 if metric == "masked_rgb_mse" else 0.02,
                "No saved scores:\n" + "\n".join(missing),
                transform=ax.transAxes,
                fontsize=8,
                va="top" if metric == "masked_rgb_mse" else "bottom",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
            )
        evaluation = "Overall" if cohort == "all" else REGIMES[cohort][0]
        ax.set_title(f"{evaluation} held-out evaluation", loc="left", fontweight="bold", pad=26)
        ax.set(xlabel="Optimizer update", ylabel=title)
        if metric == "masked_rgb_mse" and not source.empty and source[metric].dropna().gt(0).all():
            ax.set_yscale("log")
            ax.set_ylabel(title + " (log scale)")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.suptitle(
        f"{title} | {'Higher' if higher else 'Lower'} is better\n"
        f"{method_label(test_method, methods)} vs Dense and minimum / average / maximum K",
        fontsize=16,
        fontweight="bold",
    )
    fig.supxlabel(
        "Points = measured checkpoints; lines = seed means; bands = ±1 seed SD. "
        "Background hue = training regime; tint = scene.\n"
        "Evaluation cohorts stay fixed. Self-routing capacities use completed trajectories (retrospective). "
        "Average K is the rounded arithmetic mean; coincident capacities share a curve.",
        fontsize=10,
    )
    return save_figure(fig, output, f"capacity_baselines_{test_method}_{metric}")


def render_capacity_baseline_report(
    run_dir: Path,
    output_dir: Path | None = None,
    test_method: str = "gmm_dynamic",
    window: str = "full_training",
) -> PlotManifest:
    """Export four training traces with explicit coverage for missing minimum/average/maximum baselines."""
    if window not in {"first_epoch", "full_training"}:
        raise ValueError("window must be 'first_epoch' or 'full_training'")
    run_dir = Path(run_dir).resolve()
    methods = pd.read_csv(run_dir / "methods_and_baselines.csv")
    if test_method not in set(methods.loc[~methods.name.map(is_baseline), "name"]):
        raise ValueError("Select a saved clustering method to highlight.")
    roles = capacity_baseline_roles(load_capacity_history(run_dir))
    phases = pd.read_csv(run_dir / "stream_phases.csv").sort_values("phase_id").reset_index(drop=True)
    metrics = pd.read_csv(run_dir / "external_metrics_by_step.csv")
    arms = [test_method, "dense", *roles.arm.drop_duplicates()]
    metrics = metrics.loc[metrics.arm.isin(arms) & metrics.regime.isin(["all", *REGIMES])].copy()
    metrics = metrics.drop_duplicates(["arm", "seed", "regime", "global_step"], keep="last")
    if metrics.loc[metrics.arm.eq(test_method)].empty:
        raise ValueError(f"No saved overall or regime evaluations for {test_method!r}.")
    horizon = max(1, int(metrics.global_step.max()))
    if window == "first_epoch":
        horizon = min(horizon, int(phases.end_batch.max()))
    metrics = metrics.loc[metrics.global_step.between(0, horizon)]
    for metric, *_ in METRICS:
        if metric not in metrics:
            metrics[metric] = np.nan
    output = (
        Path(output_dir)
        if output_dir is not None
        else (run_dir / "visualizations_readable/capacity_baselines" / window / test_method)
    )
    output.mkdir(parents=True, exist_ok=True)
    roles["present_in_methods"] = roles.arm.isin(methods.name)
    roles["has_saved_scores"] = roles.arm.isin(metrics.arm)
    roles.to_csv(output / "capacity_baselines.csv", index=False)
    metrics.to_csv(output / "evaluation_metrics_plotted.csv", index=False)
    coverage = []
    for cohort in ["all", *REGIMES]:
        for arm in arms:
            for metric, *_ in METRICS:
                values = metrics.loc[metrics.regime.eq(cohort) & metrics.arm.eq(arm) & metrics[metric].notna()]
                coverage.append(
                    {
                        "regime": cohort,
                        "arm": arm,
                        "metric": metric,
                        "available": not values.empty,
                        "seeds": values.seed.nunique(),
                        "checkpoints": values.global_step.nunique(),
                        "last_step": None if values.empty else int(values.global_step.max()),
                    }
                )
    pd.DataFrame(coverage).to_csv(output / "evaluation_coverage.csv", index=False)
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        figures = [
            plot_capacity_baseline_metric(metrics, methods, roles, phases, output, test_method, spec, horizon)
            for spec in METRICS
        ]
    manifest: PlotManifest = {
        "run_dir": str(run_dir),
        "output_dir": str(output.resolve()),
        "training_rerun": False,
        "methods": arms,
        "figures": [str(path.resolve()) for path in figures],
        "test_method": test_method,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def regime_evaluation_groups(phases: pd.DataFrame, include_scenes: bool) -> list[tuple[str, pd.DataFrame]]:
    """Keep regime evaluation by default; scene-specific plots require an explicit opt-in."""
    groups = [("regimes", first_epoch_domains(phases, by_scene=False))]
    if include_scenes:
        groups.extend(
            (str(regime).replace("/", "_"), part)
            for regime, part in first_epoch_domains(phases, by_scene=True).groupby("regime", sort=False)
        )
    return groups


def render_intuitive_comparisons(
    run_dir: Path, output_dir: Path | None = None, test_method: str = "gmm_dynamic", include_scenes: bool = False
) -> PlotManifest:
    """Add physically separated first-epoch comparisons while preserving all earlier plot files."""
    run_dir = Path(run_dir).resolve()
    output = Path(output_dir) if output_dir is not None else run_dir / "visualizations_readable/intuitive_comparisons"
    output.mkdir(parents=True, exist_ok=True)
    methods = pd.read_csv(run_dir / "methods_and_baselines.csv")
    if test_method not in set(methods.loc[~methods.name.map(is_baseline), "name"]):
        raise ValueError("Select a clustering method to highlight.")
    phases = pd.read_csv(run_dir / "stream_phases.csv").sort_values("phase_id").reset_index(drop=True)
    steps = int(phases.end_batch.max())
    metrics = pd.read_csv(run_dir / "external_metrics_by_step.csv")
    metrics = metrics.loc[metrics.global_step.between(0, steps)]
    groups = intuitive_groups(methods, test_method)
    available = set(metrics.loc[metrics.arm.eq(test_method), "regime"])
    domains = regime_evaluation_groups(phases, include_scenes)
    figures = []
    with plt.rc_context({"font.size": 11, "pdf.fonttype": 42}):
        for metric_spec in METRICS:
            metric, title, _scale, higher = metric_spec
            fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True, layout="constrained")
            for ax, (_key, heading, shade, selected_methods) in zip(axes.flat, groups, strict=True):
                intuitive_panel(
                    ax,
                    metrics.loc[metrics.regime.eq("all")],
                    selected_methods,
                    test_method,
                    metric_spec,
                    phases,
                    heading,
                    shade,
                )
            fig.suptitle(
                f"{title} | First epoch",
                fontsize=17,
                fontweight="bold",
            )
            fig.supxlabel(
                f"{'Higher' if higher else 'Lower'} is better. "
                "Bold = tested; dashed = alternatives and baselines. Background: Day → Dusk → Night.",
                fontsize=10,
            )
            figures.append(save_figure(fig, output, f"overview_{test_method}_{metric}"))
            for domain_group, all_domains in domains:
                selected_domains = all_domains.loc[all_domains.evaluation_domain.isin(available)]
                if selected_domains.empty:
                    continue
                for family, family_groups in [("alternatives", groups[:2]), ("baselines", groups[2:])]:
                    fig, axes = plt.subplots(
                        len(selected_domains),
                        2,
                        figsize=(16, 4.2 * len(selected_domains) + 1.6),
                        sharex=True,
                        sharey="row",
                        squeeze=False,
                        layout="constrained",
                    )
                    for row_index, (_, domain) in enumerate(selected_domains.iterrows()):
                        source = metrics.loc[metrics.regime.eq(domain.evaluation_domain)]
                        for col_index, (_key, heading, shade, selected_methods) in enumerate(family_groups):
                            ax = axes[row_index, col_index]
                            intuitive_panel(
                                ax,
                                source,
                                selected_methods,
                                test_method,
                                metric_spec,
                                phases,
                                f"{domain.domain_label}\n{heading}",
                                shade,
                                exposure=(int(domain.start_batch), int(domain.end_batch)),
                            )
                            if col_index:
                                ax.set_ylabel("")
                    fig.suptitle(
                        f"{title} | First epoch | "
                        f"{'Baselines' if family == 'baselines' else 'Clustering alternatives'}",
                        fontsize=16,
                        fontweight="bold",
                    )
                    fig.supxlabel(
                        f"{'Higher' if higher else 'Lower'} is better. "
                        "Red dashed = evaluated group's entry / exit; gray dashed = other shifts. "
                        "Before entry = unseen; after exit = retention. Band = test seed SD.",
                        fontsize=10,
                    )
                    figures.append(save_figure(fig, output, f"{domain_group}_{family}_{test_method}_{metric}"))
    export_method_roles(methods, output)
    manifest: PlotManifest = {
        "run_dir": str(run_dir),
        "output_dir": str(output.resolve()),
        "training_rerun": False,
        "methods": methods.name.tolist(),
        "figures": [str(p.resolve()) for p in figures],
        "test_method": test_method,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def plot_test_shift_metric(
    diagnostics: pd.DataFrame,
    methods: pd.DataFrame,
    phases: pd.DataFrame,
    steps: int,
    epochs: int,
    output: Path,
    test_method: str,
    column: str,
    title: str,
    scale: int,
) -> Path:
    """Show one first-exposure diagnostic per figure, with phase-local smoothing and explicit roles."""
    selected = diagnostics.loc[diagnostics.global_step.le(steps)].copy()
    averaged = []
    for arm, part in selected.groupby("arm", sort=False):
        smooth = smooth_within_phases(part, column, 15)
        smooth[column] = smooth.smoothed
        smooth["arm"] = arm
        # Pre-update measurements belong immediately before the numbered optimizer update.
        smooth["global_step"] -= 1
        smooth["seed"] = 0
        averaged.append(smooth)
    fig, ax = plt.subplots(figsize=(13, 5.1), layout="constrained")
    comparison_series(ax, pd.concat(averaged, ignore_index=True), column, scale, test_method, methods)
    first = (
        selected.loc[selected.arm.eq(test_method) & selected.first_exposure_now.eq(True)]
        .groupby("global_step")[column]
        .mean()
    )
    ax.scatter(
        first.index - 1,
        first * scale,
        marker="D",
        color="#c33030",
        s=28,
        zorder=5,
        label="First exposure · tested method",
    )
    decorate_time(ax, phases, steps, epochs, steps, scenes=True)
    add_regime_header(ax, phases, steps, epochs, steps)
    ax.set(xlabel="Optimizer update in first epoch", ylabel=title)
    if column == "novel_patch_fraction":
        ax.set_ylim(-2, 102)
    elif column == "router_entropy":
        ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    fig.suptitle(
        f"{title}\n{method_label(test_method, methods)} versus baselines and clustering alternatives",
        fontsize=15,
        fontweight="bold",
    )
    fig.supxlabel(
        "Measured before learning the current batch. Smoothing resets at scene shifts. Red diamonds remain unsmoothed.",
        fontsize=9,
    )
    return save_figure(fig, output, f"shift_{test_method}_{column}")


def resolve_run(candidate: str | Path | None, root: Path) -> Path:
    """Prefer an explicitly selected run; otherwise find the latest completed saved experiment."""
    if candidate is not None:
        path = Path(candidate)
        if not path.is_absolute():
            path = root / path
        if not (path / "external_metrics_by_step.csv").is_file():
            raise FileNotFoundError(f"No saved metrics in {path}; choose an existing completed run.")
        return path
    base = root / "outputs/moe-router-online-clustering"
    for path in sorted(base.glob("*"), reverse=True):
        status = path / "status.json"
        if (
            status.is_file()
            and (path / "methods_and_baselines.csv").is_file()
            and (path / "external_metrics_by_step.csv").is_file()
        ):
            if json.loads(status.read_text(encoding="utf-8")).get("state") == "complete":
                return path
    raise FileNotFoundError("No completed online-clustering run found; set plot_run_dir to its saved folder.")


def method_label(arm: str, methods: pd.DataFrame) -> str:
    """Use short, consistent names with baseline capacity visible."""
    if arm.startswith("self_k"):
        return str(methods.set_index("name").loc[arm, "label"]).replace("Self-routing (", "Self-routing · ").rstrip(")")
    return LABELS.get(arm, arm)


def color(arm: str) -> str:
    """Keep method colors stable across every figure."""
    return COLORS.get(arm, "#666666" if arm.startswith("self_k") else "#9d3333")


def phase_label(row: pd.Series) -> str:
    """Show scene names alongside their outer regime."""
    return f"{REGIMES.get(str(row['regime']), (row['regime'], ''))[0]} · {str(row['location']).title()}"


def regime_spans(phases: pd.DataFrame, steps: int, epochs: int) -> list[tuple[float, float, str]]:
    """Collapse adjacent scene phases into the actual regime-major intervals."""
    spans = []
    for epoch in range(epochs):
        for regime, part in phases.groupby("regime", sort=False):
            spans.append(
                (
                    epoch * steps + float(part.start_batch.min()),
                    epoch * steps + float(part.end_batch.max()),
                    str(regime),
                )
            )
    return spans


def shade_scene_phases(ax: Axes, phases: pd.DataFrame, steps: int, epochs: int, horizon: int) -> None:
    """Encode outer regime with hue and inner scene type with a consistent tint."""
    scene_indices = {name: i for i, name in enumerate(phases.location.unique())}
    tones = [0.13, 0.26, 0.39, 0.19, 0.32, 0.23, 0.45]
    for epoch in range(epochs):
        for phase in phases.itertuples():
            start, end = epoch * steps + phase.start_batch, epoch * steps + phase.end_batch
            if start >= horizon:
                continue
            shade = REGIMES.get(str(phase.regime), (str(phase.regime), "#cccccc"))[1]
            ax.axvspan(
                start,
                min(end, horizon),
                color=shade,
                alpha=tones[scene_indices[phase.location] % len(tones)],
                zorder=0,
            )


def decorate_time(
    ax: Axes,
    phases: pd.DataFrame,
    steps: int,
    epochs: int,
    horizon: int,
    scenes: bool = False,
    scene_shading: bool = False,
) -> None:
    """Separate subtle regime shading from exact scene-shift markers without putting labels on the curves."""
    for start, end, regime in regime_spans(phases, steps, epochs):
        if start >= horizon:
            break
        if not scene_shading:
            ax.axvspan(
                start, min(end, horizon), color=REGIMES.get(regime, (regime, "#cccccc"))[1], alpha=0.085, zorder=0
            )
        if start:
            ax.axvline(start, color="#626262", linestyle="--", linewidth=0.75, alpha=0.7, zorder=1)
    if scene_shading:
        shade_scene_phases(ax, phases, steps, epochs, horizon)
    if scenes:
        for epoch in range(epochs):
            for phase_start in phases.start_batch:
                start = epoch * steps + phase_start
                if 0 < start < horizon:
                    ax.axvline(start, color="#777777", linestyle="--", linewidth=0.65, alpha=0.5, zorder=1)
    ax.set_xlim(0, horizon)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def add_regime_header(ax: Axes, phases: pd.DataFrame, steps: int, epochs: int, horizon: int) -> None:
    """Label regimes above the panel, using short names rather than repeated rotated scene text."""
    for start, end, regime in regime_spans(phases, steps, epochs):
        if start >= horizon:
            break
        if (min(end, horizon) - start) / horizon >= 0.055:
            ax.text(
                (start + min(end, horizon)) / 2,
                1.025,
                REGIMES.get(regime, (regime, ""))[0],
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=9,
                color="#555555",
            )


def save_figure(fig: Figure, output: Path, name: str) -> Path:
    """Export sharp raster and vector figures without changing existing training artifacts."""
    path = output / f"{name}.png"
    fig.savefig(path, dpi=145, facecolor="white", bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_timeline(phases: pd.DataFrame, output: Path) -> Path:
    """Give every phase, including one-batch scenes, a readable row and exact position."""
    height = max(5, 0.34 * len(phases) + 1.8)
    fig, (ax, details) = plt.subplots(
        1, 2, figsize=(15, height), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [3.2, 1.1]}
    )
    for i, row in phases.iterrows():
        shade = REGIMES.get(str(row.regime), (row.regime, "#cccccc"))[1]
        ax.barh(i, row.end_batch - row.start_batch, left=row.start_batch, color=shade, height=0.65)
        ax.plot(row.start_batch, i, "|", color="#333333", markersize=8)
        details.text(
            0, i, f"{int(row.start_batch):,}–{int(row.end_batch):,}       {int(row.images):,}", va="center", fontsize=10
        )
    ax.set_yticks(range(len(phases)), [f"{i + 1:02d}  {phase_label(row)}" for i, row in phases.iterrows()])
    ax.invert_yaxis()
    ax.set_xlabel("Optimizer update within one epoch")
    ax.set_title("Exact phase boundaries · Day → Dusk → Night", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    details.set(title="Updates             Images", xlim=(0, 1))
    details.axis("off")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Scene-shift timeline · short scenes are kept as separate rows", fontsize=16, fontweight="bold")
    return save_figure(fig, output, "01_phase_timeline")


def smooth_within_phases(rows: pd.DataFrame, column: str, window: int) -> pd.DataFrame:
    """Smooth only within the same epoch/phase, preserving discontinuities and first-batch observations."""
    average = rows.groupby(["epoch", "phase_id", "global_step"], as_index=False)[column].mean()
    average["smoothed"] = average.groupby(["epoch", "phase_id"], sort=False)[column].transform(
        lambda values: values.rolling(window, min_periods=1).mean()
    )
    return average.sort_values("global_step")


def plot_retention(
    metrics: pd.DataFrame, arm: str, methods: pd.DataFrame, phases: pd.DataFrame, horizon: int, output: Path
) -> Path | None:
    """Render a large, labeled per-method heatmap with a fixed accuracy scale and first-exposure marks."""
    data = metrics.loc[metrics.arm.eq(arm) & metrics.regime.str.startswith("phase:")]
    if data.empty:
        return None
    matrix = data.groupby(["regime", "global_step"]).linear_accuracy.mean().unstack("global_step")
    available = phases.loc[("phase:" + phases.phase_key).isin(matrix.index)]
    matrix = matrix.reindex("phase:" + available.phase_key)
    times = matrix.columns.to_numpy(dtype=float)
    edges = np.r_[times[0] - 0.5, (times[:-1] + times[1:]) / 2, times[-1] + 0.5]
    fig, ax = plt.subplots(figsize=(15, max(6, len(available) * 0.32 + 1.6)), layout="constrained")
    heatmap = ax.pcolormesh(
        edges, np.arange(len(available) + 1), matrix.to_numpy() * 100, vmin=0, vmax=100, cmap="viridis"
    )
    ax.set_yticks(np.arange(len(available)) + 0.5, [phase_label(row) for _, row in available.iterrows()])
    ax.invert_yaxis()
    for i, (_, phase) in enumerate(available.iterrows()):
        ax.plot(phase.start_batch, i + 0.5, "|", color="#ff5a49", markersize=12, markeredgewidth=2)
    ax.set(
        title=f"{method_label(arm, methods)} · retained scene accuracy", xlabel="Optimizer update", xlim=(0, horizon)
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.colorbar(heatmap, ax=ax, label="Linear probe accuracy (%)", shrink=0.8, pad=0.02)
    fig.supxlabel(
        "Rows follow training order. Red ticks mark first training exposure; "
        "later columns show retention or forgetting.",
        fontsize=10,
    )
    return save_figure(fig, output, f"retention_{arm}")


def render_saved_run(run_dir: Path, output_dir: Path | None = None, test_method: str = "gmm_dynamic") -> PlotManifest:
    """Read saved results and export figures only; no network, checkpoints, feature extraction or training."""
    run_dir = Path(run_dir).resolve()
    output = Path(output_dir) if output_dir is not None else run_dir / "visualizations_readable/single_metrics"
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))["protocol"]
    methods = pd.read_csv(run_dir / "methods_and_baselines.csv")
    tested_methods = [str(name) for name in methods.name if not is_baseline(str(name))]
    if test_method not in tested_methods:
        raise ValueError(f"Select one tested online method: {tested_methods}")
    phases = pd.read_csv(run_dir / "stream_phases.csv").sort_values("phase_id").reset_index(drop=True)
    metrics = pd.read_csv(run_dir / "external_metrics_by_step.csv")
    diagnostic_path = run_dir / "stream_diagnostics.csv"
    if diagnostic_path.is_file():
        diagnostics = pd.read_csv(diagnostic_path)
    else:
        diagnostics = pd.concat(
            [
                pd.read_csv(path).assign(arm=path.parent.name)
                for path in sorted(run_dir.glob("seed_*/*/stream_diagnostics.csv"))
            ],
            ignore_index=True,
        )
    steps = int(phases.end_batch.max())
    epochs = int(protocol.get("epochs", math.ceil(metrics.global_step.max() / steps)))
    final_step = int(metrics.global_step.max())
    confirmation = pd.read_csv(run_dir / "confirmation/external_metrics.csv")
    with plt.rc_context(
        {"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10, "savefig.facecolor": "white", "pdf.fonttype": 42}
    ):
        figures = [plot_timeline(phases, output)]
        for metric_spec in METRICS:
            figures.append(
                plot_final_metric(
                    metrics.loc[metrics.global_step.eq(final_step)], methods, metric_spec, output, "primary"
                )
            )
            figures.append(plot_final_metric(confirmation, methods, metric_spec, output, "confirmation"))
            for first_epoch in [False, True]:
                figures.append(
                    plot_test_metric(
                        metrics, methods, phases, steps, epochs, output, test_method, metric_spec, first_epoch
                    )
                )
        figures.append(plot_test_capacity(diagnostics, methods, phases, steps, epochs, output, test_method))
        for column, title, scale in [
            ("pre_update_reconstruction", "Pre-update reconstruction MSE", 1),
            ("novel_patch_fraction", "Novel patches (%)", 100),
            ("router_entropy", "Router entropy (0–1)", 1),
        ]:
            figures.append(
                plot_test_shift_metric(
                    diagnostics, methods, phases, steps, epochs, output, test_method, column, title, scale
                )
            )
        for arm in methods.name:
            retention = plot_retention(metrics, arm, methods, phases, final_step, output)
            if retention is not None:
                figures.append(retention)
    manifest: PlotManifest = {
        "run_dir": str(run_dir),
        "output_dir": str(output.resolve()),
        "training_rerun": False,
        "methods": methods.name.tolist(),
        "figures": [str(path.resolve()) for path in figures],
        "test_method": test_method,
    }
    export_method_roles(methods, output)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    """Run the plot-only command against an existing results directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Existing completed run (default: latest completed run).")
    parser.add_argument("--output-dir", type=Path, help="Figure destination (default: run/visualizations_readable).")
    parser.add_argument(
        "--test-method", default="gmm_dynamic", help="Online method to highlight against the reference baselines."
    )
    args = parser.parse_args()
    run = resolve_run(args.run_dir, Path(__file__).resolve().parents[1])
    manifest = render_saved_run(run, args.output_dir, args.test_method)
    print(f"Rendered {len(manifest['figures'])} figures from saved CSVs: {manifest['output_dir']}")


if __name__ == "__main__":
    main()
