"""Compare online expert creation with fixed-capacity controls using saved CSVs only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ONLINE_BASELINES = ("self_fixed_small", "self_fixed_budget", "dense")
PRIMARY_ARMS = ("gmm_dynamic", *ONLINE_BASELINES)
REFERENCE_ARMS = ("gmm_fixed", "gmm_preallocated", "frozen_gmm")
PERFORMANCE_METRICS = (
    ("linear_accuracy", "Linear probe accuracy (%)", 100),
    ("knn_accuracy", "Frozen kNN accuracy (%)", 100),
    ("masked_rgb_mse", "Masked RGB reconstruction MSE", 1),
    ("rankme", "RankMe", 1),
)
COMPARISON_GROUPS = (
    {
        "key": "limited_capacity",
        "title": "Expected weaker: ordinary online learners",
        "plot_title": "Creation vs online fixed-small MoE / Dense",
        "role": "primary",
        "arms": ("gmm_dynamic", "self_fixed_small", "dense"),
        "required": ("gmm_dynamic", "self_fixed_small"),
        "expectation": (
            "Hypothesis: the creation strategy improves adaptation over one-pass fixed-small MoE and Dense learners. "
            "These baselines share the declared student initialization, have no fitted clusters, "
            "and learn routers from the stream. "
            "The strategy also adds GMM guidance, so this comparison alone does not isolate expert creation. "
            "Expected weaker does not mean measured worse."
        ),
    },
    {
        "key": "preallocated_capacity",
        "title": "Stronger online baseline: full expert budget, no initial clusters",
        "plot_title": "Creation vs online full-budget MoE",
        "role": "primary",
        "arms": ("gmm_dynamic", "self_fixed_budget"),
        "required": ("gmm_dynamic", "self_fixed_budget"),
        "expectation": (
            "The fixed-full-budget MoE uses the shared student initialization and a learned router, "
            "without fitted clusters. "
            "Its expert count is declared before observing the stream. It has more initial capacity, "
            "but its accuracy need not be better. "
            "Test whether creation matches or improves performance with fewer expert-updates."
        ),
    },
    {
        "key": "cluster_ablation",
        "title": "Separate ablation: same past-only GMM, without expert creation",
        "plot_title": "Ablation: same GMM guidance, fixed expert count",
        "role": "ablation",
        "arms": ("gmm_dynamic", "gmm_fixed"),
        "required": ("gmm_dynamic", "gmm_fixed"),
        "expectation": (
            "Both models share the observed initial prefix and GMM guidance; only one can create experts. "
            "This separates creation from guidance. It is an ablation, not a cluster-free online baseline. "
            "The prefix must exclude all later unseen regimes."
        ),
    },
    {
        "key": "prefitted_capacity_reference",
        "title": "Separate reference: preallocated GMM clusters",
        "plot_title": "Preallocated GMM reference only",
        "role": "reference",
        "arms": ("gmm_preallocated",),
        "required": ("gmm_preallocated",),
        "expectation": (
            "This cluster-initialized comparison is outside the primary baselines. "
            "Its prefix-only fitting scope is recorded; it must not be described as a cold-start online learner. "
            "Any future-fitted or full-stream initialization belongs only in a separately labeled reference."
        ),
    },
    {
        "key": "warmup_reference",
        "title": "Separate diagnostic: warm-up-fitted reference",
        "plot_title": "Warm-up reference only",
        "role": "reference",
        "arms": ("frozen_gmm",),
        "required": ("frozen_gmm",),
        "expectation": (
            "This reference already has clusters fitted to the initial warm-up situation. "
            "It is excluded from primary baseline tables, paired effects and comparison plots. "
            "Its student continues learning; only the anchors stay frozen."
        ),
    },
)


def resolve_creation_run(candidate: str | Path | None, root: Path) -> Path:
    """Select an explicit run or the latest completed expert-creation experiment."""
    if candidate is not None:
        path = Path(candidate)
        path = path if path.is_absolute() else root / path
        if not (path / "external_metrics_by_step.csv").is_file():
            raise FileNotFoundError(f"No saved evaluation CSV in {path}")
        return path
    for path in sorted((root / "outputs/moe-online-expert-creation").glob("*"), reverse=True):
        status = path / "status.json"
        if status.is_file() and json.loads(status.read_text(encoding="utf-8")).get("state") == "complete":
            return path
    raise FileNotFoundError("No completed expert-creation run. Set report_run_dir to an existing run to review it.")


def first_pass_scores(metrics: pd.DataFrame, phases: pd.DataFrame) -> pd.DataFrame:
    """Measure first-pass outcomes at exact saved endpoints and retention after each regime's exit."""
    horizon = int(phases.end_batch.max())
    selected = metrics.loc[metrics.global_step.between(0, horizon)].copy()
    selected = selected.drop_duplicates(["arm", "seed", "regime", "global_step"], keep="last")
    domains = phases.groupby("regime", sort=False).end_batch.max().to_dict()
    rows = []
    for (arm, seed), data in selected.groupby(["arm", "seed"]):
        final = data.loc[data.regime.eq("all") & data.global_step.eq(horizon)]
        if len(final) != 1:
            raise ValueError(f"Missing exact first-pass endpoint at {horizon} for {arm}, seed {seed}")
        row = final.iloc[0]
        forgetting, exit_scores = [], []
        for regime, exit_step in domains.items():
            seen = data.loc[data.regime.eq(regime) & data.global_step.between(exit_step, horizon)]
            at_exit = seen.loc[seen.global_step.eq(exit_step)]
            at_end = seen.loc[seen.global_step.eq(horizon)]
            if len(at_exit) == len(at_end) == 1:
                exit_scores.append(float(at_exit.iloc[0].linear_accuracy) * 100)
                # Include the exit score and subsequent measured peaks; exclude pre-exposure scores.
                forgetting.append((seen.linear_accuracy.max() - at_end.iloc[0].linear_accuracy) * 100)
        rows.append(
            {
                "arm": arm,
                "seed": seed,
                "first_pass_step": horizon,
                "linear_accuracy_pct": float(row.linear_accuracy) * 100,
                "knn_accuracy_pct": float(row.knn_accuracy) * 100,
                "masked_rgb_mse": float(row.masked_rgb_mse),
                "rankme": float(row.rankme) if "rankme" in row else math.nan,
                "regime_exit_accuracy_pct": float(np.mean(exit_scores)) if exit_scores else math.nan,
                "forgetting_pp": float(np.mean(forgetting)) if forgetting else math.nan,
                "evaluated_regimes": len(forgetting),
                "final_experts": int(row.active_experts),
            }
        )
    return pd.DataFrame(rows)


def paired_creation_effects(scores: pd.DataFrame, references: tuple[str, ...] = ONLINE_BASELINES) -> pd.DataFrame:
    """Report paired seed differences with positive values always favoring online creation."""
    columns = ["reference", "metric", "creation_improvement", "ci95_low", "ci95_high", "paired_seeds"]
    growth = scores.loc[scores.arm.eq("gmm_dynamic")].set_index("seed")
    if growth.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for reference in scores.arm.unique():
        if reference not in references:
            continue
        control = scores.loc[scores.arm.eq(reference)].set_index("seed")
        common = growth.index.intersection(control.index)
        for metric, direction in [
            ("linear_accuracy_pct", 1),
            ("knn_accuracy_pct", 1),
            ("rankme", 1),
            ("regime_exit_accuracy_pct", 1),
            ("forgetting_pp", -1),
            ("masked_rgb_mse", -1),
        ]:
            delta = ((growth.loc[common, metric] - control.loc[common, metric]) * direction).dropna()
            if delta.empty:
                continue
            half = (
                student_t.ppf(0.975, len(delta) - 1) * delta.std() / math.sqrt(len(delta))
                if len(delta) > 1
                else math.nan
            )
            rows.append(
                dict(
                    zip(
                        columns,
                        [reference, metric, delta.mean(), delta.mean() - half, delta.mean() + half, len(delta)],
                        strict=True,
                    )
                )
            )
    return pd.DataFrame(rows, columns=columns)


def load_training_metrics(run: Path) -> pd.DataFrame:
    """Keep missing historical training evaluations explicitly absent."""
    path = run / "training_metrics_by_step.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def write_training_panel_report(
    metrics: pd.DataFrame, output: Path, methods: pd.DataFrame, phases: pd.DataFrame
) -> pd.DataFrame:
    """Export saved training-panel summaries when available, keeping older held-out-only runs readable."""
    if metrics.empty:
        return metrics
    metrics = metrics.loc[metrics.arm.isin(methods.name)]
    if metrics.empty:
        return metrics
    scores = first_pass_scores(metrics, phases)
    scores.to_csv(output / "training_first_pass_per_seed.csv", index=False)
    scores.groupby("arm").agg(
        {column: ["mean", "std"] for column in scores.columns if column not in {"arm", "seed", "first_pass_step"}}
    ).to_csv(output / "training_first_pass_summary.csv")
    return metrics


def first_exposure_scores(metrics: pd.DataFrame, phases: pd.DataFrame) -> pd.DataFrame:
    """Compare exact entry and exit checkpoints for later regimes, excluding the warm-up regime."""
    columns = [
        "arm",
        "seed",
        "regime",
        "metric",
        "entry_step",
        "exit_step",
        "before_exposure",
        "after_exposure",
        "improvement",
    ]
    boundaries = phases.groupby("regime", sort=False).agg(entry=("start_batch", "min"), exit_step=("end_batch", "max"))
    warmup_regime = phases.iloc[0].regime
    rows = []
    for (arm, seed), data in metrics.groupby(["arm", "seed"]):
        for regime, boundary in boundaries.iterrows():
            if regime == warmup_regime:
                continue
            domain = (
                data.loc[data.regime.eq(regime)].drop_duplicates("global_step", keep="last").set_index("global_step")
            )
            if boundary.entry not in domain.index or boundary.exit_step not in domain.index:
                continue
            for metric, _label, scale in PERFORMANCE_METRICS:
                before, after = (
                    domain.loc[boundary.entry, metric] * scale,
                    domain.loc[boundary.exit_step, metric] * scale,
                )
                gain = (after - before) * (-1 if metric == "masked_rgb_mse" else 1)
                rows.append(
                    dict(
                        zip(
                            columns,
                            [arm, seed, regime, metric, boundary.entry, boundary.exit_step, before, after, gain],
                            strict=True,
                        )
                    )
                )
    return pd.DataFrame(rows, columns=columns)


def initialization_audit(methods: pd.DataFrame) -> pd.DataFrame:
    """Require recorded cluster-free initialization and no future data for primary online baselines."""
    treatment = methods.loc[methods.name.eq("gmm_dynamic")].to_dict("records")
    shared_mae_hash = treatment[0].get("student_weights_sha256", "") if len(treatment) == 1 else ""
    verified_mae = (
        len(treatment) == 1
        and treatment[0].get("student_initialization") == "mae_pretrained"
        and isinstance(shared_mae_hash, str)
        and len(shared_mae_hash) == 64
        and all(character in "0123456789abcdef" for character in shared_mae_hash)
    )
    rows = []
    for method in methods.to_dict("records"):
        name = method["name"]
        scope = method.get("initialization_scope", "unrecorded")
        future = method.get("uses_future_data", "unrecorded")
        expected_mode = "dense" if name == "dense" else "self"
        matched_mae = (
            verified_mae
            and scope == "mae_pretrained_no_clusters"
            and method.get("student_initialization") == "mae_pretrained"
            and method.get("student_weights_sha256") == shared_mae_hash
        )
        eligible = (
            name in ONLINE_BASELINES
            and ((scope == "random_no_clusters" and not verified_mae) or matched_mae)
            and str(future).lower() == "false"
            and method.get("mode") == expected_mode
        )
        prefix_eligible = (
            scope == "observed_initial_prefix" and str(future).lower() == "false" and method.get("mode") == "adaptive"
        )
        rows.append(
            {
                "name": name,
                "initialization_scope": scope,
                "student_initialization": method.get("student_initialization", "unrecorded"),
                "student_weights_sha256": method.get("student_weights_sha256", "unrecorded"),
                "uses_future_data": future,
                "baseline_eligible": eligible,
                "prefix_eligible": prefix_eligible,
                "role": "primary_online_baseline"
                if eligible
                else "treatment"
                if name == "gmm_dynamic"
                else "separate_comparison",
            }
        )
    return pd.DataFrame(rows)


def comparison_group_specs(methods: pd.DataFrame) -> list[dict]:
    """Keep uncertain or future-informed baseline candidates in their own reference group."""
    groups = [dict(group) for group in COMPARISON_GROUPS]
    if "routing_feature_source" in methods and methods.routing_feature_source.eq("current_student_shared_trunk").any():
        ablation = next(group for group in groups if group["key"] == "cluster_ablation")
        ablation.update(
            title="Separate ablation: shared prefix calibration, live student features",
            plot_title="Ablation: live student features, fixed expert count",
            expectation=(
                "Both models share initial-prefix PCA, scales and clusters, and use the same GMM update rule. "
                "Each extracts features from its own current student; features and guidance targets may diverge "
                "as the students learn. Only one can create experts. This comparison includes representation "
                "feedback and is not an identical-target ablation."
            ),
        )
    invalid_baseline = methods.name.isin(ONLINE_BASELINES) & ~methods.baseline_eligible
    invalid_prefix = methods.name.isin(["gmm_dynamic", "gmm_fixed"]) & ~methods.prefix_eligible
    excluded = tuple(methods.loc[invalid_baseline | invalid_prefix, "name"])
    if excluded:
        groups.append(
            {
                "key": "excluded_initialization_reference",
                "title": "Separate reference: future-informed or unverified initialization",
                "plot_title": "Initialization reference only",
                "role": "reference",
                "arms": excluded,
                "required": excluded,
                "expectation": (
                    "Initialization does not meet the recorded cluster-free, no-future-data baseline contract. "
                    "These scores are comparisons only."
                ),
            }
        )
    return groups


def export_comparison_groups(
    metrics: pd.DataFrame,
    training: pd.DataFrame,
    scores: pd.DataFrame,
    phases: pd.DataFrame,
    methods: pd.DataFrame,
    output: Path,
    events: list[dict],
) -> list[dict]:
    """Export independent hypothesis groups and keep the warm-up reference outside all primary comparisons."""
    groups = []
    for spec in comparison_group_specs(methods):
        if spec["role"] == "primary":
            candidates = methods.loc[
                (methods.name.eq("gmm_dynamic") & methods.prefix_eligible) | methods.baseline_eligible
            ]
        elif spec["role"] == "ablation":
            candidates = methods.loc[methods.prefix_eligible]
        else:
            candidates = methods
        missing = sorted(set(spec["required"]) - set(candidates.name))
        group = {**spec, "available": not missing, "missing_methods": missing, "figures": [], "trajectory_figures": []}
        groups.append(group)
        if missing:
            continue
        members = candidates.loc[candidates.name.isin(spec["arms"])]
        selected = metrics.loc[metrics.arm.isin(members.name)]
        selected_scores = scores.loc[scores.arm.isin(members.name)]
        target = output / spec["key"]
        target.mkdir(parents=True, exist_ok=True)
        selected_scores.to_csv(target / "first_pass_per_seed.csv", index=False)
        selected_scores.groupby("arm").agg(
            {
                column: ["mean", "std"]
                for column in selected_scores.columns
                if column not in {"arm", "seed", "first_pass_step"}
            }
        ).to_csv(target / "first_pass_summary.csv")
        controls = tuple(arm for arm in spec["arms"] if arm != "gmm_dynamic")
        paired_creation_effects(selected_scores, controls).to_csv(target / "paired_creation_effects.csv", index=False)
        first_exposure_scores(selected, phases).to_csv(target / "first_exposure_later_regimes.csv", index=False)
        seen = write_training_panel_report(training, target, members, phases)
        group.update(
            output_dir=str(target.resolve()), methods=members.name.tolist(), has_training_metrics=not seen.empty
        )
        group_events = [event for event in events if event["arm"] in set(members.name)]
        group["trajectory_figures"] = plot_held_out_trajectories(
            selected, phases, members, target, group_events, spec["plot_title"]
        )
        group["figures"].extend(group["trajectory_figures"])
        if spec["role"] != "reference":
            group["figures"].extend(
                plot_creation_comparison(selected, phases, members, target, group_events, spec["plot_title"])
            )
        group["figures"].extend(
            plot_performance_panels(selected, seen, phases, members, target, group_events, spec["plot_title"])
        )
    return groups


def routing_feature_notes(protocol: dict) -> list[str]:
    """Disclose the changing guidance space of experiments that use live student features."""
    if protocol.get("routing_feature_source") != "current_student_shared_trunk":
        return []
    return [
        "Routing uses detached patch features from each current student's shared trunk before its first MoE block. "
        "No frozen feature teacher is used. PCA/scales are fixed from the initial observed prefix; "
        "student features evolve during training, so same-GMM arms may receive different targets."
    ]


def report_creation_run(run_dir: Path, output_dir: Path | None = None) -> dict:
    """Export the creation comparison, capacity costs and plots without loading or training a model."""
    run = Path(run_dir).resolve()
    output = Path(output_dir) if output_dir is not None else run / "expert_creation_report"
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))["protocol"]
    methods = pd.read_csv(run / "methods_and_baselines.csv")
    methods = methods.loc[methods.name.isin([*PRIMARY_ARMS, *REFERENCE_ARMS])]
    information = initialization_audit(methods)
    information.to_csv(output / "initialization_audit.csv", index=False)
    methods = methods.merge(
        information[["name", "baseline_eligible", "prefix_eligible"]], on="name", validate="one_to_one"
    )
    phases = pd.read_csv(run / "stream_phases.csv").sort_values("phase_id")
    metrics = pd.read_csv(run / "external_metrics_by_step.csv")
    metrics = metrics.loc[metrics.arm.isin(methods.name)]
    horizon = int(phases.end_batch.max())
    scores = first_pass_scores(metrics, phases)
    events = []
    for i, row in scores.iterrows():
        folder = run / f"seed_{row.seed}" / str(row.arm)
        diagnostic = folder / "stream_diagnostics.csv"
        if diagnostic.is_file():
            observed = pd.read_csv(diagnostic)
            observed = observed.loc[observed.global_step.between(1, horizon)]
            if observed.global_step.nunique() != horizon:
                raise ValueError(f"Incomplete first-pass diagnostics for {row.arm}, seed {row.seed}")
            scores.loc[i, "expert_updates"] = observed.trained_experts.sum()
            scores.loc[i, "mean_active_experts"] = observed.trained_experts.mean()
            scores.loc[i, "batch_mean_pre_update_mse"] = observed.pre_update_reconstruction.mean()
        path = folder / "adaptive_events.csv"
        if path.is_file():
            saved = pd.read_csv(path)
            saved = saved.loc[saved.global_step.between(1, horizon)].copy()
            saved["arm"], saved["seed"] = row.arm, row.seed
            for event in saved.to_dict("records"):
                # State changes happen AFTER this update; the new expert is used on the next batch.
                phase = phases.loc[
                    (phases.start_batch < event["global_step"]) & (phases.end_batch >= event["global_step"])
                ]
                event["observed_situation"] = phase.iloc[0].phase_key
                event["first_used_step"] = event["global_step"] + 1
                events.append(event)
            scores.loc[i, "created_experts"] = saved.action.isin(["split", "birth"]).sum()
            scores.loc[i, "pruned_experts"] = saved.action.eq("prune").sum()
        else:
            scores.loc[i, ["created_experts", "pruned_experts"]] = 0
    primary_methods = methods.loc[
        (methods.name.eq("gmm_dynamic") & methods.prefix_eligible) | methods.baseline_eligible
    ]
    primary_scores = scores.loc[scores.arm.isin(primary_methods.name)]
    primary_scores.to_csv(output / "first_pass_per_seed.csv", index=False)
    effects = paired_creation_effects(primary_scores)
    effects.to_csv(output / "paired_creation_effects.csv", index=False)
    pd.DataFrame(events, columns=None if events else ["arm", "seed", "global_step", "action"]).to_csv(
        output / "creation_events.csv", index=False
    )
    summary = primary_scores.groupby("arm").agg(
        {
            column: ["mean", "std"]
            for column in primary_scores.columns
            if column not in {"arm", "seed", "first_pass_step"}
        }
    )
    summary.to_csv(output / "first_pass_summary.csv")
    training_metrics = load_training_metrics(run)
    write_training_panel_report(training_metrics, output, primary_methods, phases)
    missing = sorted(set(PRIMARY_ARMS) - set(primary_methods.name))
    notes = []
    if training_metrics.empty:
        notes.append(
            "No saved training-panel metrics in this run; training performance is not inferred from loss logs."
        )
    else:
        notes.append(
            "Training curves evaluate an observed-only sample of training clips with the same support-fitted readouts "
            "and fixed reconstruction masks as held-out evaluation. The panel grows as clips are first observed."
        )
    if missing:
        notes.append(
            "Missing or initialization-ineligible primary models: "
            + ", ".join(missing)
            + ". This run cannot establish the new single-pass comparison."
        )
    adaptive = protocol.get("clustering_settings", {}).get("adaptive", {})
    if adaptive.get("allow_pruning", True):
        notes.append("Pruning was enabled or not recorded: results combine creation with removal.")
    if int(protocol.get("epochs", 1)) > 1:
        notes.append("Only the first pass is scored here; later replay epochs are excluded.")
    notes.extend(routing_feature_notes(protocol))
    notes.append(
        "Expert-updates measure capacity exposure, not FLOPs or isolated training time; "
        "all experts run in this full-mixture model."
    )
    notes.append(
        "Higher exit accuracy and lower forgetting support adaptation/retention; "
        "more experts alone is not evidence of benefit."
    )
    notes.append(
        "Primary online baselines have no fitted clusters. The creation method and GMM ablations use only "
        "the initial observed prefix; later-regime entry/exit tables exclude that prefix's regime. "
        "Unseen means not previously used for student updates or anchor fitting in this stream, "
        "not absent from external student/teacher pretraining."
    )
    groups = export_comparison_groups(metrics, training_metrics, scores, phases, methods, output, events)
    figures = [path for group in groups for path in group["figures"]]
    manifest = {
        "run_dir": str(run),
        "output_dir": str(output.resolve()),
        "training_rerun": False,
        "first_pass_step": horizon,
        "missing_primary_controls": missing,
        "has_training_metrics": not training_metrics.empty,
        "comparison_groups": groups,
        "initialization_audit": str((output / "initialization_audit.csv").resolve()),
        "notes": notes,
        "figures": figures,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def plot_creation_comparison(
    metrics: pd.DataFrame,
    phases: pd.DataFrame,
    methods: pd.DataFrame,
    output: Path,
    events: list[dict],
    comparison_title: str | None = None,
) -> list[str]:
    """Place first-pass accuracy beside expert counts and mark actual creation events."""
    horizon = int(phases.end_batch.max())
    data = metrics.loc[metrics.global_step.between(0, horizon) & metrics.regime.eq("all")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for method in methods.to_dict("records"):
        part = data.loc[data.arm.eq(method["name"])]
        if part.empty:
            continue
        average = part.groupby("global_step")[["linear_accuracy", "active_experts"]].mean()
        style = method_style(method["name"])
        axes[0].plot(average.index, average.linear_accuracy * 100, label=method["label"], **style)
        axes[1].step(average.index, average.active_experts, where="post", **style)
    for ax in axes:
        highlight_stream(ax, phases, horizon, events)
    axes[0].set_ylabel("Held-out linear accuracy (%)")
    axes[1].set_ylabel("Active experts at evaluation")
    axes[1].set_xlabel("Optimizer update, first stream pass only")
    highlight_legend(axes[0], methods)
    fig.suptitle(
        comparison_title or "Does creating experts online improve learning through the stream?", fontweight="bold"
    )
    fig.supxlabel(
        "Bold orange = online creation · dashed = fixed capacity · "
        "background = Day / Dusk / Night · triangles = creation",
        fontsize=9,
    )
    path = output / "first_pass_creation_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [str(path.resolve())]


def method_style(arm: str) -> dict:
    """Keep the creation intervention prominent and capacity controls recognizable across every panel."""
    colors = {
        "gmm_dynamic": "#d65a16",
        "self_fixed_small": "#34769f",
        "self_fixed_budget": "#7964a0",
        "gmm_fixed": "#34769f",
        "gmm_preallocated": "#7964a0",
        "frozen_gmm": "#8996a3",
        "dense": "#555555",
    }
    return {
        "color": colors.get(arm, "#8996a3"),
        "linestyle": "-" if arm == "gmm_dynamic" else ":" if arm == "frozen_gmm" else "--",
        "linewidth": 3.0 if arm == "gmm_dynamic" else 1.6,
        "alpha": 1.0 if arm == "gmm_dynamic" else 0.85,
        "zorder": 5 if arm == "gmm_dynamic" else 3,
    }


def highlight_stream(ax: plt.Axes, phases: pd.DataFrame, horizon: int, events: list[dict]) -> None:
    """Shade the actual regime intervals and mark online expert creation without smoothing across shifts."""
    colors = {"daytime": "#fff2ce", "dawn/dusk": "#f3e2ed", "night": "#e3ecf8"}
    labels = {"daytime": "DAY", "dawn/dusk": "DUSK", "night": "NIGHT"}
    for regime, part in phases.groupby("regime", sort=False):
        start, end = int(part.start_batch.min()), int(part.end_batch.max())
        tint = colors.get(regime, "#eeeeee")
        ax.axvspan(start, end, color=tint, alpha=0.65, zorder=0)
        ax.axvline(start, color="#8d9298", linestyle=":", linewidth=0.8, zorder=1)
        ax.text(
            (start + end) / 2,
            1.015,
            labels.get(regime, regime),
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#555555",
            bbox={"facecolor": tint, "edgecolor": "none", "pad": 2},
        )
    births = sorted(
        {e["global_step"] for e in events if e["arm"] == "gmm_dynamic" and e["action"] in {"split", "birth"}}
    )
    for step in births:
        ax.axvline(step, color="#d65a16", alpha=0.24, linewidth=1.1, zorder=1)
        ax.plot(step, 0.985, marker="v", color="#d65a16", markersize=5, transform=ax.get_xaxis_transform(), zorder=6)
    ax.set_xlim(0, horizon)
    ax.grid(axis="y", color="#999999", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)


def highlight_legend(ax: plt.Axes, methods: pd.DataFrame) -> None:
    """Reinforce the intervention's label while keeping all control labels legible."""
    legend = ax.legend(fontsize=7, facecolor="white", framealpha=0.94)
    labels = set(methods.loc[methods.name.eq("gmm_dynamic"), "label"])
    for label in legend.get_texts():
        if label.get_text() in labels:
            label.set_fontweight("bold")
            label.set_color("#b84b10")


def plot_held_out_trajectories(
    metrics: pd.DataFrame,
    phases: pd.DataFrame,
    methods: pd.DataFrame,
    output: Path,
    events: list[dict[str, object]] | None = None,
    comparison_title: str | None = None,
) -> list[str]:
    """Export four-metric held-out trajectories, overall then in regime rows, as PNG and SVG."""
    horizon = int(phases.end_batch.max())
    data = metrics.loc[metrics.global_step.between(0, horizon) & metrics.arm.isin(methods.name)].copy()
    if "panel" in data:
        data = data.loc[data.panel.eq("held_out")]
    # A repeated final evaluation must not give a seed extra weight in the mean or SD.
    data = data.drop_duplicates(["arm", "seed", "regime", "global_step"], keep="last")
    regimes = phases.regime.drop_duplicates().tolist()
    labels = {"all": "Overall", "daytime": "Day", "dawn/dusk": "Dusk", "night": "Night"}
    titles = ["Linear Probe", "kNN", "MAE Reconstruction", "RankMe"]
    figures = []
    output.mkdir(parents=True, exist_ok=True)
    for scope, domains in [("overall", ["all"]), ("by_regime", regimes)]:
        overall = scope == "overall"
        fig, axes = plt.subplots(
            2 if overall else len(domains),
            2 if overall else 4,
            figsize=(13, 8) if overall else (20, 3.5 * len(domains) + 1),
            sharex=True,
            sharey=False if overall else "col",
            squeeze=False,
            layout="constrained",
        )
        handles = {}
        panels = [
            (domain, metric, title)
            for domain in domains
            for metric, title in zip(PERFORMANCE_METRICS, titles, strict=True)
        ]
        for ax, (domain, (metric, ylabel, scale), title) in zip(axes.flat, panels, strict=True):
            panel = data.loc[data.regime.eq(domain)]
            if metric in panel:
                for method in methods.to_dict("records"):
                    stats = panel.loc[panel.arm.eq(method["name"])].groupby("global_step")[metric].agg(["mean", "std"])
                    if stats["mean"].notna().sum() == 0:
                        continue
                    style = method_style(method["name"])
                    (line,) = ax.plot(
                        stats.index, stats["mean"] * scale, label=method["label"], marker=".", markersize=4, **style
                    )
                    handles[method["label"]] = line
                    spread = stats["std"].fillna(0)
                    ax.fill_between(
                        stats.index,
                        (stats["mean"] - spread) * scale,
                        (stats["mean"] + spread) * scale,
                        color=style["color"],
                        alpha=0.13 if method["name"] == "gmm_dynamic" else 0.05,
                    )
            if not ax.lines:
                ax.text(0.5, 0.5, "No saved held-out measurements", ha="center", transform=ax.transAxes)
            highlight_stream(ax, phases, horizon, events or [])
            domain_label = labels.get(domain, domain)
            ax.set_title(title if overall else f"{domain_label} clips | {title}", pad=26, fontweight="bold")
            ax.set_ylabel(ylabel)
        fig.suptitle(
            "Held-out clips: "
            + ("overall" if overall else "per regime")
            + "\n"
            + (comparison_title or "Online learning"),
            fontweight="bold",
        )
        fig.supxlabel(
            "Optimizer update, first stream pass\n"
            "Lines = seed mean; bands = ±1 seed SD; background = training regime; triangles = expert creation",
            fontsize=10,
        )
        if handles:
            fig.legend(
                handles.values(),
                handles.keys(),
                loc="upper center",
                bbox_to_anchor=(0.5, -0.01),
                ncol=min(2, len(handles)),
                fontsize=10,
                frameon=False,
            )
        path = output / f"held_out_metrics_{scope}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
        figures.append(str(path.resolve()))
    return figures


def plot_expert_utilization(
    usage: pd.DataFrame,
    phases: pd.DataFrame,
    output: Path,
    arm: str = "gmm_dynamic",
    seed: int = 13,
) -> str:
    """Stack held-out clean router mass by stable expert ID, overall and for each stream regime."""
    horizon = int(phases.end_batch.max())
    domains = ["all", *phases.regime.drop_duplicates().tolist()]
    labels = {"all": "Overall", "daytime": "Day", "dawn/dusk": "Dusk", "night": "Night"}
    selected = usage.copy()
    if not selected.empty:
        selected = selected.loc[
            selected.arm.eq(arm) & selected.seed.eq(seed) & selected.global_step.between(0, horizon)
        ]
        selected = selected.loc[selected.panel.eq("held_out")]
        selected = selected.drop_duplicates(["regime", "global_step", "expert_id"], keep="last")
        snapshots = selected.groupby(["regime", "global_step"])
        if (
            not np.isfinite(selected.router_mass).all()
            or selected.router_mass.lt(0).any()
            or not np.allclose(snapshots.router_mass.sum(), 1.0, atol=1e-5)
            or not (snapshots.size() == snapshots.active_experts.first()).all()
        ):
            raise ValueError("Expert-utilization snapshots must contain every active expert and sum to one.")
    experts = sorted(selected.expert_id.unique()) if not selected.empty else []
    colors = [plt.get_cmap("tab20")(int(expert) % 20) for expert in experts]
    fig, axes = plt.subplots(
        math.ceil(len(domains) / 2), 2, figsize=(14, 8), sharex=True, sharey=True, squeeze=False, layout="constrained"
    )
    boundaries = phases.groupby("regime", sort=False).start_batch.min().tolist()[1:]
    for ax, domain in zip(axes.flat, domains, strict=False):
        panel = selected.loc[selected.regime.eq(domain)] if not selected.empty else selected
        if panel.empty:
            ax.text(0.5, 0.5, "Per-expert utilization was not recorded", ha="center", transform=ax.transAxes)
        else:
            values = panel.pivot(index="global_step", columns="expert_id", values="router_mass")
            values = values.reindex(columns=experts).fillna(0).sort_index()
            ax.stackplot(
                values.index,
                values.to_numpy().T * 100,
                labels=[f"Expert {i}" for i in experts],
                colors=colors,
                step="post",
                alpha=0.9,
            )
        for step in [0, *boundaries, horizon]:
            ax.axvline(step, color="#333333", linestyle=":", linewidth=1, alpha=0.65)
        ax.set_title(labels.get(domain, domain) + " held-out clips", fontweight="bold")
        ax.set_xlim(0, horizon)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Router probability mass (%)")
        ax.set_xticks(
            [0, *boundaries, horizon],
            ["Start\n0", *[str(s) for s in boundaries], f"End\n{horizon}"],
            fontsize=9,
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(domains) :]:
        ax.set_visible(False)
    fig.suptitle(f"Expert utilization | {arm} | seed {seed}", fontweight="bold")
    fig.supxlabel(
        "Optimizer update, first stream pass\n"
        "Clean patch routing (CLS excluded); step areas hold the last measurement; "
        "vertical lines mark regime boundaries.\n"
        "Expert IDs retain their birth lineage within this seed; router mass does not measure compute cost.",
        fontsize=9,
    )
    handles, names = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=min(8, len(names)), frameon=False
        )
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"held_out_expert_utilization_{arm}_seed_{seed}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path.resolve())


def plot_performance_panels(
    held_out: pd.DataFrame,
    training: pd.DataFrame,
    phases: pd.DataFrame,
    methods: pd.DataFrame,
    output: Path,
    events: list[dict] | None = None,
    comparison_title: str | None = None,
) -> list[str]:
    """Compare all four performance metrics on held-out and observed training clips at saved checkpoints."""
    horizon = int(phases.end_batch.max())
    figures = []
    for metric, title, scale in PERFORMANCE_METRICS:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True, sharey=True, layout="constrained")
        for ax, panel, label in zip(
            axes, [held_out, training], ["Held-out clips", "Observed training clips"], strict=True
        ):
            if panel.empty or metric not in panel:
                ax.text(0.5, 0.5, "No saved evaluation for this panel", ha="center", transform=ax.transAxes)
            else:
                data = panel.loc[panel.global_step.between(0, horizon) & panel.regime.eq("all")]
                for method in methods.to_dict("records"):
                    part = data.loc[data.arm.eq(method["name"])]
                    stats = part.groupby("global_step")[metric].agg(["mean", "std"])
                    style = method_style(method["name"])
                    ax.plot(stats.index, stats["mean"] * scale, label=method["label"], **style)
                    spread = stats["std"].fillna(0)
                    ax.fill_between(
                        stats.index,
                        (stats["mean"] - spread) * scale,
                        (stats["mean"] + spread) * scale,
                        color=style["color"],
                        alpha=0.13 if method["name"] == "gmm_dynamic" else 0.035,
                    )
                    if method["name"] == "gmm_dynamic" and not stats.empty:
                        x, y = stats.index[-1], stats["mean"].iloc[-1] * scale
                        ax.scatter([x], [y], color=style["color"], s=35, zorder=7, clip_on=False)
                        ax.annotate(
                            f"{y:.4f}" if metric == "masked_rgb_mse" else f"{y:.2f}",
                            (x, y),
                            xytext=(-7, 9),
                            textcoords="offset points",
                            ha="right",
                            fontsize=8,
                            fontweight="bold",
                            color="#b84b10",
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
                        )
                highlight_legend(ax, methods)
            highlight_stream(ax, phases, horizon, events or [])
            ax.set_title(label, pad=26, fontweight="bold")
            ax.set_xlabel("Optimizer update, first stream pass")
        axes[0].set_ylabel(title)
        fig.suptitle(title + " · " + (comparison_title or "online creation highlighted"), fontweight="bold")
        fig.supxlabel(
            "Bold orange = online creation · dashed = fixed capacity · bands = seed SD · triangles = creation"
            if "gmm_dynamic" in set(methods.name)
            else "Separate reference only · excluded from primary baselines · bands = seed SD",
            fontsize=9,
        )
        path = output / f"training_vs_held_out_{metric}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        figures.append(str(path.resolve()))
    return figures
