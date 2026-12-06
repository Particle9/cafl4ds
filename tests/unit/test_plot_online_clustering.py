"""Check phase-aware display transformations and safe selection of saved visualization runs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from pytest import MonkeyPatch, raises

from scripts.plot_online_clustering import (
    capacity_baseline_roles,
    first_epoch_domains,
    intuitive_groups,
    knowledge_role,
    method_role,
    regime_spans,
    render_capacity_baseline_report,
    render_compact_report,
    render_first_epoch_domains,
    resolve_run,
    smooth_within_phases,
)


def test_capacity_references_use_arithmetic_mean_without_metric_selection() -> None:
    """An asymmetric trajectory distinguishes the rounded arithmetic mean from the legacy median."""
    capacity = pd.DataFrame({"arm": ["gmm_dynamic"] * 4 + ["frozen_gmm"], "active_experts": [2, 2, 2, 10, 99]})
    roles = capacity_baseline_roles(capacity)
    assert roles.role.tolist() == ["minimum", "average", "maximum"]
    assert roles.num_experts.tolist() == [2, 4, 10]
    assert roles.source_methods.tolist() == ["gmm_dynamic"] * 3
    half = capacity_baseline_roles(pd.DataFrame({"arm": ["ema_kmeans"] * 2, "active_experts": [4, 5]}))
    assert half.num_experts.tolist() == [4, 5, 5]
    with raises(ValueError, match="positive integer"):
        capacity_baseline_roles(pd.DataFrame({"arm": ["dpmeans"], "active_experts": [float("nan")]}))


def test_capacity_report_keeps_cohorts_separate_and_missing_baselines_unmeasured(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Draw measured checkpoints only, retain all epochs and tints, and audit absent minimum-K measurements."""
    pd.DataFrame(
        {
            "name": ["gmm_dynamic", "dense", "self_k8", "self_k12", "self_k9"],
            "label": ["Growing", "Dense", "Average", "Maximum", "Legacy median"],
        }
    ).to_csv(tmp_path / "methods_and_baselines.csv", index=False)
    pd.DataFrame(
        {
            "arm": ["gmm_dynamic"] * 3,
            "active_experts": [4, 8, 12],
        }
    ).to_csv(tmp_path / "online_capacity_history.csv", index=False)
    pd.DataFrame(
        {
            "phase_id": [0, 1, 2, 3],
            "regime": ["daytime", "daytime", "dawn/dusk", "night"],
            "location": ["highway", "tunnel", "highway", "tunnel"],
            "start_batch": [0, 3, 4, 6],
            "end_batch": [3, 4, 6, 10],
        }
    ).to_csv(tmp_path / "stream_phases.csv", index=False)
    rows = [
        {
            "arm": arm,
            "regime": cohort,
            "seed": seed,
            "global_step": step,
            "linear_accuracy": value,
            "knn_accuracy": value + 0.01,
            "masked_rgb_mse": value / 10,
            "rankme": value * 10,
        }
        for arm in ["gmm_dynamic", "dense", "self_k8", "self_k12", "self_k9"]
        for cohort, value in [
            ("all", 0.6),
            ("daytime", 0.8),
            ("dawn/dusk", 0.5),
            ("night", 0.4),
            ("phase:night | tunnel", 0.01),
        ]
        for seed in [13, 42]
        for step in [0, 4, 10, 14, 20]
        if not (arm == "self_k8" and cohort == "night")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "external_metrics_by_step.csv", index=False)
    figures: list[Figure] = []

    def capture(fig: Figure, output: Path, name: str) -> Path:
        figures.append(fig)
        return output / f"{name}.png"

    monkeypatch.setattr("scripts.plot_online_clustering.save_figure", capture)
    manifest = render_capacity_baseline_report(tmp_path)
    assert manifest["training_rerun"] is False
    assert len(figures) == len(manifest["figures"]) == 4
    assert manifest["methods"] == ["gmm_dynamic", "dense", "self_k4", "self_k8", "self_k12"]
    for figure in figures:
        assert len(figure.axes) == 4
        for ax in figure.axes:
            assert ax.get_xlim() == (0, 20)
            assert len(ax.patches) == 8  # Four situation tints repeated for two epochs.
            assert any("Self-routing minimum K=4" in text.get_text() for text in ax.texts)
            assert not any("Legacy median" in line.get_label() for line in ax.lines)
    first = figures[0]
    for ax, expected in zip(first.axes, [60, 80, 50, 40], strict=True):
        line = next(line for line in ax.lines if line.get_label() == "Online GMM · grow/prune")
        assert list(line.get_ydata()) == [expected] * 5
        assert list(line.get_xdata()) == [0, 4, 10, 14, 20]
    exported = pd.read_csv(Path(manifest["output_dir"]) / "evaluation_metrics_plotted.csv")
    assert set(exported.regime) == {"all", "daytime", "dawn/dusk", "night"}
    assert not exported.arm.isin(["self_k4", "self_k9"]).any()
    coverage = pd.read_csv(Path(manifest["output_dir"]) / "evaluation_coverage.csv")
    assert not coverage.loc[coverage.arm.eq("self_k4"), "available"].any()
    assert not coverage.loc[coverage.arm.eq("self_k8") & coverage.regime.eq("night"), "available"].any()
    render_capacity_baseline_report(tmp_path, window="first_epoch")
    assert all(ax.get_xlim() == (0, 10) for fig in figures[4:] for ax in fig.axes)
    for fig in figures:
        plt.close(fig)


def test_smoothing_does_not_blend_unseen_situation_with_previous_phase() -> None:
    """A sharp first-exposure response must remain visible rather than inherit the preceding domain average."""
    rows = pd.DataFrame(
        {
            "epoch": [0, 0, 0, 0, 0, 0, 1, 1],
            "phase_id": [0, 0, 0, 0, 1, 1, 0, 0],
            "global_step": [1, 1, 2, 2, 3, 3, 4, 4],
            "error": [100, 80, 40, 60, 8, 12, 2, 4],
        }
    )
    result = smooth_within_phases(rows, "error", 15).set_index("global_step")
    assert result.loc[2, "smoothed"] == 70
    assert result.loc[3, "smoothed"] == 10
    assert result.loc[4, "smoothed"] == 3
    assert result.loc[3, "error"] == 10


def test_regime_bands_preserve_short_scene_timings_and_epoch_offsets() -> None:
    """Collapsing labels must preserve actual unequal phase widths rather than imply equal-sized situations."""
    phases = pd.DataFrame(
        {
            "regime": ["daytime", "daytime", "dawn/dusk", "night"],
            "start_batch": [0, 100, 101, 103],
            "end_batch": [100, 101, 103, 200],
        }
    )
    assert regime_spans(phases, 200, 2) == [
        (0, 101, "daytime"),
        (101, 103, "dawn/dusk"),
        (103, 200, "night"),
        (200, 301, "daytime"),
        (301, 303, "dawn/dusk"),
        (303, 400, "night"),
    ]


def test_discovery_ignores_new_empty_run_created_by_settings_cell(tmp_path: Path) -> None:
    """Plotting after a restart selects saved completed results, rather than requiring a new training run."""
    base = tmp_path / "outputs/moe-router-online-clustering"
    completed, empty = base / "20260101", base / "20260102"
    completed.mkdir(parents=True)
    empty.mkdir()
    (completed / "status.json").write_text(json.dumps({"state": "complete"}), encoding="utf-8")
    (completed / "methods_and_baselines.csv").write_text("name\ndense\n", encoding="utf-8")
    (completed / "external_metrics_by_step.csv").write_text("arm\ndense\n", encoding="utf-8")
    assert resolve_run(None, tmp_path) == completed


def test_domain_cohorts_preserve_training_order_and_distinct_scene_identity() -> None:
    """The same scene at night is a different held-out cohort from that scene in daytime."""
    phases = pd.DataFrame(
        {
            "regime": ["daytime", "daytime", "night"],
            "location": ["highway", "city street", "highway"],
            "phase_key": ["daytime | highway", "daytime | city street", "night | highway"],
            "start_batch": [0, 100, 101],
            "end_batch": [100, 101, 200],
        }
    )
    regimes = first_epoch_domains(phases, by_scene=False)
    assert regimes.evaluation_domain.tolist() == ["daytime", "night"]
    assert regimes[["start_batch", "end_batch"]].values.tolist() == [[0, 101], [101, 200]]
    scenes = first_epoch_domains(phases, by_scene=True)
    assert scenes.evaluation_domain.tolist() == [
        "phase:daytime | highway",
        "phase:daytime | city street",
        "phase:night | highway",
    ]


def test_visual_panels_separate_baselines_and_alternatives_but_repeat_the_same_test() -> None:
    """Baseline/alternative comparisons must have distinct panels and a common tested-model reference."""
    names = [
        "gmm_dynamic",
        "gmm_fixed",
        "frozen_gmm",
        "periodic_offline_gmm",
        "ema_kmeans",
        "dense",
        "self_k9",
        "self_k12",
    ]
    methods = pd.DataFrame({"name": names, "label": names})
    groups = intuitive_groups(methods, "gmm_dynamic")
    actual = {key: set(frame.name) - {"gmm_dynamic"} for key, _, _, frame in groups}
    assert actual == {
        "gmm": {"gmm_fixed", "frozen_gmm", "periodic_offline_gmm"},
        "online": {"ema_kmeans"},
        "dense": {"dense"},
        "self": {"self_k9", "self_k12"},
    }
    assert all(frame.name.eq("gmm_dynamic").sum() == 1 for _, _, _, frame in groups)


def test_first_epoch_exports_use_held_out_domains_and_do_not_invent_missing_scores(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Future epochs and aggregate scores must not fill gaps in a missing situation evaluation."""
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame(
        {"name": ["gmm_dynamic", "dense", "self_k9"], "label": ["Online GMM", "Dense", "Self-routing (median K=9)"]}
    ).to_csv(run / "methods_and_baselines.csv", index=False)
    pd.DataFrame(
        {
            "phase_id": [0, 1, 2],
            "regime": ["daytime", "night", "night"],
            "location": ["highway", "highway", "tunnel"],
            "phase_key": ["daytime | highway", "night | highway", "night | tunnel"],
            "start_batch": [0, 5, 9],
            "end_batch": [5, 9, 10],
        }
    ).to_csv(run / "stream_phases.csv", index=False)
    pd.DataFrame(
        [
            {"arm": arm, "seed": 13, "regime": cohort, "global_step": step, "linear_accuracy": 0.7}
            for arm in ["gmm_dynamic", "dense", "self_k9"]
            for cohort in ["all", "daytime", "night", "phase:daytime | highway", "phase:night | highway"]
            for step in [0, 5, 9, 10, 11]
        ]
    ).to_csv(run / "external_metrics_by_step.csv", index=False)
    calls = []

    def capture(
        metrics: pd.DataFrame,
        methods: pd.DataFrame,
        phases: pd.DataFrame,
        domains: pd.DataFrame,
        output: Path,
        test_method: str,
        metric_spec: tuple[str, str, int, bool],
        group: str,
    ) -> Path:
        calls.append((metrics, domains, metric_spec, group))
        return output / f"{group}_{metric_spec[0]}.png"

    monkeypatch.setattr("scripts.plot_online_clustering.plot_first_epoch_domains", capture)
    manifest = render_first_epoch_domains(run, include_scenes=True)
    assert manifest["training_rerun"] is False
    assert len(calls) == 12  # Four metrics for regimes, Day scenes, and Night scenes.
    assert all(data.global_step.max() == 10 for data, *_ in calls)
    assert not any(domains.evaluation_domain.eq("phase:night | tunnel").any() for _, domains, *_ in calls)
    output = Path(manifest["output_dir"])
    coverage = pd.read_csv(output / "evaluation_coverage.csv")
    assert coverage.has_saved_evaluation.tolist() == [True, True, False]
    roles = pd.read_csv(output / "method_roles.csv")
    assert roles.set_index("name").uses_future_knowledge.to_dict() == {
        "gmm_dynamic": False,
        "dense": False,
        "self_k9": True,
    }
    assert not roles.future_anchors.any()
    assert not roles.full_data_oracle_clustering.any()
    assert method_role("frozen_gmm") == "Clustering alternative"
    assert method_role("periodic_offline_gmm") == "Clustering alternative"
    assert method_role("dense") == "Architectural baseline"
    assert method_role("self_k9") == "Architectural baseline"
    assert method_role("gmm_dynamic") == "Clustering alternative"
    assert knowledge_role("self_k9") == "Capacity-matched (retrospective K)"
    assert knowledge_role("frozen_gmm") == "Minimum (same knowledge)"
    assert knowledge_role("periodic_offline_gmm") == "Minimum (same knowledge)"
    exported = pd.read_csv(output / "first_epoch_domain_metrics.csv")
    night = exported.loc[exported.regime.eq("phase:night | highway") & exported.arm.eq("gmm_dynamic")]
    assert night.training_exposure.tolist() == [
        "before exposure",
        "before exposure",
        "learning this group",
        "after exposure",
    ]
    assert not exported.regime.eq("all").any()
    calls.clear()
    render_first_epoch_domains(run)
    assert len(calls) == 4
    assert all(group == "by_regime" for _, _, _, group in calls)


def test_overall_report_never_substitutes_situation_scores_or_plots_later_epochs(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Training-domain annotations must never change which held-out population supplies the metric curve."""
    methods = pd.DataFrame({"name": ["gmm_dynamic", "dense"], "label": ["Online GMM", "Dense"]})
    methods.to_csv(tmp_path / "methods_and_baselines.csv", index=False)
    pd.DataFrame(
        {
            "phase_id": [0, 1],
            "regime": ["daytime", "night"],
            "location": ["highway", "city street"],
            "start_batch": [0, 5],
            "end_batch": [5, 10],
        }
    ).to_csv(tmp_path / "stream_phases.csv", index=False)
    scores = pd.DataFrame(
        [
            {
                "arm": arm,
                "seed": 13,
                "regime": cohort,
                "global_step": step,
                "linear_accuracy": value,
                "knn_accuracy": value,
                "masked_rgb_mse": value,
                "rankme": value,
            }
            for arm in methods.name
            for step in [0, 5, 10, 11]
            for cohort, value in [("all", 0.6), ("daytime", 0.99), ("phase:night | city street", 0.01)]
        ]
    )
    scores.to_csv(tmp_path / "external_metrics_by_step.csv", index=False)
    pd.DataFrame({"global_step": [1, 5, 10, 11]}).to_csv(tmp_path / "stream_diagnostics.csv", index=False)
    observed = []

    def capture_panel(
        ax: object,
        source: pd.DataFrame,
        methods: pd.DataFrame,
        test_method: str,
        metric_spec: tuple[str, str, int, bool],
        phases: pd.DataFrame,
        heading: str,
        shade: str,
        epochs: int = 1,
    ) -> None:
        observed.append(source.copy())

    def capture_capacity(
        diagnostics: pd.DataFrame,
        methods: pd.DataFrame,
        phases: pd.DataFrame,
        steps: int,
        epochs: int,
        output: Path,
        test_method: str,
    ) -> Path:
        assert diagnostics.global_step.max() == 10
        return output / "experts.png"

    monkeypatch.setattr("scripts.plot_online_clustering.intuitive_panel", capture_panel)
    monkeypatch.setattr("scripts.plot_online_clustering.plot_test_capacity", capture_capacity)
    manifest = render_compact_report(tmp_path)
    assert len(manifest["figures"]) == 5
    assert len(observed) == 16  # Four metrics, each split into four method-family panels.
    assert all(set(data.regime) == {"all"} for data in observed)
    assert all(data.global_step.max() == 10 and data.linear_accuracy.eq(0.6).all() for data in observed)
    exported = pd.read_csv(Path(manifest["output_dir"]) / "evaluation_metrics_plotted.csv")
    assert set(exported.regime) == {"all"}
    observed.clear()
    render_compact_report(tmp_path, evaluation="daytime")
    assert all(set(data.regime) == {"daytime"} and data.linear_accuracy.eq(0.99).all() for data in observed)
    with raises(ValueError, match="regime"):
        render_compact_report(tmp_path, evaluation="phase:night | city street")
    # Fresh training runs may only have per-model diagnostic files, without the old aggregate report.
    diagnostic_dir = tmp_path / "seed_13/gmm_dynamic"
    diagnostic_dir.mkdir(parents=True)
    (tmp_path / "stream_diagnostics.csv").rename(diagnostic_dir / "stream_diagnostics.csv")
    assert len(render_compact_report(tmp_path)["figures"]) == 5
    scores.loc[~scores.regime.eq("all")].to_csv(tmp_path / "external_metrics_by_step.csv", index=False)
    with raises(ValueError, match="No saved evaluation rows for 'all'"):
        render_compact_report(tmp_path)
