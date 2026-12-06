"""Verify isolated expert creation, capacity controls, saved-result scoring and checkpoint replay."""

import copy
import json
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cafl4ds.measurements import rankme
from scripts.report_expert_creation import (
    first_exposure_scores,
    first_pass_scores,
    initialization_audit,
    paired_creation_effects,
    plot_expert_utilization,
    plot_held_out_trajectories,
    plot_performance_panels,
    report_creation_run,
)

from . import test_moe_router_dino_notebook as base_tests
from . import test_moe_router_online_clustering_notebook as online_tests

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_online_expert_creation_comparison.ipynb"


@pytest.fixture
def creation_namespace(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Load the new notebook's actual definitions without datasets, weights or experiment side effects."""
    monkeypatch.setattr(base_tests, "NOTEBOOK", NOTEBOOK)
    ns: dict[str, Any] = base_tests.dino_notebook.__wrapped__()
    ns.update(
        groupby=groupby,
        linear_sum_assignment=linear_sum_assignment,
        novelty_quantile=0.95,
        cluster_seed=13,
        cluster_n_init=1,
        enabled_methods=["gmm_dynamic", "gmm_fixed", "gmm_preallocated", "frozen_gmm"],
    )
    return ns


def test_preallocated_control_uses_same_warmup_and_keeps_declared_count(creation_namespace: dict[str, Any]) -> None:
    """Fit the large bank from warm-up features and exercise its real online update without structural growth."""
    ns = creation_namespace
    model = online_tests.method_model(ns, "gmm_fixed")
    shared = copy.deepcopy(model.adaptive_state)
    before = copy.deepcopy(shared)
    warm = np.random.default_rng(9).normal(size=(16, 8, 27))
    states = ns["initialize_creation_states"](shared, warm)
    assert shared == before
    for name in states:
        assert states[name]["projection"] == shared["projection"]
        assert states[name]["recipe"]["mean"] == shared["recipe"]["mean"]
        assert states[name]["recipe"]["scale"] == shared["recipe"]["scale"]
    assert states["gmm_dynamic"]["recipe"]["centers"] == states["gmm_fixed"]["recipe"]["centers"]
    large = states["gmm_preallocated"]
    assert large["algorithm"] == "gmm_fixed"
    assert large["recipe"]["num_experts"] == 3
    assert large["settings"]["min_experts"] == large["settings"]["max_experts"] == 3
    for key in ["mass", "first", "second", "router_mass", "stable_ids"]:
        assert len(large[key]) == 3
    ns["restore_adaptive_state"](model, large)
    optimizer = torch.optim.AdamW(model.parameters())
    _, event = ns["update_online_method"](model, optimizer, torch.tensor(warm + 4), 1, torch.ones(3) / 3)
    assert event is None
    assert len(model.encoder.blocks[0].mlp.experts) == 3


def test_creation_only_splits_without_pruning(creation_namespace: dict[str, Any]) -> None:
    """Even sustained low usage cannot remove an expert from the creation-only intervention."""
    ns = creation_namespace
    model = online_tests.method_model(ns, "gmm_dynamic")
    model.adaptive_state["settings"].update(
        allow_pruning=False,
        structure_start=1,
        structure_interval=1,
        cooldown_steps=1,
        patience=1,
        prune_mass=1.0,
        split_mass=0.0,
        split_trace=0.0,
    )
    optimizer = torch.optim.AdamW(model.parameters())
    raw = torch.randn(2, 8, 27)
    stats, event = ns["update_online_method"](model, optimizer, raw, 1, torch.ones(2) / 2)
    assert event["action"] == "split" and stats["active_experts"] == 3
    stats, event = ns["update_online_method"](model, optimizer, raw, 2, torch.ones(3) / 3)
    assert event is None and stats["active_experts"] == 3


def test_preallocated_training_and_exact_resume(
    creation_namespace: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise actual gradients, ordered shifts and exact midstream replay for the new large-bank arm."""
    original = online_tests.method_model

    def preallocated_model(ns: dict[str, Any], _algorithm: str) -> torch.nn.Module:
        model = original(ns, "gmm_fixed")
        warm = np.random.default_rng(9).normal(size=(16, 8, 27))
        state = ns["initialize_creation_states"](model.adaptive_state, warm)["gmm_preallocated"]
        model.online_spec.update(name="gmm_preallocated", num_experts=3)
        ns["restore_adaptive_state"](model, state)
        return model

    monkeypatch.setattr(online_tests, "method_model", preallocated_model)
    online_tests.test_actual_training_loop_with_phase_shifts_and_resume(
        creation_namespace, tmp_path, "gmm_preallocated"
    )


def scoring_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Provide known regime exits, a post-exposure peak, and a misleading later replay score."""
    phases = pd.DataFrame(
        {"regime": ["daytime", "dawn/dusk", "night"], "end_batch": [2, 4, 6], "start_batch": [0, 2, 4]}
    )
    rows = []
    for arm, overall in [("gmm_dynamic", 0.5), ("gmm_fixed", 0.4), ("gmm_preallocated", 0.55)]:
        for seed in [13, 42]:
            for domain, values in [
                ("all", [0.2, 0.3, 0.4, overall, 0.99]),
                ("daytime", [0.95, 0.6, 0.8, 0.5, 0.99]),
                ("dawn/dusk", [0.95, 0.95, 0.7, 0.6, 0.99]),
                ("night", [0.95, 0.95, 0.95, 0.9, 0.99]),
            ]:
                for step, accuracy in zip([0, 2, 4, 6, 12], values, strict=True):
                    rows.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "regime": domain,
                            "global_step": step,
                            "linear_accuracy": accuracy,
                            "knn_accuracy": accuracy,
                            "masked_rgb_mse": 0.1,
                            "rankme": 15.0,
                            "active_experts": 4 if arm == "gmm_fixed" else 12,
                        }
                    )
    return pd.DataFrame(rows), phases


def test_first_pass_scoring_excludes_replay_and_pre_exposure_peaks() -> None:
    """Check retention and exit metrics against hand-computed values, without inventing endpoint scores."""
    metrics, phases = scoring_fixture()
    scores = first_pass_scores(metrics, phases)
    growth = scores.loc[scores.arm.eq("gmm_dynamic")]
    assert growth.linear_accuracy_pct.tolist() == [50, 50]
    np.testing.assert_allclose(growth.regime_exit_accuracy_pct, (60 + 70 + 90) / 3)
    np.testing.assert_allclose(growth.forgetting_pp, (30 + 10 + 0) / 3)
    effects = paired_creation_effects(scores, ("gmm_fixed", "gmm_preallocated")).set_index(["reference", "metric"])
    assert effects.loc[("gmm_fixed", "linear_accuracy_pct"), "creation_improvement"] == pytest.approx(10)
    assert effects.loc[("gmm_preallocated", "linear_accuracy_pct"), "creation_improvement"] == pytest.approx(-5)
    incomplete = metrics.loc[~(metrics.arm.eq("gmm_fixed") & metrics.global_step.eq(6))]
    with pytest.raises(ValueError, match="Missing exact first-pass endpoint"):
        first_pass_scores(incomplete, phases)


@pytest.mark.parametrize("training_present", [False, True])
def test_legacy_review_flags_missing_control_and_writes_separate_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training_present: bool
) -> None:
    """Existing training can be reviewed without modifying its source files or claiming a new control was run."""
    metrics, phases = scoring_fixture()
    metrics = metrics.loc[~metrics.arm.eq("gmm_preallocated")]
    run, output = tmp_path / "legacy", tmp_path / "review"
    run.mkdir()
    phases.assign(phase_id=[0, 1, 2]).to_csv(run / "stream_phases.csv", index=False)
    metrics.to_csv(run / "external_metrics_by_step.csv", index=False)
    if training_present:
        metrics.assign(panel="training_seen").to_csv(run / "training_metrics_by_step.csv", index=False)
    pd.DataFrame({"name": ["gmm_dynamic", "gmm_fixed"], "label": ["Growth", "Small"]}).to_csv(
        run / "methods_and_baselines.csv", index=False
    )
    (run / "protocol.json").write_text(json.dumps({"protocol": {"epochs": 2}}), encoding="utf-8")
    originals = {p: p.read_bytes() for p in run.iterdir()}
    monkeypatch.setattr("scripts.report_expert_creation.plot_creation_comparison", lambda *_args: [])
    monkeypatch.setattr("scripts.report_expert_creation.plot_performance_panels", lambda *_args: [])
    manifest = report_creation_run(run, output)
    assert manifest["missing_primary_controls"] == ["dense", "gmm_dynamic", "self_fixed_budget", "self_fixed_small"]
    assert not manifest["training_rerun"]
    assert manifest["has_training_metrics"] == training_present
    assert not (output / "training_first_pass_summary.csv").exists()
    assert any("Pruning" in note for note in manifest["notes"])
    assert any("later replay" in note for note in manifest["notes"])
    assert {p: p.read_bytes() for p in run.iterdir()} == originals


def test_training_panel_never_scores_future_clips(creation_namespace: dict[str, Any]) -> None:
    """Use batch membership as the observation oracle and keep the evaluation sample paired across arms."""
    ns = creation_namespace
    rows = [
        {"clip_id": str(i), "regime": regime, "scene": "road"}
        for i, regime in enumerate(["daytime", "daytime", "dawn/dusk", "night"])
    ]
    rows.append({"clip_id": "unlabeled", "regime": "daytime", "scene": "undefined"})
    batches = [[0, 1], [2], [3, 4]]
    panel = ns["build_training_evaluation_panel"](rows, batches, {"road"}, 1, 13)
    assert len(panel) == 3
    assert panel == ns["build_training_evaluation_panel"](rows, batches, {"road"}, 1, 13)
    ns.update(training_evaluation_panel=panel, steps_per_epoch=3)
    assert ns["seen_training_evaluation_rows"](0) == []
    assert [row["regime"] for row in ns["seen_training_evaluation_rows"](1)] == ["daytime"]
    assert [row["regime"] for row in ns["seen_training_evaluation_rows"](2)] == ["daytime", "dawn/dusk"]
    assert ns["seen_training_evaluation_rows"](8) == panel
    assert len(ns["build_training_evaluation_panel"](rows, batches, {"road"}, None, 13)) == 4


def test_training_and_held_out_use_shared_readouts_and_four_metrics(
    creation_namespace: dict[str, Any], tmp_path: Path
) -> None:
    """Training targets cannot refit readouts; checkpoint CSVs retain actual panel sizes without duplicate rows."""
    ns = creation_namespace
    support = [{"clip_id": f"support{i}"} for i in range(4)]
    query = [
        {"clip_id": "query0", "regime": "daytime", "scene": "road"},
        {"clip_id": "query1", "regime": "daytime", "scene": "city"},
    ]
    training = [
        {"clip_id": "train0", "regime": "daytime", "scene": "road", "first_seen_step": 1},
        {"clip_id": "train1", "regime": "daytime", "scene": "city", "first_seen_step": 2},
    ]
    calls = []

    def embedding_reference(_model: torch.nn.Module, rows: list[dict], _seed: int) -> tuple:
        calls.append([row["clip_id"] for row in rows])
        if rows is support:
            return np.array([[-2.0, 0.0], [-1.0, 1.0], [1.0, -1.0], [2.0, 0.0]]), np.array([0, 0, 1, 1]), np.zeros(4)
        if rows is query:
            return np.array([[-1.5, 0.5], [1.5, -0.5]]), np.array([0, 1]), np.array([0.1, 0.3])
        # Deliberately reverse training features relative to labels. Refitting here would conceal the errors.
        count = len(rows)
        return np.array([[1.5, -0.5], [-1.5, 0.5]])[:count], np.array([0, 1])[:count], np.array([0.4, 0.6])[:count]

    ns.update(
        records={"support": support, "query": query},
        embeddings=embedding_reference,
        training_evaluation_panel=training,
        steps_per_epoch=2,
        total_updates=2,
        run_dir=tmp_path,
        regime_names=["daytime", "dawn/dusk", "night"],
        stream_phases=[],
        knn_k=1,
        make_pipeline=make_pipeline,
        StandardScaler=StandardScaler,
        LogisticRegression=LogisticRegression,
        KNeighborsClassifier=KNeighborsClassifier,
        accuracy_score=accuracy_score,
        f1_score=f1_score,
        rankme=rankme,
    )
    model = torch.nn.Linear(2, 2)
    before = copy.deepcopy(model.state_dict())
    spec = {"name": "dense", "guidance_weight": 0.0}
    ns["evaluate_checkpoint"](model, spec, 13, 0)
    assert not (tmp_path / "training_metrics_by_step.csv").exists()
    for update in [1, 2, 2]:
        ns["evaluate_checkpoint"](model, spec, 13, update)
    assert sum(ids[0].startswith("support") for ids in calls) == 4
    observed = pd.read_csv(tmp_path / "training_metrics_by_step.csv")
    observed = observed.loc[observed.regime.eq("all")].set_index("global_step")
    assert observed.index.tolist() == [1, 2]
    assert observed.images.tolist() == [1, 2]
    assert observed.panel.eq("training_seen").all()
    assert observed.loc[2, "linear_accuracy"] == observed.loc[2, "knn_accuracy"] == 0
    assert observed.loc[2, "masked_rgb_mse"] == pytest.approx(0.5)
    assert observed.loc[2, "rankme"] == pytest.approx(rankme(torch.tensor([[1.5, -0.5], [-1.5, 0.5]])))
    held_out = pd.read_csv(tmp_path / "external_metrics_by_step.csv")
    assert held_out.linear_accuracy.eq(1).all() and held_out.knn_accuracy.eq(1).all()
    assert not any("query" in clip for ids in calls if ids[0].startswith("train") for clip in ids)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_four_metric_figures_include_training_and_held_out(tmp_path: Path) -> None:
    """Render every original performance metric using distinct training scores and saved checkpoint positions."""
    metrics, phases = scoring_fixture()
    training = metrics.copy()
    training["linear_accuracy"] *= 0.8
    methods = pd.DataFrame({"name": metrics.arm.unique(), "label": metrics.arm.unique()})
    figures = plot_performance_panels(metrics, training, phases, methods, tmp_path)
    assert {Path(p).stem for p in figures} == {
        "training_vs_held_out_linear_accuracy",
        "training_vs_held_out_knn_accuracy",
        "training_vs_held_out_masked_rgb_mse",
        "training_vs_held_out_rankme",
    }
    assert all(Path(p).stat().st_size > 1000 for p in figures)


def test_held_out_trajectory_figures_use_pooled_scores_and_distinct_regimes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check plotted values, duplicate-seed weighting and exclusion of training panels and replay."""
    metrics, phases = scoring_fixture()
    metrics = metrics.assign(panel="held_out")
    revised = metrics.loc[
        metrics.arm.eq("gmm_dynamic") & metrics.seed.eq(13) & metrics.regime.eq("all") & metrics.global_step.eq(6)
    ].assign(linear_accuracy=0.6, knn_accuracy=0.7, masked_rgb_mse=0.12, rankme=21.0)
    training = revised.assign(panel="training_seen", seed=99, linear_accuracy=0.99)
    metrics = pd.concat([metrics, revised, training], ignore_index=True)
    original = metrics.copy(deep=True)
    methods = pd.DataFrame({"name": ["gmm_dynamic"], "label": ["Creation"]})
    captured = []
    save = Figure.savefig

    def capture(figure: Figure, filename: Path, **kwargs: object) -> None:
        if filename.suffix == ".png":
            captured.append(
                [
                    next((line.get_xdata(), line.get_ydata()) for line in ax.lines if line.get_label() == "Creation")
                    for ax in figure.axes
                ]
            )
        save(figure, filename, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    figures = plot_held_out_trajectories(metrics, phases, methods, tmp_path)
    assert [Path(p).stem for p in figures] == ["held_out_metrics_overall", "held_out_metrics_by_regime"]
    assert [len(axes) for axes in captured] == [4, 12]
    for (_steps, values), expected in zip(captured[0], [55, 60, 0.11, 18], strict=True):
        assert values[-1] == pytest.approx(expected)
    for row, expected in enumerate([50, 60, 90]):
        assert captured[1][row * 4][1][-1] == pytest.approx(expected)
    for axes in captured:
        for steps, _values in axes:
            np.testing.assert_array_equal(steps, [0, 2, 4, 6])
    for filename in figures:
        assert Path(filename).stat().st_size > 1000
        assert Path(filename).with_suffix(".svg").stat().st_size > 1000
    pd.testing.assert_frame_equal(metrics, original)


def test_held_out_expert_utilization_excludes_cls_and_weights_patch_tokens(
    creation_namespace: dict[str, Any], tmp_path: Path
) -> None:
    """Use unequal batches and deliberately different CLS routing to check exact pooled expert shares."""
    ns = creation_namespace
    patch_mass = torch.tensor([[0.2, 0.8], [0.4, 0.6], [0.9, 0.1]])

    class RoutingEncoder(torch.nn.Module):
        """Expose deterministic probabilities and a realistic analysis-block expert count."""

        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.blocks[0].mlp = torch.nn.Module()
            self.blocks[0].mlp.num_experts = 2

        def routing(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
            assert not self.training and not torch.is_grad_enabled()
            patches = patch_mass[images.long()].unsqueeze(1).expand(-1, 2, -1)
            cls = torch.tensor([1.0, 0.0]).expand(len(images), 1, -1)
            return {0: torch.cat([cls, patches], dim=1)}

    model = torch.nn.Module()
    model.encoder = RoutingEncoder()
    model.adaptive_state = {"stable_ids": [0, 7]}
    rows = [{"regime": domain} for domain in ["daytime", "daytime", "night"]]
    ns.update(
        records={"query": rows},
        analysis_block=0,
        device=torch.device("cpu"),
        loader=lambda *_args: [(torch.tensor([0, 1]), None, None), (torch.tensor([2]), None, None)],
    )
    rng_before = torch.random.get_rng_state().clone()
    measured = ns["held_out_expert_utilization"](model, {"kind": "moe", "name": "gmm_dynamic"}, 13, 0)
    frame = pd.DataFrame(measured).set_index(["regime", "expert_id"])
    assert set(frame.index.get_level_values("expert_id")) == {0, 7}
    for regime, mass in [("all", 0.5), ("daytime", 0.3), ("night", 0.9)]:
        assert frame.loc[(regime, 0), "router_mass"] == pytest.approx(mass)
        assert frame.loc[(regime, 7), "router_mass"] == pytest.approx(1 - mass)
    assert frame.loc[("all", 0), "patch_tokens"] == 6
    assert frame.loc[("night", 0), "images"] == 1
    assert model.training
    torch.testing.assert_close(torch.random.get_rng_state(), rng_before)
    path = tmp_path / "utilization.csv"
    ns["save_expert_utilization"](measured, path)
    replacement = [{**row, "expert_id": 3} if row["expert_id"] == 7 else row for row in measured]
    ns["save_expert_utilization"](replacement, path)
    saved = pd.read_csv(path)
    assert len(saved) == len(measured) and set(saved.expert_id) == {0, 3}
    assert ns["held_out_expert_utilization"](model, {"kind": "dense"}, 13, 0) == []


def test_expert_utilization_area_charts_preserve_births_and_regime_shares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the four stacks against known probabilities and keep unborn experts at zero."""
    _metrics, phases = scoring_fixture()
    rows = []
    for regime, final in [("all", 0.2), ("daytime", 0.3), ("dawn/dusk", 0.4), ("night", 0.5)]:
        for step in [0, 2, 4, 6]:
            for expert in [0] if step == 0 else [0, 7]:
                mass = 1.0 if step == 0 else final if expert == 0 else 1 - final
                rows.append(
                    {
                        "arm": "gmm_dynamic",
                        "seed": 13,
                        "global_step": step,
                        "regime": regime,
                        "panel": "held_out",
                        "expert_id": expert,
                        "active_experts": 1 if step == 0 else 2,
                        "router_mass": mass,
                    }
                )
    usage = pd.DataFrame(rows)
    plotted = []
    stackplot = Axes.stackplot

    def capture(ax: Axes, steps: np.ndarray[Any, Any], values: np.ndarray[Any, Any], **kwargs: object) -> object:
        plotted.append(values.copy())
        assert kwargs["step"] == "post"
        np.testing.assert_array_equal(steps, [0, 2, 4, 6])
        return stackplot(ax, steps, values, **kwargs)

    monkeypatch.setattr(Axes, "stackplot", capture)
    filename = Path(plot_expert_utilization(usage, phases, tmp_path))
    assert filename.stat().st_size > 1000 and filename.with_suffix(".svg").is_file()
    assert len(plotted) == 4
    for values, final in zip(plotted, [20, 30, 40, 50], strict=True):
        np.testing.assert_allclose(values.sum(axis=0), 100)
        np.testing.assert_allclose(values[:, 0], [100, 0])
        assert values[0, -1] == pytest.approx(final)
    with pytest.raises(ValueError, match="sum to one"):
        plot_expert_utilization(usage.assign(router_mass=0.1), phases, tmp_path)


def test_reference_and_capacity_controls_stay_in_separate_report_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An excellent frozen score must never enter primary effects, tables or either capacity comparison."""
    metrics, phases = scoring_fixture()
    frozen = metrics.loc[metrics.arm.eq("gmm_fixed")].assign(arm="frozen_gmm", linear_accuracy=0.99)
    dense = metrics.loc[metrics.arm.eq("gmm_fixed")].assign(arm="dense", active_experts=0)
    small = metrics.loc[metrics.arm.eq("gmm_fixed")].assign(arm="self_fixed_small")
    budget = metrics.loc[metrics.arm.eq("gmm_preallocated")].assign(arm="self_fixed_budget")
    metrics = pd.concat([metrics, frozen, dense, small, budget], ignore_index=True)
    run, output = tmp_path / "run", tmp_path / "report"
    run.mkdir()
    phases.assign(phase_id=[0, 1, 2]).to_csv(run / "stream_phases.csv", index=False)
    metrics.to_csv(run / "external_metrics_by_step.csv", index=False)
    metrics.assign(panel="training_seen").to_csv(run / "training_metrics_by_step.csv", index=False)
    methods = pd.DataFrame({"name": metrics.arm.unique(), "label": metrics.arm.unique()})
    baseline_names = {"dense", "self_fixed_small", "self_fixed_budget"}
    methods["initialization_scope"] = [
        "random_no_clusters" if name in baseline_names else "observed_initial_prefix" for name in methods.name
    ]
    methods["uses_future_data"] = False
    methods["mode"] = [
        "dense" if name == "dense" else "self" if name in baseline_names else "adaptive" for name in methods.name
    ]
    methods.to_csv(run / "methods_and_baselines.csv", index=False)
    (run / "protocol.json").write_text(json.dumps({"protocol": {"epochs": 1}}), encoding="utf-8")
    plotted = []

    def capture_capacity(_metrics: pd.DataFrame, _phases: pd.DataFrame, members: pd.DataFrame, *_args: object) -> list:
        plotted.append(set(members.name))
        return []

    def capture_performance(
        _held_out: pd.DataFrame, _training: pd.DataFrame, _phases: pd.DataFrame, members: pd.DataFrame, *_args: object
    ) -> list:
        plotted.append(set(members.name))
        return []

    monkeypatch.setattr("scripts.report_expert_creation.plot_creation_comparison", capture_capacity)
    monkeypatch.setattr("scripts.report_expert_creation.plot_performance_panels", capture_performance)
    manifest = report_creation_run(run, output)
    groups = {group["key"]: group for group in manifest["comparison_groups"]}
    assert set(groups["limited_capacity"]["methods"]) == {"gmm_dynamic", "self_fixed_small", "dense"}
    assert set(groups["preallocated_capacity"]["methods"]) == {"gmm_dynamic", "self_fixed_budget"}
    assert set(groups["cluster_ablation"]["methods"]) == {"gmm_dynamic", "gmm_fixed"}
    assert groups["prefitted_capacity_reference"]["methods"] == ["gmm_preallocated"]
    assert groups["warmup_reference"]["methods"] == ["frozen_gmm"]
    assert all(members == {"frozen_gmm"} or "frozen_gmm" not in members for members in plotted)
    assert all(not {"gmm_fixed", "gmm_preallocated"}.issubset(members) for members in plotted)
    for directory in [output, output / "limited_capacity", output / "preallocated_capacity"]:
        scores = pd.read_csv(directory / "first_pass_per_seed.csv")
        effects = pd.read_csv(directory / "paired_creation_effects.csv")
        training_scores = pd.read_csv(directory / "training_first_pass_per_seed.csv")
        assert not {"frozen_gmm", "gmm_fixed", "gmm_preallocated"} & (
            set(scores.arm) | set(training_scores.arm) | set(effects.reference)
        )
    direct = paired_creation_effects(first_pass_scores(metrics, phases))
    assert set(direct.reference) == baseline_names


def test_later_regime_entry_exit_excludes_warmup_and_never_interpolates() -> None:
    """Require saved boundary scores for genuinely later regimes, without recycling warm-up or future replay."""
    metrics, phases = scoring_fixture()
    exposure = first_exposure_scores(metrics, phases)
    assert set(exposure.regime) == {"dawn/dusk", "night"}
    assert set(exposure.metric) == {"linear_accuracy", "knn_accuracy", "masked_rgb_mse", "rankme"}
    dusk = exposure.loc[
        (exposure.arm == "gmm_dynamic") & (exposure.regime == "dawn/dusk") & (exposure.metric == "linear_accuracy")
    ]
    assert dusk.before_exposure.tolist() == [95, 95]
    assert dusk.after_exposure.tolist() == [70, 70]
    np.testing.assert_allclose(dusk.improvement, -25)
    incomplete = metrics.loc[~(metrics.regime.eq("dawn/dusk") & metrics.global_step.eq(2))]
    assert "dawn/dusk" not in set(first_exposure_scores(incomplete, phases).regime)


def test_online_baselines_need_no_data_fitted_clusters(creation_namespace: dict[str, Any]) -> None:
    """Baseline specifications declare fixed capacity and learned routing without data-derived initialization."""
    specs = creation_namespace["make_online_baseline_specs"](4, 12)
    assert [spec["num_experts"] for spec in specs] == [4, 12, 0]
    assert {spec["name"] for spec in specs} == {"self_fixed_small", "self_fixed_budget", "dense"}
    assert all(spec["guidance_weight"] == 0 and "algorithm" not in spec and "distance" not in spec for spec in specs)
    assert initialization_audit(pd.DataFrame(specs)).baseline_eligible.all()


def test_prefix_calibration_rejects_future_rows_and_regimes(creation_namespace: dict[str, Any]) -> None:
    """Even same-regime lookahead beyond the declared prefix cannot initialize the treatment or its ablation."""
    rows = [
        {"clip_id": str(i), "regime": regime, "scene": "highway"}
        for i, regime in enumerate(["daytime", "daytime", "daytime", "dawn/dusk", "night"])
    ]
    check = creation_namespace["audit_observed_prefix"]
    audit = check(rows, rows[:2], ["dawn/dusk", "night"])
    assert audit["clip_ids"] == ["0", "1"]
    assert audit["fitted_regimes"] == ["daytime"]
    with pytest.raises(ValueError, match="exact observed initial prefix"):
        check(rows, [rows[0], rows[2]], ["dawn/dusk", "night"])
    with pytest.raises(ValueError, match="later unseen"):
        check(rows, rows[:4], ["dawn/dusk", "night"])


@pytest.mark.parametrize("scope,future", [("full_stream", True), ("future_domains", False), ("unrecorded", False)])
def test_future_or_unknown_initialization_is_never_a_primary_baseline(scope: str, future: bool) -> None:
    """A familiar method name cannot hide pre-exposure information or undocumented initialization."""
    methods = pd.DataFrame(
        [
            {"name": "self_fixed_small", "mode": "self", "initialization_scope": scope, "uses_future_data": future},
            {
                "name": "self_fixed_budget",
                "mode": "self",
                "initialization_scope": "random_no_clusters",
                "uses_future_data": False,
            },
        ]
    )
    audit = initialization_audit(methods).set_index("name")
    assert not audit.loc["self_fixed_small", "baseline_eligible"]
    assert audit.loc["self_fixed_budget", "baseline_eligible"]


@pytest.mark.parametrize("algorithm", ["self_fixed_small", "self_fixed_budget"])
def test_online_baselines_train_and_resume_without_clustering(
    creation_namespace: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, algorithm: str
) -> None:
    """Exercise real online gradients and exact replay while rejecting any attempted cluster fitting or update."""
    ns = creation_namespace

    def forbidden(*_args: object) -> None:
        raise AssertionError("An ordinary online baseline must not fit or update clusters.")

    def baseline_model(namespace: dict[str, Any], name: str) -> torch.nn.Module:
        model, _ = base_tests.adaptive_model_and_state(namespace)
        spec = next(spec for spec in namespace["make_online_baseline_specs"](2, 3, False) if spec["name"] == name)
        if spec["num_experts"] == 3:
            namespace["resize_adaptive_experts"](model, [0, 1, 0])
        # The reused replay harness reads this projection; the self-routing training branch never uses it.
        model.adaptive_state = {"projection": {"mean": [0.0] * 384, "components": np.eye(16, 384).tolist()}}
        model.online_spec = spec
        model.augment = torch.nn.Identity()
        return model

    ns.update(fit_gmm=forbidden, update_online_method=forbidden)
    monkeypatch.setattr(online_tests, "method_model", baseline_model)
    online_tests.test_actual_training_loop_with_phase_shifts_and_resume(ns, tmp_path, algorithm)
