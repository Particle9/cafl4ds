"""Check notebook GMM selection and Torch posteriors against independent references."""

import ast
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import t as student_t
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

PerformancePanel = tuple[pd.DataFrame, list[dict[str, Any]], list[tuple[str, str, int, str, bool]]]


@pytest.fixture
def gmm_notebook() -> dict[str, Any]:
    """Load the notebook's actual functions without running data loading or training."""
    path = Path(__file__).resolve().parents[2] / "notebooks/moe_router_clustering_distance_comparison.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {
        "np": np,
        "pd": pd,
        "torch": torch,
        "student_t": student_t,
        "Any": Any,
        "math": math,
        "warnings": warnings,
        "GaussianMixture": GaussianMixture,
        "ConvergenceWarning": ConvergenceWarning,
        "threadpool_limits": threadpool_limits,
    }
    definitions = {
        "distance_columns",
        "scaled_features",
        "router_targets",
        "fit_gmm",
        "gmm_diagnostics",
        "choose_count",
        "fit_distance_variant",
        "build_performance_tables",
    }
    constants = {
        "descriptor_names",
        "descriptor_groups",
        "feature_variants",
        "min_experts",
        "max_experts",
        "cluster_seed",
        "cluster_n_init",
        "cluster_min_fraction",
        "cluster_min_separation",
        "cluster_bootstrap_replicates",
        "feature_scale_floor",
        "feature_z_clip",
        "target_temperature",
        "gmm_loglik_tolerance",
        "gmm_reg_covar",
        "gmm_max_iter",
        "gmm_tol",
        "performance_modes",
        "baseline_modes",
    }
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        nodes: list[ast.stmt] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in definitions:
                nodes.append(node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in constants for target in node.targets
            ):
                nodes.append(node)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    namespace.update(cluster_n_init=2, cluster_bootstrap_replicates=0, max_experts=4)
    return namespace


def _mixture_samples(seed: int, size: int) -> np.ndarray:
    """Draw three clearly separated components with correlated, unequal spreads."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, size)
    centers = np.array([[-5.0, -4.0], [0.0, 4.0], [5.0, -3.0]])
    factors = np.array([[[0.6, 0.0], [0.3, 0.4]], [[0.4, 0.0], [-0.2, 0.7]], [[0.8, 0.0], [0.5, 0.3]]])
    return np.asarray(centers[labels] + np.einsum("nij,nj->ni", factors[labels], rng.normal(size=(size, 2))))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_targets_match_sklearn_posteriors_after_component_reordering(
    gmm_notebook: dict[str, Any], dtype: torch.dtype
) -> None:
    """Covariance, priors, feature scaling and component ordering all survive JSON export."""
    ns = gmm_notebook
    train = _mixture_samples(51, 1500)
    model = ns["fit_gmm"](train, 3, 13)
    order = [2, 0, 1]
    recipe = {
        "columns": [0, 1],
        "mean": [0.3, -0.8],
        "scale": [1.2, 0.9],
        "multipliers": [0.7, 0.6],
        "centers": model.means_[order].tolist(),
        "weights": model.weights_[order].tolist(),
        "precisions_cholesky": model.precisions_cholesky_[order].tolist(),
    }
    ns["distance_models"] = {"synthetic": json.loads(json.dumps(recipe, allow_nan=False))}
    rng = np.random.default_rng(7)
    descriptors = torch.tensor(rng.normal(size=(2, 9, 2)), dtype=dtype)
    scaled = ns["scaled_features"](descriptors.numpy(), recipe).reshape(-1, 2)
    expected = model.predict_proba(scaled)[:, order].reshape(2, 9, 3)
    actual = ns["router_targets"]({"num_experts": 3, "mode": "cluster", "distance": "synthetic"}, descriptors)
    np.testing.assert_allclose(actual.numpy(), expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.sum(-1), torch.ones_like(actual[..., 0]))


def test_temperature_sharpens_posterior_and_fixed_control_still_interpolates(gmm_notebook: dict[str, Any]) -> None:
    """Temperature changes uncertainty while the illumination control retains its original targets."""
    ns = gmm_notebook
    ns["distance_models"] = {
        "synthetic": {
            "columns": [0],
            "mean": [0.0],
            "scale": [1.0],
            "multipliers": [1.0],
            "centers": [[-1.0], [1.0]],
            "weights": [0.3, 0.7],
            "precisions_cholesky": [[[1.0]], [[1.0]]],
        }
    }
    descriptors = torch.tensor([[[-0.4], [0.0], [0.6]]])
    spec = {"num_experts": 2, "mode": "cluster", "distance": "synthetic"}
    soft = ns["router_targets"](spec, descriptors)
    ns["target_temperature"] = 0.5
    sharp = ns["router_targets"](spec, descriptors)
    assert torch.all(sharp.max(-1).values > soft.max(-1).values)
    ns["normalizer"] = {"low": 0.0, "high": 1.0}
    fixed = ns["router_targets"]({"mode": "fixed", "num_experts": 3}, torch.tensor([[[0.0], [0.25], [1.0]]]))
    torch.testing.assert_close(fixed, torch.tensor([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]]))


def test_count_selection_recovers_three_components(gmm_notebook: dict[str, Any]) -> None:
    """Held-out likelihood identifies the known three-component distribution."""
    count, candidates = gmm_notebook["choose_count"](_mixture_samples(11, 3000), _mixture_samples(19, 1500), 13)
    assert count == 3
    assert [row["experts"] for row in candidates] == [2, 3, 4]
    assert all(row["valid"] for row in candidates)


def test_nonconverged_and_degenerate_candidates_are_rejected(gmm_notebook: dict[str, Any]) -> None:
    """Failed EM fits and insufficient diversity cannot silently become routing anchors."""
    ns = gmm_notebook
    ns["gmm_max_iter"] = 1
    with pytest.raises(ValueError, match="convergence"):
        ns["choose_count"](_mixture_samples(11, 300), _mixture_samples(19, 100), 13)
    with pytest.raises(ValueError, match="insufficient samples"):
        ns["choose_count"](np.ones((30, 2)), np.ones((10, 2)), 13)


def test_component_mass_and_mean_separation_are_enforced(gmm_notebook: dict[str, Any]) -> None:
    """A high likelihood cannot bypass the occupancy or separation guards."""
    ns = gmm_notebook
    fit, hold = _mixture_samples(11, 1000), _mixture_samples(19, 500)
    model = ns["fit_gmm"](fit, 3, 13)
    assert ns["gmm_diagnostics"](model, fit, hold)["valid"]
    ns["cluster_min_fraction"] = 0.4
    result = ns["gmm_diagnostics"](model, fit, hold)
    assert not result["valid"]
    assert "fit_mass" in result["reason"]
    ns["cluster_min_fraction"] = 0.02
    ns["cluster_min_separation"] = 100.0
    result = ns["gmm_diagnostics"](model, fit, hold)
    assert not result["valid"]
    assert "separation" in result["reason"]


def test_refitted_anchors_roundtrip_and_have_valid_soft_occupancy(gmm_notebook: dict[str, Any]) -> None:
    """Real recipe construction yields finite ordered anchors and correctly normalized targets."""
    ns = gmm_notebook
    rng = np.random.default_rng(42)
    fit = rng.normal(size=(400, 8, len(ns["descriptor_names"])))
    hold = rng.normal(size=(100, 8, len(ns["descriptor_names"])))
    # Two separated illumination modes; keep unrelated channels as nuisance descriptors.
    fit[..., 0] = rng.choice([-3.0, 2.0], size=(400, 1)) + rng.normal(scale=0.3, size=(400, 8))
    hold[..., 0] = rng.choice([-3.0, 2.0], size=(100, 1)) + rng.normal(scale=0.3, size=(100, 8))
    recipe = ns["fit_distance_variant"](ns["feature_variants"][0], fit, hold)
    saved = json.loads(json.dumps(recipe, allow_nan=False))
    assert saved["num_experts"] == 2
    assert saved["mean_log_illumination"] == sorted(saved["mean_log_illumination"])
    np.testing.assert_allclose(sum(saved["occupancy"]), 1.0)
    assert min(saved["occupancy"]) >= ns["cluster_min_fraction"]
    ns["distance_models"] = {"illumination": saved}
    probability = ns["router_targets"](
        {"num_experts": 2, "mode": "cluster", "distance": "illumination"}, torch.tensor(hold[:2])
    )
    assert probability.shape == (2, 8, 2)
    assert torch.isfinite(probability).all()
    torch.testing.assert_close(probability.sum(-1), torch.ones_like(probability[..., 0]))


@pytest.fixture
def performance_panel() -> PerformancePanel:
    """Use correlated seed effects so pairing differs from independent model uncertainty."""
    rows = []
    for seed, offset in [(101, 0.04), (13, -0.02), (42, 0.0)]:
        for arm, accuracy, mse in [
            ("dense", 0.5, 0.04),
            ("self_k3", 0.6, 0.03),
            ("fixed_k3", 0.55, 0.035),
            ("gmm_a", 0.65, 0.02),
            ("gmm_b", 0.7, 0.025),
        ]:
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "regime": "all",
                    "linear_accuracy": accuracy + offset,
                    "masked_rgb_mse": mse + offset / 10,
                }
            )
    groups: list[dict[str, Any]] = [
        {"distance": name, "num_experts": 3, "cluster": f"gmm_{name}", "self": "self_k3", "fixed": "fixed_k3"}
        for name in ["a", "b"]
    ]
    metrics: list[tuple[str, str, int, str, bool]] = [
        ("linear_accuracy", "Linear probing", 100, "percentage points", True),
        ("masked_rgb_mse", "Reconstruction", 1, "RGB MSE", False),
    ]
    return pd.DataFrame(rows), groups, metrics


def test_performance_includes_dense_pairs_and_ranks_shared_controls_once(
    gmm_notebook: dict[str, Any], performance_panel: PerformancePanel
) -> None:
    """Dense and same-K controls all receive seed-aligned effects and unique ranking entries."""
    panel, groups, metrics = performance_panel
    summary, paired, ranking = gmm_notebook["build_performance_tables"](
        {"primary": panel}, groups, [13, 42, 101], metrics, []
    )
    assert set(summary["mode"]) == {"dense", "self", "fixed", "cluster"}
    assert set(paired["baseline"]) == {"dense", "self", "fixed"}
    assert len(paired) == 12
    assert paired["paired_seeds"].eq(3).all()
    assert not ranking.duplicated(["panel", "metric", "arm"]).any()
    assert len(ranking) == 10
    effect = paired.loc[
        paired["distance"].eq("a") & paired["baseline"].eq("dense") & paired["metric"].eq("linear_accuracy")
    ].iloc[0]
    assert effect["mean_delta"] == pytest.approx(15.0)
    # Shared seed noise cancels; independently estimated model uncertainty would not cancel.
    assert effect["ci95_low"] == pytest.approx(15.0)
    assert effect["ci95_high"] == pytest.approx(15.0)
    assert effect["baseline_num_experts"] == 0
    reconstruction = paired.loc[
        paired["distance"].eq("a") & paired["baseline"].eq("dense") & paired["metric"].eq("masked_rgb_mse")
    ].iloc[0]
    assert reconstruction["mean_delta"] == pytest.approx(-0.02)
    assert reconstruction["mean_improvement"] == pytest.approx(0.02)
    assert reconstruction["improvement_ci95_low"] == pytest.approx(0.02)


def test_single_seed_performance_has_no_uncertainty_interval(
    gmm_notebook: dict[str, Any], performance_panel: PerformancePanel
) -> None:
    """A smoke run cannot claim seed variability or a paired confidence interval."""
    panel, groups, metrics = performance_panel
    summary, paired, _ = gmm_notebook["build_performance_tables"](
        {"primary": panel.loc[panel["seed"].eq(13)]}, groups, [13], metrics, []
    )
    assert summary["seed_sd"].isna().all()
    assert paired[["ci95_low", "ci95_high", "improvement_ci95_low", "improvement_ci95_high"]].isna().all().all()


@pytest.mark.parametrize("problem", ["missing", "duplicate", "nonfinite", "regime"])
def test_incomplete_performance_cannot_silently_drop_baseline_seeds(
    gmm_notebook: dict[str, Any], performance_panel: PerformancePanel, problem: str
) -> None:
    """Reject partial or duplicated panels instead of plotting misleading baseline comparisons."""
    panel, groups, metrics = performance_panel
    if problem == "missing":
        panel = panel.iloc[1:]
    elif problem == "duplicate":
        panel = pd.concat([panel, panel.iloc[:1]])
    elif problem == "nonfinite":
        panel.loc[0, "linear_accuracy"] = np.nan
    with pytest.raises(ValueError, match="Missing|Duplicate"):
        gmm_notebook["build_performance_tables"](
            {"primary": panel}, groups, [13, 42, 101], metrics, ["night"] if problem == "regime" else []
        )
