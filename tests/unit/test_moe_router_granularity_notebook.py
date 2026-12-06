"""Check pixel aggregation, region-to-token alignment, GMM targets and paired reporting."""

import ast
import json
import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from scipy.stats import t as student_t
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from cafl4ds.models.vit import MoEViTEncoder, patchify
from cafl4ds.ssl.factory import build_mae

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_router_clustering_granularity_comparison.ipynb"


@pytest.fixture
def granularity_notebook() -> dict[str, Any]:
    """Load the notebook's actual functions without data loading or expensive training."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {
        "np": np,
        "pd": pd,
        "torch": torch,
        "F": F,
        "patchify": patchify,
        "math": math,
        "warnings": warnings,
        "Any": Any,
        "Iterator": Iterator,
        "contextmanager": contextmanager,
        "partial": partial,
        "student_t": student_t,
        "GaussianMixture": GaussianMixture,
        "ConvergenceWarning": ConvergenceWarning,
        "threadpool_limits": threadpool_limits,
        "expert_count": 3,
    }
    definitions = {
        "patch_descriptors",
        "region_targets_to_tokens",
        "granularity_columns",
        "scaled_features",
        "router_targets",
        "gmm_region_posteriors",
        "capture_training_routing",
        "router_guidance_losses",
        "fit_gmm",
        "gmm_diagnostics",
        "choose_count",
        "fit_granularity_variant",
        "build_whole_image_comparison",
    }
    constants = {
        "descriptor_names",
        "descriptor_groups",
        "luminance_floor",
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
    }
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        nodes: list[ast.stmt] = [
            node
            for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in definitions)
            or (
                isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets)
            )
        ]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)  # noqa: S102
    namespace.update(img_size=16, patch_size=4, cluster_n_init=2)
    return namespace


@pytest.mark.parametrize("region_size", [2, 4, 8, 16])
def test_descriptors_use_direct_region_pixels(granularity_notebook: dict[str, Any], region_size: int) -> None:
    """Compare brightness, color and contrast with independent NumPy region calculations."""
    ns = granularity_notebook
    image = torch.rand((2, 3, 16, 16), generator=torch.Generator().manual_seed(41))
    actual = ns["patch_descriptors"](image, region_size).numpy()
    expected = []
    for sample in image.numpy():
        regions = []
        for y in range(0, 16, region_size):
            for x in range(0, 16, region_size):
                rgb = sample[:, y : y + region_size, x : x + region_size]
                linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                luminance = (linear * np.array([0.2126, 0.7152, 0.0722])[:, None, None]).sum(0)
                # Torch's even-sample median is the lower middle observation.
                median = np.sort(luminance.ravel())[(luminance.size - 1) // 2]
                regions.append([np.log(median), *rgb.mean((1, 2)), np.log(luminance.std())])
        expected.append(regions)
    assert actual.shape == (2, (16 // region_size) ** 2, 11)
    np.testing.assert_allclose(actual[..., :5], np.array(expected), atol=1e-6, rtol=1e-6)


def test_whole_image_statistics_are_not_mean_patch_statistics(granularity_notebook: dict[str, Any]) -> None:
    """A global median and contrast differ from averages of uniform local patches."""
    ns = granularity_notebook
    image = torch.ones(1, 3, 16, 16)
    image[..., :8, :8] = 0.1
    local = ns["patch_descriptors"](image, 4)
    whole = ns["patch_descriptors"](image, 16)
    assert whole[0, 0, 0].item() == pytest.approx(0, abs=1e-6)
    assert abs(whole[0, 0, 0] - local[..., 0].mean()) > 0.5
    assert whole[0, 0, 4] > local[..., 4].mean() + 1


def test_region_broadcast_preserves_row_major_token_identity(granularity_notebook: dict[str, Any]) -> None:
    """Each quadrant reaches the correct tokens rather than being repeated as a flat sequence."""
    ns = granularity_notebook
    region = torch.eye(4)[None]
    actual = ns["region_targets_to_tokens"](region, 8)
    expected = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]])
    torch.testing.assert_close(actual.argmax(-1).reshape(4, 4), expected)
    whole = ns["region_targets_to_tokens"](torch.tensor([[[0.1, 0.6, 0.3]]]), 16)
    torch.testing.assert_close(whole, torch.tensor([0.1, 0.6, 0.3]).expand(1, 16, 3))
    with pytest.raises(ValueError, match="Posterior count"):
        ns["region_targets_to_tokens"](region, 16)


def test_fine_region_posteriors_are_averaged_within_correct_tokens(granularity_notebook: dict[str, Any]) -> None:
    """Mixed memberships are averaged as probabilities, respecting both spatial axes."""
    ns = granularity_notebook
    foreground = torch.arange(64, dtype=torch.float64).reshape(8, 8) / 63
    fine = torch.stack([foreground, 1 - foreground], dim=-1)[None].reshape(1, 64, 2)
    actual = ns["region_targets_to_tokens"](fine, 2).reshape(4, 4, 2)
    expected = torch.empty(4, 4, 2, dtype=torch.float64)
    for y in range(4):
        for x in range(4):
            mean = foreground[y * 2 : y * 2 + 2, x * 2 : x * 2 + 2].mean()
            expected[y, x] = torch.stack([mean, 1 - mean])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(-1), torch.ones(4, 4, dtype=torch.float64))
    with pytest.raises(ValueError, match="tile and align"):
        ns["region_targets_to_tokens"](fine, 3)


@pytest.mark.parametrize("region_size", [2, 4, 8, 16])
def test_soft_gmm_targets_match_sklearn_then_broadcast(granularity_notebook: dict[str, Any], region_size: int) -> None:
    """Compare with sklearn posteriors averaged over each token's constituent pixels."""
    ns = granularity_notebook
    rng = np.random.default_rng(42)
    train = rng.normal(size=(600, 2))
    train[:, 0] += rng.choice([-4, 4], size=600)
    model = ns["fit_gmm"](train, 3, 13)
    order = [2, 0, 1]
    recipe = {
        "columns": [0, 1],
        "mean": [0.2, -0.4],
        "scale": [1.1, 0.9],
        "multipliers": [0.8, 0.6],
        "centers": model.means_[order].tolist(),
        "weights": model.weights_[order].tolist(),
        "precisions_cholesky": model.precisions_cholesky_[order].tolist(),
    }
    ns["granularity_models"] = {"test": recipe}
    grid = 16 // region_size
    descriptors = torch.tensor(rng.normal(size=(2, grid * grid, 2)), dtype=torch.float64)
    z = ns["scaled_features"](descriptors.numpy(), recipe)
    posterior = model.predict_proba(z.reshape(-1, 2))[:, order].reshape(2, grid, grid, 3)
    pixel_posteriors = np.repeat(np.repeat(posterior, region_size, axis=1), region_size, axis=2)
    expected = pixel_posteriors.reshape(2, 4, 4, 4, 4, 3).mean(axis=(2, 4)).reshape(2, 16, 3)
    spec = {"mode": "cluster", "granularity": "test", "region_size": region_size, "num_experts": 3}
    actual = ns["router_targets"](spec, descriptors)
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize("region_size", [2, 8])
def test_guidance_selects_actual_visible_tokens_and_excludes_cls(
    granularity_notebook: dict[str, Any], region_size: int
) -> None:
    """A shuffled MAE keep order receives the correct region targets, regardless of CLS routing."""
    ns = granularity_notebook
    ns["granularity_models"] = {
        "test": {
            "columns": [0],
            "mean": [0.0],
            "scale": [1.0],
            "multipliers": [1.0],
            "centers": [[-2.0], [2.0]],
            "weights": [0.5, 0.5],
            "precisions_cholesky": [[[1.0]], [[1.0]]],
        }
    }
    spec = {"mode": "cluster", "granularity": "test", "region_size": region_size, "num_experts": 2}
    descriptors = torch.linspace(-2, 2, (16 // region_size) ** 2).reshape(1, -1, 1)
    targets = ns["router_targets"](spec, descriptors)
    shuffle = torch.tensor([[15, 1, 6, *[i for i in range(16) if i not in {15, 1, 6}]]])
    visible = targets[:, shuffle[0, :3]]
    probabilities = torch.cat([torch.tensor([[[0.99, 0.01]]]), visible], dim=1).requires_grad_()
    captured = {"ids_restore": shuffle.argsort(1), "kept": 3, "probabilities": {3: probabilities}}
    loss = ns["router_guidance_losses"](spec, captured, descriptors)["total"]
    assert loss.item() == pytest.approx(0, abs=1e-10)
    loss.backward()
    assert probabilities.grad is not None


@pytest.mark.parametrize("region_size", [2, 4])
def test_fine_grids_train_with_256_token_mae(granularity_notebook: dict[str, Any], region_size: int) -> None:
    """Both new grids support a real masked MoE forward and finite task/guidance gradients."""
    ns = granularity_notebook
    ns.update(img_size=128, patch_size=8, moe_blocks=(0,))
    ns["granularity_models"] = {
        "fine": {
            "columns": [0],
            "mean": [0.0],
            "scale": [1.0],
            "multipliers": [1.0],
            "centers": [[-3.0], [-1.0], [0.0]],
            "weights": [0.3, 0.4, 0.3],
            "precisions_cholesky": [[[1.0]], [[1.0]], [[1.0]]],
        }
    }
    encoder = MoEViTEncoder(
        img_size=128,
        patch_size=8,
        embed_dim=24,
        depth=1,
        num_heads=3,
        mlp_ratio=2.0,
        num_experts=3,
        top_k=3,
        moe_blocks=(0,),
        routing_level="token",
        router_noise_std=0.0,
    )
    model = build_mae(
        encoder,
        mask_ratio=0.75,
        decoder_dim=24,
        decoder_depth=1,
        decoder_heads=3,
        norm_pix_loss=False,
        aux_weight=0.01,
    )
    images = torch.rand(2, 3, 128, 128, generator=torch.Generator().manual_seed(41))
    descriptors = ns["patch_descriptors"](images, region_size)
    assert descriptors.shape == (2, (128 // region_size) ** 2, 11)
    spec = {"mode": "cluster", "granularity": "fine", "region_size": region_size, "num_experts": 3}
    targets = ns["router_targets"](spec, descriptors)
    assert targets.shape == (2, 256, 3)
    torch.testing.assert_close(targets.sum(-1), torch.ones(2, 256))
    with ns["capture_training_routing"](model) as captured:
        losses = model.loss_components(images, augmented=True, mask_noise=torch.rand(2, 256))
    guidance = ns["router_guidance_losses"](spec, captured, descriptors)["total"]
    total = losses.total + 0.01 * guidance
    assert torch.isfinite(total)
    total.backward()
    gradient = model.encoder.blocks[0].mlp.router.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_direct_comparison_pairs_seeds_and_reverses_mse_sign(granularity_notebook: dict[str, Any]) -> None:
    """Scrambled rows still produce paired, metric-aware differences and reject missing seeds."""
    ns = granularity_notebook
    groups = [
        {
            "granularity": "regions_4",
            "cluster": "patch",
            "label": "4 regions",
            "regions_per_image": 4,
            "region_size": 8,
            "num_experts": 3,
        },
        {
            "granularity": "whole_image",
            "cluster": "whole",
            "label": "Whole",
            "regions_per_image": 1,
            "region_size": 16,
            "num_experts": 3,
        },
    ]
    rows = []
    for seed, accuracy, error in [(101, 0.7, 0.04), (13, 0.4, 0.08), (42, 0.6, 0.05)]:
        rows.extend(
            [
                {"arm": "whole", "seed": seed, "regime": "all", "acc": accuracy, "mse": error},
                {"arm": "patch", "seed": seed, "regime": "all", "acc": accuracy + 0.1, "mse": error - 0.01},
            ]
        )
    panel = pd.DataFrame(rows).sample(frac=1, random_state=11)
    metrics = [("acc", "Accuracy", 100, "percentage points", True), ("mse", "MSE", 1, "RGB MSE", False)]
    actual = ns["build_whole_image_comparison"]({"test": panel}, groups, [13, 42, 101], metrics)
    patch = actual.loc[actual["granularity"].eq("regions_4")].set_index("metric")
    assert patch.loc["acc", "mean_improvement_over_whole"] == pytest.approx(10)
    assert patch.loc["mse", "mean_patch_minus_whole"] == pytest.approx(-0.01)
    assert patch.loc["mse", "mean_improvement_over_whole"] == pytest.approx(0.01)
    assert (patch["ci95_high"] - patch["ci95_low"]).abs().max() < 1e-12
    assert actual.loc[actual["granularity"].eq("whole_image"), "mean_improvement_over_whole"].eq(0).all()
    with pytest.raises(ValueError, match="Missing/nonfinite"):
        ns["build_whole_image_comparison"]({"test": panel.iloc[1:]}, groups, [13, 42, 101], metrics)
