"""Validate DINO patch alignment, training-only projection and paired notebook comparisons offline."""

import ast
import copy
import hashlib
import json
import math
import warnings
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from scipy.stats import t as student_t
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from cafl4ds.jsonio import dumps_valid
from cafl4ds.models.vit import MoEViTEncoder
from cafl4ds.ssl.factory import build_mae

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_router_clustering_dino_comparison.ipynb"


@pytest.fixture
def dino_notebook() -> dict[str, Any]:  # noqa: C901 - extract definitions without executing notebook side effects.
    """Load actual notebook definitions without downloading weights or touching the dataset."""
    namespace: dict[str, Any] = {
        "np": np,
        "pd": pd,
        "torch": torch,
        "F": F,
        "math": math,
        "Any": Any,
        "copy": copy,
        "contextmanager": contextmanager,
        "partial": partial,
        "hashlib": hashlib,
        "dumps_valid": dumps_valid,
        "patch_size": 8,
        "img_size": 128,
        "PCA": PCA,
        "student_t": student_t,
        "GaussianMixture": GaussianMixture,
        "ConvergenceWarning": ConvergenceWarning,
        "warnings": warnings,
        "threadpool_limits": threadpool_limits,
    }
    constants = {
        "descriptor_names",
        "descriptor_groups",
        "pixel_descriptor_count",
        "dino_teacher",
        "dino_projection",
        "feature_variants",
        "dino_repo",
        "dino_model_name",
        "dino_input_size",
        "dino_batch_size",
        "dino_pca_components",
        "cluster_seed",
        "patch_size",
        "luminance_floor",
        "feature_scale_floor",
        "feature_z_clip",
        "target_temperature",
        "min_experts",
        "max_experts",
        "cluster_n_init",
        "cluster_min_fraction",
        "cluster_min_separation",
        "cluster_bootstrap_replicates",
        "gmm_loglik_tolerance",
        "gmm_reg_covar",
        "gmm_max_iter",
        "gmm_tol",
        "adaptive_settings",
    }
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        nodes: list[ast.stmt] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                node.decorator_list = [
                    decorator
                    for decorator in node.decorator_list
                    if (isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "torch.no_grad")
                    or (isinstance(decorator, ast.Name) and decorator.id == "contextmanager")
                ]
                nodes.append(node)
            elif (
                cell["id"] in {"distance-settings", "distance-descriptors", "dino-frozen-features"}
                and isinstance(node, ast.Assign)
                and all(isinstance(target, ast.Name) and target.id in constants for target in node.targets)
            ):
                nodes.append(node)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                if node.target.id == "descriptor_names":
                    nodes.append(node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Subscript) and ast.unparse(target) == "descriptor_groups['dino']"
                for target in node.targets
            ):
                nodes.append(node)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                if ast.unparse(node.value.func) == "feature_variants.append":
                    nodes.append(node)
        # Defer annotations of unrelated definitions; none of their bodies execute here.
        code = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(code), str(NOTEBOOK), "exec"), namespace)  # noqa: S102
    namespace["patchify"] = __import__("cafl4ds.models.vit", fromlist=["patchify"]).patchify
    return namespace


class RecordingTeacher(torch.nn.Module):  # type: ignore[misc]  # Torch has no stubs in the mypy hook environment.
    """Supply known row-major patch tokens and expose inputs for independent alignment checks."""

    def __init__(self) -> None:
        """Keep a parameter to verify that no teacher graph reaches the student."""
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.inputs: list[torch.Tensor] = []

    def forward_features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Use patch identity as each feature value, independent of channel."""
        self.inputs.append(images.detach().clone())
        grid = images.shape[-1] // 14
        tokens = torch.arange(grid * grid, device=images.device).float()[None, :, None]
        return {"x_norm_patchtokens": tokens.expand(len(images), -1, 384) * self.weight}


def test_teacher_normalization_alignment_microbatches_and_no_grad(dino_notebook: dict[str, Any]) -> None:
    """A patch identity oracle verifies token order, view normalization and teacher isolation."""
    ns = dino_notebook
    teacher = RecordingTeacher().eval().requires_grad_(False)
    ns.update(dino_teacher=teacher, dino_batch_size=2)
    images = torch.full((3, 3, 128, 128), 0.5, requires_grad=True)
    features = ns["dino_patch_features"](images)
    assert features.shape == (3, 256, 384)
    torch.testing.assert_close(features[0, :, 0], torch.arange(256).float())
    assert [len(batch) for batch in teacher.inputs] == [2, 1]
    expected = (torch.tensor([0.5, 0.5, 0.5]) - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor(
        [0.229, 0.224, 0.225]
    )
    torch.testing.assert_close(teacher.inputs[0][0, :, 100, 100], expected)
    assert not features.requires_grad
    assert teacher.weight.grad is None
    teacher.train()
    with pytest.raises(RuntimeError, match="eval mode"):
        ns["dino_patch_features"](images)


def test_pca_serialization_matches_sklearn_and_does_not_refit_on_holdout(dino_notebook: dict[str, Any]) -> None:
    """Training-fit PCA matches sklearn transform even for strongly shifted held-out features."""
    ns = dino_notebook
    rng = np.random.default_rng(21)
    fit = rng.normal(size=(12, 8, 384)).astype(np.float32)
    hold = rng.normal(loc=20, size=(2, 8, 384)).astype(np.float32)
    recipe = ns["fit_dino_projection"](fit)
    saved = json.loads(json.dumps(recipe, allow_nan=False))
    reference = PCA(n_components=16, svd_solver="randomized", random_state=13).fit(fit.reshape(-1, 384))
    actual = ns["project_dino_features"](torch.from_numpy(hold), saved).numpy()
    np.testing.assert_allclose(actual.reshape(-1, 16), reference.transform(hold.reshape(-1, 384)), atol=3e-5)
    np.testing.assert_allclose(saved["mean"], fit.reshape(-1, 384).mean(0), atol=1e-6)
    assert saved["fit_patch_count"] == 96
    assert saved["fit_partition"] == "training-fit clips only"


def test_pixel_features_unchanged_when_dino_is_disabled(dino_notebook: dict[str, Any]) -> None:
    """The five original recipes retain their exact descriptors and avoid teacher inference."""
    ns = dino_notebook
    ns["dino_teacher"] = None
    images = torch.rand(2, 3, 128, 128)
    pixels = ns["patch_descriptors"](images)
    assert pixels.shape == (2, 256, 11)
    torch.testing.assert_close(pixels, ns["pixel_patch_descriptors"](images), rtol=0, atol=0)
    assert len(ns["descriptor_names"]) == 27
    assert ns["descriptor_groups"]["dino"] == list(range(11, 27))
    assert [v["name"] for v in ns["feature_variants"]] == [
        "illumination",
        "rgb",
        "rgb_position",
        "illum_texture",
        "illum_rgb_texture",
        "dino",
    ]
    with pytest.raises(RuntimeError, match="PCA"):
        ns["patch_descriptors"](images, include_dino=True)


def test_dino_posterior_matches_independent_sklearn_model(dino_notebook: dict[str, Any]) -> None:
    """Semantic columns, saved scales and full covariances produce actual GMM posteriors."""
    ns = dino_notebook
    rng = np.random.default_rng(41)
    raw = rng.normal(size=(300, 27))
    columns, multipliers = ns["distance_columns"](ns["feature_variants"][-1])
    recipe = {
        "columns": columns,
        "mean": raw[:, columns].mean(0).tolist(),
        "scale": raw[:, columns].std(0).tolist(),
        "multipliers": multipliers.tolist(),
    }
    values = ns["scaled_features"](raw, recipe)
    with threadpool_limits(limits=2):
        fitted = GaussianMixture(n_components=2, random_state=13, reg_covar=1e-4).fit(values)
    recipe.update(
        centers=fitted.means_.tolist(),
        weights=fitted.weights_.tolist(),
        precisions_cholesky=fitted.precisions_cholesky_.tolist(),
    )
    ns["distance_models"] = {"dino": json.loads(json.dumps(recipe, allow_nan=False))}
    actual = ns["router_targets"]({"mode": "cluster", "distance": "dino", "num_experts": 2}, torch.tensor(raw[:12]))
    np.testing.assert_allclose(actual.numpy(), fitted.predict_proba(values[:12]), atol=1e-8)


def test_direct_comparison_pairs_seeds_and_orients_reconstruction(dino_notebook: dict[str, Any]) -> None:
    """Perfectly correlated seed effects cancel, and lower reconstruction error counts as improvement."""
    ns = dino_notebook
    ns["metric_specs"] = [
        ("linear_accuracy", "Linear probing", 100, "percentage points", True),
        ("masked_rgb_mse", "Reconstruction", 1, "RGB MSE", False),
    ]
    rows = [
        {
            "seed": seed,
            "arm": arm,
            "regime": "all",
            "linear_accuracy": accuracy + offset,
            "masked_rgb_mse": error + offset,
        }
        for seed, offset in [(42, 0.01), (13, -0.01), (101, 0.0)]
        for arm, accuracy, error in [("dino", 0.7, 0.02), ("pixel", 0.6, 0.03)]
    ]
    groups = [
        {"distance": "dino", "cluster": "dino", "num_experts": 8, "label": "DINOv2 PCA"},
        {"distance": "rgb", "cluster": "pixel", "num_experts": 5, "label": "RGB"},
    ]
    panel = pd.DataFrame(rows)
    result = ns["dino_pairwise_comparisons"]({"primary": panel}, groups, [13, 42, 101])
    assert result["mean_improvement"].tolist() == pytest.approx([10, 0.01])
    np.testing.assert_allclose(result["ci95_low"], result["ci95_high"], atol=1e-12)
    assert result["dino_experts"].eq(8).all() and result["pixel_experts"].eq(5).all()
    one_seed = ns["dino_pairwise_comparisons"]({"primary": panel.loc[panel.seed.eq(13)]}, groups, [13])
    assert one_seed[["ci95_low", "ci95_high"]].isna().all().all()
    with pytest.raises(ValueError, match="Missing or duplicate"):
        ns["dino_pairwise_comparisons"]({"primary": panel.iloc[1:]}, groups, [13, 42, 101])


def test_new_notebook_is_unexecuted_and_uses_separate_outputs() -> None:
    """A copied experiment cannot present previous pixel-only outputs as DINO results."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
    sources = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "outputs/moe-router-gmm-dino-comparison" in sources
    assert 'include_dino=spec.get("distance") in {"dino", "dino_adaptive"}' in sources
    assert '"dino_projection": dino_projection' in sources


def adaptive_model_and_state(ns: dict[str, Any]) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build a real two-block student and a known two-component density for structural tests."""
    ns["moe_blocks"] = (0, 1)
    ns["adaptive_spec"] = {
        "name": "adaptive_dino",
        "kind": "moe",
        "mode": "adaptive",
        "distance": "dino_adaptive",
        "num_experts": 2,
        "guidance_weight": 0.01,
    }
    ns["activate_spec"] = lambda spec: ns.update(num_experts=spec["num_experts"])
    ns["distance_models"] = {}
    model = build_mae(
        MoEViTEncoder(
            img_size=16,
            patch_size=8,
            embed_dim=8,
            depth=2,
            num_heads=2,
            num_experts=2,
            top_k=2,
            moe_blocks=(0, 1),
            router_noise_std=0.0,
        ),
        mask_ratio=0.5,
        decoder_dim=8,
        decoder_depth=1,
        decoder_heads=2,
    )
    covariance = np.broadcast_to(np.eye(16) * 0.1, (2, 16, 16)).copy()
    recipe = {
        "num_experts": 2,
        "columns": list(range(11, 27)),
        "mean": [0.0] * 16,
        "scale": [1.0] * 16,
        "multipliers": [0.25] * 16,
        "centers": [[-0.2] * 16, [0.2] * 16],
        "weights": [0.5, 0.5],
        "covariances": covariance.tolist(),
        "precisions_cholesky": (covariance / 0.1 / np.sqrt(0.1)).tolist(),
    }
    state = {"recipe": recipe, "stable_ids": [0, 1], "next_id": 2, "last_structure_step": 0, "updates": 0}
    ns["reset_adaptive_moments"](state)
    model.adaptive_state = copy.deepcopy(state)
    return model, state


def test_split_preserves_function_and_survivor_optimizer_state(dino_notebook: dict[str, Any]) -> None:
    """Duplicating an expert and halving its router probability preserves the pre-split mixture."""
    ns = dino_notebook
    model, _ = adaptive_model_and_state(ns)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    layer = model.encoder.blocks[0].mlp
    tokens = torch.randn(2, 4, 8)
    sum(model.encoder.blocks[block].mlp(tokens).features.square().mean() for block in (0, 1)).backward()
    optimizer.step()
    before = layer(tokens).features.detach()
    survivor = next(layer.experts[0].parameters())
    survivor_moment = optimizer.state[survivor]["exp_avg"].clone()
    router_moment = optimizer.state[layer.router.weight]["exp_avg"].clone()
    ns["resize_adaptive_experts"](model, [0, 1, 0], optimizer, split_parent=0)
    for block in (0, 1):
        assert len(model.encoder.blocks[block].mlp.experts) == 3
        assert model.encoder.blocks[block].mlp.num_experts == model.encoder.blocks[block].mlp.top_k == 3
    torch.testing.assert_close(layer(tokens).features, before, rtol=1e-5, atol=1e-6)
    assert next(layer.experts[0].parameters()) is survivor
    assert next(layer.experts[2].parameters()) is not survivor
    torch.testing.assert_close(optimizer.state[survivor]["exp_avg"], survivor_moment)
    torch.testing.assert_close(optimizer.state[layer.router.weight]["exp_avg"][:2], router_moment)
    assert optimizer.state[layer.router.weight]["exp_avg"][2].count_nonzero() == 0
    assert next(layer.experts[2].parameters()) not in optimizer.state
    optimizer.zero_grad(set_to_none=True)
    layer(tokens).features.square().mean().backward()
    optimizer.step()
    ns["resize_adaptive_experts"](model, [0, 2], optimizer)
    assert len(layer.experts) == layer.router.out_features == 2
    assert len({id(p) for p in optimizer.param_groups[0]["params"]}) == len(list(model.parameters()))
    optimizer.zero_grad(set_to_none=True)
    layer(tokens).features.square().mean().backward()
    optimizer.step()


def test_online_density_moves_and_structural_actions_respect_bounds(dino_notebook: dict[str, Any]) -> None:
    """Shifted batches move anchors; broad/low-mass components trigger actual bounded split/prune actions."""
    ns = dino_notebook
    model, state = adaptive_model_and_state(ns)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ns["adaptive_settings"].update(
        ema_rate=0.5,
        structure_start=1,
        structure_interval=1,
        cooldown_steps=1,
        patience=1,
        split_trace=0.0,
        split_mass=0.0,
        prune_mass=0.0,
        min_experts=2,
        max_experts=3,
    )
    raw = torch.randn(3, 8, 27) + 1.5
    model.train()
    stats, event = ns["update_adaptive_gmm"](model, optimizer, raw, 1)
    assert event["action"] == "split"
    assert stats["active_experts"] == 3
    assert stats["anchor_drift"] > 0
    assert model.adaptive_state["stable_ids"] == [0, 1, 2]
    _, event = ns["update_adaptive_gmm"](model, optimizer, raw, 2)
    assert event is None  # At the configured maximum.
    ns["adaptive_settings"].update(prune_mass=1.0, split_trace=float("inf"))
    stats, event = ns["update_adaptive_gmm"](model, optimizer, raw, 3)
    assert event["action"] == "prune"
    assert stats["active_experts"] == 2
    _, event = ns["update_adaptive_gmm"](model, optimizer, raw, 4)
    assert event is None  # At the configured minimum.
    recipe = model.adaptive_state["recipe"]
    np.testing.assert_allclose(sum(recipe["weights"]), 1.0)
    for covariance in recipe["covariances"]:
        assert np.linalg.eigvalsh(covariance).min() >= ns["gmm_reg_covar"] - 1e-10
    model.eval()
    frozen = copy.deepcopy(model.adaptive_state)
    with pytest.raises(RuntimeError, match="only during training"):
        ns["update_adaptive_gmm"](model, optimizer, raw, 5)
    assert model.adaptive_state == frozen
    assert state["updates"] == 0  # Initial calibration was not mutated.


def test_dynamic_checkpoint_restores_architecture_optimizer_and_density(
    dino_notebook: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A split checkpoint reloads into the initial smaller architecture and continues the same next update."""
    ns = dino_notebook
    model, _ = adaptive_model_and_state(ns)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ns["adaptive_settings"].update(
        ema_rate=0.1,
        structure_start=1,
        structure_interval=1,
        cooldown_steps=1,
        patience=1,
        split_trace=0.0,
        split_mass=0.0,
        prune_mass=0.0,
        min_experts=2,
        max_experts=3,
    )
    tokens = torch.randn(2, 4, 8)
    layer = model.encoder.blocks[0].mlp
    layer(tokens).features.square().mean().backward()
    optimizer.step()
    ns["update_adaptive_gmm"](model, optimizer, torch.randn(3, 8, 27), 1)
    checkpoint = tmp_path / "dynamic.pt"
    torch.save(
        {"method": model.state_dict(), "optimizer": optimizer.state_dict(), "adaptive_state": model.adaptive_state},
        checkpoint,
    )
    saved = torch.load(checkpoint, weights_only=True)
    restored, _ = adaptive_model_and_state(ns)
    ns["restore_adaptive_state"](restored, saved["adaptive_state"])
    restored.load_state_dict(saved["method"], strict=True)
    resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    resumed_optimizer.load_state_dict(saved["optimizer"])
    for candidate, candidate_optimizer in [(model, optimizer), (restored, resumed_optimizer)]:
        candidate_optimizer.zero_grad(set_to_none=True)
        candidate.encoder.blocks[0].mlp(tokens).features.square().mean().backward()
        candidate_optimizer.step()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    assert restored.adaptive_state == model.adaptive_state


def test_pruning_respects_learned_router_usage(dino_notebook: dict[str, Any]) -> None:
    """An anchor with little posterior mass cannot remove an expert that still receives router traffic."""
    ns = dino_notebook
    model, _ = adaptive_model_and_state(ns)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ns["adaptive_settings"].update(
        ema_rate=1.0,
        structure_start=1,
        structure_interval=1,
        cooldown_steps=1,
        patience=1,
        split_trace=0.0,
        split_mass=0.0,
        prune_mass=0.0,
        min_experts=2,
        max_experts=3,
    )
    ns["update_adaptive_gmm"](model, optimizer, torch.randn(2, 8, 27), 1)
    ns["adaptive_settings"].update(prune_mass=0.01, split_trace=float("inf"))
    stats, event = ns["update_adaptive_gmm"](
        model,
        optimizer,
        torch.full((2, 8, 27), 100.0),
        2,
        torch.ones(3) / 3,
    )
    assert stats["min_component_mass"] < 0.01
    assert event is None
    assert stats["active_experts"] == 3


def test_calibration_sampling_preserves_clip_and_patch_identities(dino_notebook: dict[str, Any]) -> None:
    """Semantic calibration uses the exact selected clips and patch indices in their requested order."""
    ns = dino_notebook
    ns["records"] = {"train": [{"index": i} for i in range(3)]}
    ns["device"] = torch.device("cpu")
    ns["loader"] = lambda rows, _seed: [(torch.tensor([row["index"] for row in rows]), None, None)]
    ns["dino_patch_features"] = lambda images: (images[:, None, None] * 1000 + torch.arange(256)[None, :, None]).expand(
        -1, -1, 384
    )
    features = ns["sampled_dino_features"](np.array([2, 0]), np.array([[7, 1], [3, 9]]))
    np.testing.assert_array_equal(features[..., 0], [[2007, 2001], [3, 9]])


def test_adaptive_initialization_uses_only_short_warmup(dino_notebook: dict[str, Any]) -> None:
    """Initialize a finite serializable density directly from the supplied warm-up, without searching K."""
    ns = dino_notebook
    rng = np.random.default_rng(42)
    pixels = rng.normal(size=(32, 8, 11))
    semantic = rng.normal(size=(32, 8, 384)).astype(np.float32)
    semantic[:16] += 4
    ns["adaptive_settings"]["initial_experts"] = 2
    ns["cluster_n_init"] = 1
    state = ns["initialize_adaptive_calibration"](pixels, semantic)
    saved = json.loads(json.dumps(state, allow_nan=False))
    assert saved["projection"]["fit_patch_count"] == 256
    assert saved["recipe"]["num_experts"] == 2
    assert saved["updates"] == 0
    assert saved["stable_ids"] == [0, 1]
    rebuilt = ns["recipe_from_moments"](saved)
    np.testing.assert_allclose(rebuilt["centers"], saved["recipe"]["centers"], atol=1e-8)
    np.testing.assert_allclose(rebuilt["covariances"], saved["recipe"]["covariances"], atol=1e-8)


def test_actual_training_loop_resumes_across_expert_growth(
    dino_notebook: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Exercise actual MAE masking, guidance, topology updates and exact mid-epoch checkpoint replay."""
    ns = dino_notebook
    model, _ = adaptive_model_and_state(ns)
    projection = {"mean": [0.0] * 384, "components": np.eye(16, 384).tolist()}
    model.adaptive_state["projection"] = projection
    model.augment = torch.nn.Identity()
    images = [torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16)]
    ns.update(
        dino_teacher=RecordingTeacher().eval().requires_grad_(False),
        dino_projection=projection,
        run_dir=tmp_path,
        device=torch.device("cpu"),
        protocol_hash="test-protocol",
        learning_rate=1e-3,
        weight_decay=1e-4,
        epochs=1,
        steps_per_epoch=2,
        total_updates=2,
        gradient_clip=1.0,
        gradient_every_steps=100,
        training_log_every_steps=1,
        checkpoint_every_steps=1,
        evaluate_every_steps=100,
        balance_weight=0.01,
        analysis_block=1,
        records={"train": []},
        perf_counter=perf_counter,
        write_status=lambda **_kwargs: None,
        loader=lambda *_args: [(image, None, None) for image in images],
    )
    ns["adaptive_settings"].update(
        ema_rate=0.1,
        structure_start=1,
        structure_interval=1,
        cooldown_steps=1,
        patience=1,
        split_trace=0.0,
        split_mass=0.0,
        prune_mass=0.0,
        min_experts=2,
        max_experts=3,
    )
    intermediate: list[bytes] = []
    original_replace = ns["atomic_replace"]

    def record_checkpoint(source: Path, target: Path) -> None:
        original_replace(source, target)
        if target.name == "checkpoint_last.pt" and not intermediate:
            intermediate.append(target.read_bytes())

    ns["atomic_replace"] = record_checkpoint
    completed = ns["train_model"](model, ns["adaptive_spec"], 13)
    expected = copy.deepcopy(completed.state_dict())
    expected_density = copy.deepcopy(completed.adaptive_state)
    folder = tmp_path / "seed_13" / "adaptive_dino"
    assert pd.read_csv(folder / "adaptive_steps.csv")["active_experts"].tolist() == [3, 3]
    assert pd.read_csv(folder / "adaptive_events.csv")["action"].tolist() == ["split"]
    (folder / "checkpoint_last.pt").write_bytes(intermediate[0])
    resumed, _ = adaptive_model_and_state(ns)
    resumed.adaptive_state["projection"] = projection
    resumed.augment = torch.nn.Identity()
    actual = ns["train_model"](resumed, ns["adaptive_spec"], 13)
    for key, value in expected.items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    assert actual.adaptive_state == expected_density
    assert pd.read_csv(folder / "adaptive_steps.csv")["global_step"].tolist() == [1, 2]
