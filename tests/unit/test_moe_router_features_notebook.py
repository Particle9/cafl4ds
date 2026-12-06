"""Exercise the actual feature-study notebook offline, without BDD data or downloaded teachers."""

import ast
import copy
import hashlib
import json
import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from html import escape
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from matplotlib.colors import to_hex
from scipy.fft import dctn
from scipy.stats import t as student_t
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from torch.utils.data import Dataset

from cafl4ds.jsonio import dumps_valid
from cafl4ds.models.vit import MoEViTEncoder, TinyViTEncoder, patchify
from cafl4ds.ssl.factory import build_mae

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_router_clustering_features_comparison.ipynb"


@pytest.fixture
def feature_ns() -> dict[str, Any]:
    """Extract definitions, retaining real math/training functions and skipping notebook execution."""
    namespace = dict(globals())
    namespace.update(
        copy=copy,
        math=math,
        warnings=warnings,
        Iterator=Iterator,
        contextmanager=contextmanager,
        datetime=datetime,
        timezone=timezone,
        partial=partial,
        perf_counter=perf_counter,
        sleep=sleep,
        student_t=student_t,
        ConvergenceWarning=ConvergenceWarning,
        threadpool_limits=threadpool_limits,
        Dataset=Dataset,
        dumps_valid=dumps_valid,
        MoEViTEncoder=MoEViTEncoder,
        TinyViTEncoder=TinyViTEncoder,
        build_mae=build_mae,
        plt=plt,
        to_hex=to_hex,
        escape=escape,
    )
    namespace.update(
        patch_size=8,
        img_size=32,
        luminance_floor=1e-4,
        descriptor_names=[str(i) for i in range(11)],
        descriptor_groups={"illumination": [0], "rgb": [1, 2, 3], "texture": [4, 5, 6], "position": [7, 8, 9, 10]},
        feature_scale_floor=1e-3,
        feature_z_clip=6.0,
        target_temperature=1.0,
        cluster_seed=13,
        cluster_n_init=1,
        gmm_reg_covar=1e-4,
        gmm_max_iter=200,
        gmm_tol=1e-3,
        novelty_quantile=0.95,
        device=torch.device("cpu"),
        num_experts=2,
        top_k=2,
        selected_counts=[2],
        moe_blocks=(0, 1),
        analysis_block=1,
        embed_dim=24,
        depth=2,
        num_heads=3,
        mask_ratio=0.75,
        balance_weight=0.01,
        expert_perturbation=0.02,
        router_noise_std=0.0,
        dino_input_size=56,
        dino_batch_size=2,
        adaptive_settings={
            "initial_experts": 2,
            "min_experts": 2,
            "max_experts": 3,
            "allow_pruning": False,
            "ema_rate": 0.1,
            "structure_start": 1,
            "structure_interval": 1,
            "cooldown_steps": 1,
            "patience": 1,
            "prune_mass": 0.01,
            "split_mass": 0.0,
            "split_trace": 0.0,
        },
        distance_models={},
    )
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        nodes = [
            node for node in ast.parse("".join(cell["source"])).body if isinstance(node, ast.FunctionDef | ast.ClassDef)
        ]
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(NOTEBOOK), "exec"), namespace)  # noqa: S102
    namespace["metric_specs"] = [
        ("linear_accuracy", "Linear", 100.0, "%", True),
        ("knn_accuracy", "kNN", 100.0, "%", True),
        ("masked_rgb_mse", "MSE", 1.0, "MSE", False),
        ("rankme", "RankMe", 1.0, "rank", True),
    ]
    return namespace


def make_recipe(ns: dict[str, Any], name: str) -> tuple[dict[str, Any], np.ndarray]:
    """Use known prefix matrices, with enough samples for every declared PCA dimension."""
    rng = np.random.default_rng(31)
    widths = {
        "illumination": 1,
        "rgb": 3,
        "position": 4,
        "texture": 3,
        "handcrafted": 7,
        "hsv": 4,
        "chromaticity": 2,
        "gradient_orientation": 9,
        "lbp_uniform": 10,
        "dct16": 16,
        "raw_pixels": 192,
        "dino": 384,
    }
    variant = next(v for v in ns["make_feature_variants"]() if v["name"] == name)
    blocks = {source: rng.normal(size=(8, 8, widths[source])).astype(np.float32) for source, _, _ in variant["blocks"]}
    projections = {
        source: ns["fit_feature_projection"](blocks[source], pcs)
        for source, pcs, _ in variant["blocks"]
        if pcs is not None
    }
    recipe = ns["fit_feature_recipe"](variant, blocks, projections)
    values = ns["transform_feature_blocks"]({key: torch.tensor(value) for key, value in blocks.items()}, recipe).numpy()
    return recipe, values


def test_notebook_uses_an_independent_run_and_training_is_enabled() -> None:
    """Validate the experiment contract whether the user has run the notebook or not."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            sources.append("".join(cell["source"]))
    source = "\n".join(sources)
    assert "run_training = True" in source and "epochs = 1" in source
    assert "outputs/moe-clustering-feature-comparison" in source
    assert 'feature_descriptors(views, model.adaptive_state["feature_recipe"])' in source
    assert "reshape(-1, descriptors.shape[-1])" in source
    assert 'distance_models[model.online_spec["distance"]]' in source
    assert "include_dino=" not in source
    source_notebook = notebook["metadata"]["feature_study"]["source_notebooks"][0]
    assert (
        hashlib.sha256((NOTEBOOK.parents[1] / source_notebook).read_bytes()).hexdigest()
        == notebook["metadata"]["feature_study"]["source_sha256"]
    )


def test_highlight_table_without_jinja2_preserves_best_values_and_escapes_labels(
    feature_ns: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduce the missing optional dependency while retaining highlighted, correctly formatted HTML."""

    def missing_jinja2(_frame: pd.DataFrame) -> None:
        raise AttributeError("The '.style' accessor requires jinja2")

    monkeypatch.setattr(pd.DataFrame, "style", property(missing_jinja2))
    # IPython's HTML display wrapper does not change the generated markup.
    feature_ns["HTML"] = lambda markup: markup
    table = pd.DataFrame(
        [[25.5, 30.0, 0.02, 4.0], [26.5, 30.0, 0.03, 5.0]],
        columns=["Linear % ↑", "kNN % ↑", "RGB MSE ↓", "RankMe ↑"],
        index=["<DINO & PCA>", "RGB"],
    )
    markup = feature_ns["highlight_feature_table"](table)
    assert "&lt;DINO &amp; PCA&gt;" in markup and "<DINO & PCA>" not in markup
    assert ">25.50</td>" in markup and ">0.0200</td>" in markup
    # Linear/RankMe each have one winner, kNN is tied, and the lower MSE wins.
    assert markup.count("font-weight: bold;") == 5
    assert markup.count('<th scope="col"') == 5
    assert markup.count('<th scope="row"') == 2


def test_pixel_recipes_match_original_descriptors_and_extra_blocks_are_finite(feature_ns: dict[str, Any]) -> None:
    """Original blocks retain exact values; new nonsemantic blocks require no teacher at all."""
    ns = feature_ns
    images = torch.rand(2, 3, 32, 32, requires_grad=True)
    keys = {
        *ns["descriptor_groups"],
        "hsv",
        "chromaticity",
        "gradient_orientation",
        "lbp_uniform",
        "dct16",
        "raw_pixels",
    }
    ns["dino_patch_features"] = lambda _images: pytest.fail("A pixel arm called the teacher")
    blocks = ns["raw_feature_blocks"](images, keys)
    original = ns["pixel_patch_descriptors"](images)
    for key, columns in ns["descriptor_groups"].items():
        torch.testing.assert_close(blocks[key], original[..., columns], rtol=0, atol=0)
    for value in blocks.values():
        assert value.shape[:2] == (2, 16) and torch.isfinite(value).all() and not value.requires_grad
    torch.testing.assert_close(blocks["raw_pixels"], patchify(images.detach(), 8))
    torch.testing.assert_close(blocks["lbp_uniform"].sum(-1), torch.ones(2, 16))


def test_hsv_achromatic_orientation_and_dct_against_independent_transform(feature_ns: dict[str, Any]) -> None:
    """Known images and SciPy verify the feature definitions, beyond merely checking tensor shapes."""
    ns = feature_ns
    constant = torch.full((1, 3, 16, 16), 0.5)
    blocks = ns["raw_feature_blocks"](constant, {"hsv", "gradient_orientation", "lbp_uniform", "dct16"})
    torch.testing.assert_close(blocks["hsv"][..., :3], torch.zeros(1, 4, 3))
    torch.testing.assert_close(blocks["hsv"][..., 3], torch.full((1, 4), 0.5))
    assert blocks["gradient_orientation"].count_nonzero() == 0
    torch.testing.assert_close(blocks["lbp_uniform"][..., 0], torch.ones(1, 4))
    # A horizontal intensity ramp has x gradients only (zero unsigned orientation).
    ramp = torch.linspace(0.1, 0.9, 16)[None, None, None, :].expand(1, 3, 16, 16)
    hist = ns["raw_feature_blocks"](ramp, {"gradient_orientation"})["gradient_orientation"]
    torch.testing.assert_close(hist[..., 0], torch.ones(1, 4))
    assert hist[..., 1:].count_nonzero() == 0
    rgb = torch.rand(1, 3, 16, 16)
    actual = ns["raw_feature_blocks"](rgb, {"dct16"})["dct16"].numpy()
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4))
    gray = (linear * torch.tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1, keepdim=True)
    patches = patchify(gray, 8).numpy().reshape(1, 4, 8, 8)
    expected = dctn(patches, type=2, axes=(-2, -1), norm="ortho")[..., :4, :4].reshape(1, 4, 16)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_pca_serialization_shifted_holdout_and_nested_basis(feature_ns: dict[str, Any]) -> None:
    """Projection agrees with sklearn; transforming shifted future features cannot refit its basis."""
    ns = feature_ns
    rng = np.random.default_rng(3)
    prefix = rng.normal(size=(8, 8, 48))
    future = rng.normal(loc=20, size=(2, 8, 48))
    saved = ns["fit_feature_projection"](prefix, 16)
    snapshot = json.dumps(saved, allow_nan=False)
    reference = PCA(n_components=16, svd_solver="randomized", random_state=13).fit(prefix.reshape(-1, 48))
    actual = ns["apply_feature_projection"](torch.tensor(future), saved).numpy()
    np.testing.assert_allclose(actual.reshape(-1, 16), reference.transform(future.reshape(-1, 48)), atol=1e-9)
    assert json.dumps(saved, allow_nan=False) == snapshot
    assert saved["fit_patch_count"] == 64 and "prefix" in saved["fit_partition"]
    short = ns["fit_feature_recipe"](
        {"name": "short", "label": "short", "blocks": [("dino", 8, 1.0)]}, {"dino": prefix}, {"dino": saved}
    )
    np.testing.assert_equal(short["blocks"][0]["projection"]["components"], saved["components"][:8])
    with pytest.raises(ValueError, match="PCA"):
        ns["fit_feature_projection"](prefix[:1, :1], 16)


@pytest.mark.parametrize(
    "name", ["illumination", "hsv", "lbp_uniform", "dct16", "pixel_pca16", "dino_pca32", "dino_illum_texture"]
)
def test_variable_width_gmm_posteriors_and_identical_creation_control_initialization(
    feature_ns: dict[str, Any], name: str
) -> None:
    """Different feature widths use actual GMM posteriors and the exact same state in the fixed-count arm."""
    ns = feature_ns
    feature, raw = make_recipe(ns, name)
    shared = ns["initialize_feature_state"](feature, raw)
    creation = ns["initialize_method_state"](shared, "gmm_dynamic", raw)
    control = ns["initialize_method_state"](shared, "gmm_fixed", raw)
    assert creation["recipe"]["centers"] == control["recipe"]["centers"]
    assert creation["feature_recipe"] == control["feature_recipe"]
    assert control["settings"]["max_experts"] == control["settings"]["min_experts"] == 2
    recipe = creation["recipe"]
    ns["distance_models"][name] = recipe
    actual = ns["router_targets"]({"mode": "cluster", "distance": name}, torch.tensor(raw, dtype=torch.float64))
    gmm = GaussianMixture(n_components=2)
    gmm.weights_ = np.array(recipe["weights"])
    gmm.means_ = np.array(recipe["centers"])
    gmm.precisions_cholesky_ = np.array(recipe["precisions_cholesky"])
    scaled = ns["scaled_features"](raw, recipe).reshape(-1, feature["dimension"])
    np.testing.assert_allclose(actual.numpy().reshape(-1, 2), gmm.predict_proba(scaled), atol=1e-7)
    json.loads(json.dumps(creation, allow_nan=False))


class SmallTeacher(torch.nn.Module):  # type: ignore[misc]  # Torch is untyped in the mypy hook environment.
    """Supply a frozen deterministic teacher; no network or pretrained checkpoint is required."""

    def forward_features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return 384-channel features on the aligned four-by-four teacher patch grid."""
        pooled = F.adaptive_avg_pool2d(images.mean(1, keepdim=True), 4).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": pooled.expand(-1, -1, 384)}


@pytest.mark.parametrize("name", ["rgb", "pixel_pca16", "dino_pca16"])
def test_two_update_training_growth_checkpoint_and_exact_resume(
    feature_ns: dict[str, Any], tmp_path: Path, name: str
) -> None:
    """Exercise real augmented student updates, split architecture, feature state and checkpoint replay."""
    ns = feature_ns
    feature, raw = make_recipe(ns, name)
    state = ns["initialize_method_state"](ns["initialize_feature_state"](feature, raw), "gmm_dynamic", raw)
    spec: dict[str, Any] = {
        "name": name + "__create",
        "kind": "moe",
        "mode": "adaptive",
        "distance": name,
        "num_experts": 2,
        "guidance_weight": 0.01,
    }
    batches = [
        (torch.rand(2, 3, 32, 32), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)) for _ in range(2)
    ]
    ns.update(
        plt=plt,
        to_hex=to_hex,
        dino_teacher=SmallTeacher().eval().requires_grad_(False),
        run_dir=tmp_path,
        arms=[spec],
        seeds=[13],
        epochs=1,
        total_updates=2,
        steps_per_epoch=2,
        learning_rate=1e-3,
        weight_decay=1e-4,
        gradient_clip=1.0,
        gradient_every_steps=100,
        training_log_every_steps=25,
        evaluate_every_steps=250,
        checkpoint_every_steps=500,
        protocol_hash="synthetic-feature-study",
        records={"train": [None] * 4},
        loader=lambda *_args: iter(batches),
        evaluate_checkpoint=lambda *_args: [],
        stream_phases=[
            {
                "phase_id": 0,
                "phase_key": "daytime | highway",
                "regime": "daytime",
                "location": "highway",
                "start_batch": 0,
                "end_batch": 2,
            }
        ],
    )
    ns["activate_spec"](spec)
    model = ns["initialize_at_count"](13)["moe"]
    model.online_spec = spec
    ns["restore_adaptive_state"](model, state)
    trained = ns["train_model"](model, spec, 13)
    assert trained.adaptive_state["recipe"]["num_experts"] == 3
    assert trained.adaptive_state["updates"] == 2
    assert trained.adaptive_state["feature_recipe"] == feature
    checkpoint = torch.load(tmp_path / "seed_13" / spec["name"] / "checkpoint_last.pt", weights_only=True)
    assert checkpoint["global_step"] == 2 and checkpoint["images_seen"] == 4
    ns["activate_spec"](spec)
    restored = ns["initialize_at_count"](13)["moe"]
    restored.online_spec = spec
    ns["restore_adaptive_state"](restored, state)
    restored = ns["train_model"](restored, spec, 13)
    for key, tensor in trained.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], tensor, rtol=0, atol=0)
    assert restored.adaptive_state == trained.adaptive_state


def test_paired_effects_missing_seeds_and_mse_direction(feature_ns: dict[str, Any]) -> None:
    """Matched seed effects cancel common variability, while missing/duplicate pairs fail explicitly."""
    rows = []
    for seed, shift in [(13, -0.1), (42, 0), (101, 0.1)]:
        for arm, delta in [("candidate", 0.1), ("reference", 0)]:
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "linear_accuracy": 0.4 + shift + delta,
                    "knn_accuracy": 0.3 + shift + delta,
                    "rankme": 4 + shift + delta,
                    "masked_rgb_mse": 0.03 + shift / 100 - delta / 10,
                }
            )
    frame = pd.DataFrame(rows)
    effects = feature_ns["paired_feature_effects"](frame, "candidate", "reference", [13, 42, 101])
    np.testing.assert_allclose(effects.improvement, [10, 10, 0.01, 0.1], atol=1e-10)
    assert (effects.ci95_high - effects.ci95_low).max() < 1e-10
    with pytest.raises(ValueError, match="Missing paired"):
        feature_ns["paired_feature_effects"](frame.iloc[1:], "candidate", "reference", [13, 42, 101])
    with pytest.raises(ValueError, match="Duplicate"):
        feature_ns["paired_feature_effects"](
            pd.concat([frame, frame.iloc[:1]]), "candidate", "reference", [13, 42, 101]
        )
