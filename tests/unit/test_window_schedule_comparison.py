"""Check canonical-batch replay, paired randomness, bounded DINO reuse and saved sweep reports."""

import ast
import copy
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import nbformat
import pandas as pd
import pytest
import torch

from scripts.window_schedule_comparison import (
    TeacherFeatureCache,
    build_training_plan,
    paired_view_seed,
    report_schedule_comparison,
    training_conditions,
)

from . import test_moe_router_dino_notebook as base_tests
from . import test_moe_router_online_clustering_notebook as online_tests
from . import test_online_expert_creation as creation_tests

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_tinyvit_single_pass_window_epoch_comparison.ipynb"


def canonical_stream() -> tuple[list[dict], list[list[int]], list[dict]]:
    """Use short phase-ending batches so no schedule can silently drop or regroup an image."""
    rows = [
        {"clip_id": str(i), "scene": "highway", "regime": regime}
        for i, regime in enumerate(["daytime"] * 3 + ["night"] * 3)
    ]
    batches = [[0, 1], [2], [3, 4], [5]]
    phases = [
        {
            "phase_id": i,
            "regime": regime,
            "location": "highway",
            "phase_key": f"{regime} | highway",
            "start_batch": i * 2,
            "end_batch": (i + 1) * 2,
            "images": 3,
            "start_image": i * 3,
            "end_image": (i + 1) * 3,
        }
        for i, regime in enumerate(["daytime", "night"])
    ]
    return rows, batches, phases


def test_epochs_apply_to_every_schedule_and_strict_single_pass_is_included() -> None:
    """Plans must match data/update budgets within each epoch count while differing in local replay order."""
    _rows, batches, phases = canonical_stream()
    conditions = training_conditions([2, 4], [1, 2], 2)
    plans = {condition["condition_id"]: build_training_plan(batches, phases, condition, 2) for condition in conditions}
    assert len(plans) == 6
    assert plans["batch_e1"]["batches"] == plans["window_4_e1"]["batches"] == batches
    assert plans["batch_e2"]["batches"] == [[0, 1], [0, 1], [2], [2], [3, 4], [3, 4], [5], [5]]
    assert plans["window_4_e2"]["batches"] == [[0, 1], [2], [0, 1], [2], [3, 4], [5], [3, 4], [5]]
    for plan in plans.values():
        epochs = plan["condition"]["epochs"]
        assert plan["total_updates"] == len(batches) * epochs
        assert plan["positions"][-1]["unique_images_seen"] == 6
        assert plan["positions"][-1]["images_seen"] == 6 * epochs
        assert plan["phases"][0]["end_batch"] == 2 * epochs
        assert all(len({canonical_stream()[0][index]["regime"] for index in batch}) == 1 for batch in plan["batches"])


@pytest.mark.parametrize("sizes,epochs", [([3], [1]), ([4], [2]), ([4], [1, 1]), ([True], [1]), ([], [1])])
def test_invalid_or_unfair_grids_are_rejected(sizes: list[int], epochs: list[int]) -> None:
    """Reject noncanonical batch splits, duplicated cases and grids without a true single-pass anchor."""
    with pytest.raises(ValueError):
        training_conditions(sizes, epochs, 2)


def test_view_seed_follows_data_identity_and_visit_instead_of_optimizer_position() -> None:
    """Different window orders must present the same augmented images and masks for each batch visit."""
    _, batches, phases = canonical_stream()
    signatures = []
    for condition in training_conditions([4], [1, 2], 2)[-2:]:
        plan = build_training_plan(batches, phases, condition, 2)
        draws = {}
        for row in plan["positions"]:
            generator = torch.Generator().manual_seed(paired_view_seed(13, row["source_batch_id"], row["visit"]))
            draws[(row["source_batch_id"], row["visit"])] = torch.rand(6, generator=generator)
        signatures.append(draws)
    for key in signatures[0]:
        torch.testing.assert_close(signatures[0][key], signatures[1][key], rtol=0, atol=0)
    assert paired_view_seed(13, 0, 1) != paired_view_seed(13, 0, 2)


def test_teacher_cache_requires_exact_views_and_projection_and_is_bounded(tmp_path: Path) -> None:
    """Reuse actual descriptor values without teacher work; changes to views/PCA must miss and LRU must stay bounded."""
    cache = TeacherFeatureCache(tmp_path / "cache", max_gib=0.000002)
    images = torch.rand(2, 3, 4, 4)
    expected = torch.rand(2, 8, 16)
    calls = []

    def compute() -> torch.Tensor:
        calls.append(True)
        return expected

    torch.testing.assert_close(cache.get(images, {"pca": 1}, tuple(expected.shape), compute), expected)
    torch.testing.assert_close(cache.get(images.clone(), {"pca": 1}, tuple(expected.shape), compute), expected)
    cache.get(images + 1, {"pca": 1}, tuple(expected.shape), compute)
    cache.get(images, {"pca": 2}, tuple(expected.shape), compute)
    assert len(calls) == 3 and cache.hits == 1
    assert cache.bytes <= cache.max_bytes
    before = set(cache.root.glob("*.npy"))
    disabled = TeacherFeatureCache(cache.root, max_gib=0)
    disabled.get(images, {"pca": 1}, tuple(expected.shape), compute)
    assert set(cache.root.glob("*.npy")) == before  # Disabling reuse does not delete another run's cached results.


@pytest.fixture
def sweep_namespace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Load the notebook's real engine with an offline test teacher and a small student."""
    monkeypatch.setattr(creation_tests, "NOTEBOOK", NOTEBOOK)
    ns = creation_tests.creation_namespace.__wrapped__(monkeypatch)
    ns.update(
        json=json,
        device=torch.device("cpu"),
        paired_view_seed=paired_view_seed,
        enable_checkpointing=True,
        enable_gradient_diagnostics=False,
        record_pairing_fingerprints=True,
        teacher_feature_cache=TeacherFeatureCache(tmp_path / "teacher_cache", max_gib=0.01),
        dino_contract={"state_sha256": "offline-oracle"},
        evaluate_every_windows=None,
        checkpoint_every_windows=None,
        active_condition={},
    )
    return ns


class SeededBrightness(torch.nn.Module):
    """Make the augmentation depend on the notebook's paired per-batch RNG rule."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Apply one sampled multiplier while retaining all patch identities."""
        return images * (0.8 + 0.2 * torch.rand(()))


def test_real_schedule_training_pairing_reuse_and_exact_resume(sweep_namespace: dict[str, Any], tmp_path: Path) -> None:
    """Actual gradients must agree at one epoch; all layouts share view fingerprints and resume mid-window exactly."""
    ns = sweep_namespace
    torch.manual_seed(9)
    template = online_tests.method_model(ns, "gmm_dynamic")
    template.adaptive_state["settings"].update(
        structure_start=2,
        structure_interval=2,
        patience=1,
        cooldown_steps=1,
        split_trace=0.0,
        split_mass=0.0,
        allow_pruning=False,
    )
    template.augment = SeededBrightness()
    teacher = base_tests.RecordingTeacher().eval().requires_grad_(False)
    original_forward = teacher.forward_features
    teacher.forward_features = lambda images: {key: value * 0.01 for key, value in original_forward(images).items()}
    rows, batches, phases = canonical_stream()
    images = torch.rand(len(rows), 3, 16, 16)
    ns.update(
        dino_teacher=teacher,
        dino_projection=template.adaptive_state["projection"],
        experiment_dir=tmp_path,
        shared_protocol={"stream": {}, "seeds": [13]},
        scene_to_id={"highway": 0},
        train_eval_per_scene_regime=2,
        split_seed=13,
        batch_size=2,
        learning_rate=1e-3,
        weight_decay=1e-4,
        gradient_clip=1.0,
        gradient_every_steps=100,
        training_log_every_steps=1,
        checkpoint_every_steps=1,
        evaluate_every_steps=100,
        balance_weight=0.01,
        analysis_block=1,
        records={"train": rows},
        perf_counter=perf_counter,
        write_status=lambda **_kwargs: None,
        evaluate_checkpoint=lambda *_args: None,
        arms=[template.online_spec],
    )
    snapshots, fingerprints = {}, {}
    intermediate = []
    original_replace = ns["atomic_replace"]

    def replace_and_capture(source: Path, target: Path) -> None:
        original_replace(source, target)
        if target.name == "checkpoint_last.pt" and ns["active_condition"]["condition_id"] == "window_4_e2":
            if torch.load(target, weights_only=True)["global_step"] == 3:
                intermediate.append(target.read_bytes())

    ns["atomic_replace"] = replace_and_capture
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for condition in training_conditions([2, 4], [1, 2], 2):
            plan = build_training_plan(batches, phases, condition, 2)
            ns["activate_condition"](plan)
            ns["loader"] = lambda *_args: [(images[indices], None, None) for indices in ns["stream_batches"]]
            finished = ns["train_model"](copy.deepcopy(template), template.online_spec, 13)
            snapshots[condition["condition_id"]] = copy.deepcopy(finished.state_dict())
            folder = ns["run_dir"] / "seed_13/gmm_dynamic"
            fingerprints[condition["condition_id"]] = (
                pd.read_csv(folder / "pairing_fingerprints.csv")
                .set_index(["source_batch_id", "visit"])
                .sha256.sort_index()
            )
        for name in ["window_2_e1", "window_4_e1"]:
            for key, value in snapshots["batch_e1"].items():
                torch.testing.assert_close(snapshots[name][key], value, rtol=0, atol=0)
        pd.testing.assert_series_equal(fingerprints["batch_e2"], fingerprints["window_4_e2"])
        assert ns["teacher_feature_cache"].misses == 8  # Four original batches, two distinct augmented visits.
        assert ns["teacher_feature_cache"].hits > 0
        checkpoint = ns["run_dir"] / "seed_13/gmm_dynamic/checkpoint_last.pt"
        checkpoint.write_bytes(intermediate[0])
        actual = ns["train_model"](copy.deepcopy(template), template.online_spec, 13)
        for key, value in snapshots["window_4_e2"].items():
            torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    finally:
        torch.set_num_threads(previous_threads)


def test_completed_cases_are_reused_without_constructing_models(
    sweep_namespace: dict[str, Any], tmp_path: Path
) -> None:
    """A completed saved case with matching protocol and final evaluations must take the fast path."""
    ns = sweep_namespace
    folder = tmp_path / "batch_e1"
    (folder / "seed_13/gmm_dynamic").mkdir(parents=True)
    (folder / "confirmation").mkdir()
    (folder / "seed_13/gmm_dynamic/training_summary.json").write_text(
        json.dumps({"protocol_hash": "same", "updates": 4})
    )
    pd.DataFrame([{"arm": "gmm_dynamic", "seed": 13}]).to_csv(folder / "confirmation/external_metrics.csv", index=False)
    pd.DataFrame([{"arm": "gmm_dynamic", "seed": 13, "global_step": 4, "regime": "all"}]).to_csv(
        folder / "external_metrics_by_step.csv",
        index=False,
    )
    ns.update(
        run_dir=folder,
        protocol_hash="same",
        total_updates=4,
        reuse_completed_cases=True,
        active_condition={"label": "Single pass"},
    )

    def forbidden_model(*_args, **_kwargs) -> None:
        pytest.fail("A completed case should not instantiate or train a model")

    ns["initialize_at_count"] = forbidden_model
    assert ns["run_schedule_case"]({"name": "gmm_dynamic"}, 13) is False


def test_reports_keep_epoch_groups_and_do_not_infer_missing_final_points(tmp_path: Path) -> None:
    """Reports join actual schedule progress and leave an incomplete condition's endpoint missing."""
    _, batches, phases = canonical_stream()
    conditions = training_conditions([4], [1, 2], 2)
    (tmp_path / "sweep_manifest.json").write_text(json.dumps({"conditions": conditions, "seeds": [13]}))
    for condition in conditions:
        folder = tmp_path / condition["condition_id"]
        folder.mkdir()
        plan = build_training_plan(batches, phases, condition, 2)
        pd.DataFrame(plan["positions"]).to_csv(folder / "stream_update_schedule.csv", index=False)
        steps = [0] if condition["condition_id"] == "window_4_e2" else [0, plan["total_updates"]]
        pd.DataFrame(
            [
                {
                    "arm": "gmm_dynamic",
                    "seed": 13,
                    "regime": "all",
                    "global_step": step,
                    "linear_accuracy": 0.5,
                    "knn_accuracy": 0.4,
                    "masked_rgb_mse": 0.1,
                    "rankme": 8,
                }
                for step in steps
            ]
        ).to_csv(folder / "external_metrics_by_step.csv", index=False)
    result = report_schedule_comparison(tmp_path, regimes=("all",))
    assert len(result["figures"]) == 2 and not result["training_rerun"]
    final = pd.read_csv(result["final_per_seed"])
    assert "window_4_e2" not in set(final.condition_id)
    assert any("incomplete" in note for note in result["notes"])
    assert all(Path(path).stat().st_size > 1000 for path in result["figures"])
    with pytest.raises(FileNotFoundError, match="No saved evaluations"):
        report_schedule_comparison(tmp_path, arm="dense", regimes=("all",))


def test_notebook_schema_model_and_epoch_controls() -> None:
    """The artifact uses the cheap model, original DINO and an explicit local epoch grid with clean output."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    cells = {cell.id: cell.source for cell in notebook.cells}
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.execution_count is None and cell.outputs == []
    assert "img_size, patch_size = 128, 8" in cells["distance-settings"]
    assert "embed_dim, depth, num_heads = 96, 4, 3" in cells["distance-settings"]
    assert "epoch_counts = [1, 3]" in cells["distance-settings"]
    assert 'dino_model_name = "dinov2_vits14"' in cells["distance-settings"]
    assert "for epoch in range(" not in cells["illum-training"]
    assert "paired_view_seed(" in cells["illum-training"]
    assert "len(canonical_batches[0])" in cells["online-warmup"]
