"""Verify live student routing features and their use in all three expert-creation protocols."""

import ast
import copy
import json
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.colors import to_hex

from scripts.report_expert_creation import COMPARISON_GROUPS, comparison_group_specs
from scripts.student_routing_features import extract_student_patch_features

from . import test_continuous_video_stream as video_tests
from . import test_moe_online_expert_creation_vit_b_notebook as pretrained_tests
from . import test_moe_router_dino_notebook as base_tests

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("", "_video", "_window")


@pytest.fixture(params=VARIANTS, ids=["stills", "video", "window"])
def student_namespace(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[dict[str, Any]]:
    """Execute real notebook definitions and feature setup against a tiny official-format student checkpoint."""
    suffix = request.param
    path = ROOT / f"notebooks/moe_online_expert_creation_vit_b{suffix}_student_features_comparison.ipynb"
    monkeypatch.setattr(pretrained_tests, "NOTEBOOK", path)
    pretrained = pretrained_tests.pretrained_namespace.__wrapped__(tmp_path)
    ns = base_tests.dino_notebook.__wrapped__()
    ns.update(pretrained)
    ns["Dataset"] = torch.utils.data.Dataset
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        nodes = [
            node
            for node in ast.parse("".join(cell["source"])).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        ]
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)  # noqa: S102
    descriptors = next(c for c in notebook["cells"] if c["id"] == "distance-descriptors")
    for node in ast.parse("".join(descriptors["source"])).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"descriptor_names", "descriptor_groups"}:
                ns[node.targets[0].id] = ast.literal_eval(node.value)
    ns.update(
        repo_root=ROOT,
        variant=suffix,
        student_feature_stop_block=1,
        student_feature_batch_size=1,
        student_pca_components=4,
        student_feature_settings={"source": "current_student_shared_trunk", "stop_before_block": 1},
        protocol={},
        enable_checkpointing=True,
        evaluate_every_windows=5,
        checkpoint_every_windows=5,
        cluster_seed=13,
        novelty_quantile=0.95,
        plt=plt,
        to_hex=to_hex,
        cluster_n_init=1,
        cluster_patches_per_clip=8,
        groupby=groupby,
        build_video_stream=video_tests.video.build_video_stream,
        prequential_video_rows=video_tests.video.prequential_video_rows,
        device=torch.device("cpu"),
    )
    feature_cell = next(c for c in notebook["cells"] if c["id"] == "student-live-features")
    exec(compile("".join(feature_cell["source"]), str(path), "exec"), ns)  # noqa: S102

    def unexpected_teacher(*_args, **_kwargs) -> None:
        pytest.fail("Student routing features must never load an external teacher")

    monkeypatch.setattr(torch.hub, "load", unexpected_teacher)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield ns
    finally:
        torch.set_num_threads(previous_threads)


def test_native_patch_order_live_weights_and_read_only_extraction(student_namespace: dict[str, Any]) -> None:
    """Compare against the actual shared trunk, exclude expert feedback, and preserve mixed modes/RNG/gradients."""
    ns = student_namespace
    model = ns["initialize_at_count"](13)["moe"]
    model.train()
    model.encoder.blocks[0].eval()
    images = torch.rand(3, 3, 32, 32, requires_grad=True)
    modes = [module.training for module in model.modules()]
    before = copy.deepcopy(model.state_dict())
    rng = torch.random.get_rng_state()
    actual = ns["student_patch_features"](model, images)
    assert not actual.requires_grad and images.grad is None
    assert actual.shape == (3, 16, 24)
    assert [module.training for module in model.modules()] == modes
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    for name, value in before.items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())
    with torch.no_grad():
        patches = model.encoder._embed_patches(images)
        cls = (model.encoder.cls_token + model.encoder.pos_embed[:, :1]).expand(len(images), -1, -1)
        expected = (
            model.encoder.blocks[0].forward_with_aux(torch.cat([cls, patches], 1), deterministic=True).features[:, 1:]
        )
    torch.testing.assert_close(actual, expected)
    with torch.no_grad():
        model.encoder.blocks[1].mlp.experts[0].fc2.bias.add_(3)
    torch.testing.assert_close(ns["student_patch_features"](model, images), actual)
    with torch.no_grad():
        model.encoder.blocks[0].mlp.fc2.bias.add_(0.25)
    assert not torch.allclose(ns["student_patch_features"](model, images), actual)
    with pytest.raises(ValueError, match="within the encoder"):
        extract_student_patch_features(model, images, stop_before_block=2)
    with pytest.raises(ValueError, match="before every MoE"):
        extended = copy.deepcopy(model)
        extended.encoder.blocks.append(copy.deepcopy(model.encoder.blocks[0]))
        extract_student_patch_features(extended, images, stop_before_block=2)


@pytest.mark.parametrize("checkpointing", [True, False], ids=["checkpoints-on", "checkpoints-off"])
def test_prefix_calibration_real_training_and_exact_resume(  # noqa: C901 - check both save modes in each real protocol.
    student_namespace: dict[str, Any], tmp_path: Path, checkpointing: bool
) -> None:
    """Fit actual prefix-only PCA/GMM and recover identical student weights, density and video logs after a split."""
    ns = student_namespace
    ns["enable_checkpointing"] = checkpointing
    ns["adaptive_settings"].update(initial_experts=2, min_experts=2, max_experts=3)
    if ns["variant"] == "_video":
        source_rows = video_tests.frame_rows()
        regimes = ["daytime", "dawn/dusk", "night"]
    else:
        regimes = ["daytime", "night"]
        source_rows = [
            {"clip_id": str(i), "path": str(i), "regime": regime, "scene": "highway"}
            for i, regime in enumerate(["daytime"] * 3 + ["night"] * 3)
        ]
    rows, batches, phases = ns["build_situation_stream"](source_rows, regimes, ["highway"], 2)
    for index, row in enumerate(rows):
        row["image_index"] = index
    images = torch.rand(len(rows), 3, 32, 32)
    consumed_prefix = []

    def prefix_loader(selected: list[dict], *_args) -> list[tuple]:
        consumed_prefix.extend(row["image_index"] for row in selected)
        return [
            (images[[row["image_index"] for row in selected[i : i + 2]]], None, None)
            for i in range(0, len(selected), 2)
        ]

    ns["loader"] = prefix_loader
    warm_rows = rows[: min(3, phases[0]["images"])]
    ns["audit_observed_prefix"](rows, warm_rows, regimes[1:])
    pixels, semantic = ns["collect_warm_student_features"](warm_rows)
    assert consumed_prefix == list(range(len(warm_rows)))
    assert semantic.shape == (len(warm_rows), 8, 24)
    shared = ns["initialize_adaptive_calibration"](pixels, semantic)
    projection = copy.deepcopy(shared["projection"])
    raw = np.concatenate([pixels, ns["project_student_features"](torch.from_numpy(semantic), projection).numpy()], -1)
    state = ns["initialize_method_state"](shared, "gmm_dynamic", raw)
    state["settings"].update(
        structure_start=2,
        structure_interval=2,
        cooldown_steps=1,
        patience=1,
        split_trace=0.0,
        split_mass=0.0,
        allow_pruning=False,
    )
    ns.update(batch_size=2, epochs=1)
    if ns["variant"] == "_window":
        batches, phases, windows, schedule = ns["build_window_schedule"](batches, phases, 3, 2)
        ns.update(stream_windows=windows, stream_update_schedule=schedule, steps_per_stream=len(batches), epochs=2)
    ns.update(
        run_dir=tmp_path,
        protocol_hash="live-student-features-test",
        learning_rate=1e-3,
        weight_decay=1e-4,
        gradient_clip=1.0,
        gradient_every_steps=100,
        training_log_every_steps=1,
        checkpoint_every_steps=1,
        evaluate_every_steps=100,
        analysis_block=1,
        steps_per_epoch=len(batches),
        total_updates=len(batches),
        records={"train": rows},
        stream_batches=batches,
        stream_phases=phases,
        fixed_masks=torch.rand(1, 16),
        perf_counter=perf_counter,
        write_status=lambda **_kwargs: None,
        loader=lambda *_args: [(images[indices], None, None) for indices in batches],
        evaluate_checkpoint=lambda *_args: None,
        distance_models={},
    )
    spec = {
        "name": "gmm_dynamic",
        "kind": "moe",
        "mode": "adaptive",
        "distance": "student_adaptive",
        "algorithm": "gmm_dynamic",
        "num_experts": 2,
        "guidance_weight": 0.01,
    }

    def fresh_model() -> torch.nn.Module:
        ns.update(num_experts=2, top_k=2)
        model = ns["initialize_at_count"](13)["moe"]
        model.online_spec = spec
        model.adaptive_state = copy.deepcopy(state)
        model.augment = torch.nn.Identity()
        return model

    intermediate = []
    original_replace = ns["atomic_replace"]

    def record_checkpoint(source: Path, target: Path) -> None:
        original_replace(source, target)
        if target.name == "checkpoint_last.pt" and torch.load(target, weights_only=True)["global_step"] == 2:
            intermediate.append(target.read_bytes())

    ns["atomic_replace"] = record_checkpoint
    finished = ns["train_model"](fresh_model(), spec, 13)
    expected_weights, expected_state = copy.deepcopy(finished.state_dict()), copy.deepcopy(finished.adaptive_state)
    assert finished.adaptive_state["projection"] == projection
    assert len(finished.encoder.blocks[1].mlp.experts) == 3
    folder = tmp_path / "seed_13/gmm_dynamic"
    assert pd.read_csv(folder / "adaptive_events.csv").action.tolist() == ["split"]
    if not checkpointing:
        assert not (folder / "checkpoint_last.pt").exists()
        assert not intermediate
        assert json.loads((folder / "training_summary.json").read_text())["checkpointing_enabled"] is False
        return
    video_logs = {
        name: pd.read_csv(folder / name)
        for name in ["video_frame_metrics.csv", "video_frame_experts.csv"]
        if (folder / name).exists()
    }
    (folder / "checkpoint_last.pt").write_bytes(intermediate[0])
    actual = ns["train_model"](fresh_model(), spec, 13)
    for name, value in expected_weights.items():
        torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)
    assert actual.adaptive_state == expected_state
    for name, expected in video_logs.items():
        pd.testing.assert_frame_equal(pd.read_csv(folder / name), expected)


def test_final_confirmation_uses_live_model_without_checkpoint(student_namespace: dict[str, Any]) -> None:
    """Disabling saves must not break the final confirmation evaluation or require loading a model file."""
    ns = student_namespace
    original_rows = [{"clip_id": "original"}]
    original_frame = pd.DataFrame(original_rows)
    confirmation_rows = [{"clip_id": "confirmation"}]
    ns.update(
        enable_checkpointing=False,
        selected_counts=[2],
        records={"query": original_rows},
        frames={"query": original_frame},
        confirmation_records=confirmation_rows,
        confirmation_frame=pd.DataFrame(confirmation_rows),
        total_updates=3,
        evaluate_checkpoint=lambda *_args: None,
        train_model=lambda model, *_args: model.eval(),
    )

    def evaluate(model: torch.nn.Module, arm: str, seed: int, stage: str) -> tuple[list[dict], dict]:
        assert ns["records"]["query"] is confirmation_rows
        assert stage == "confirmation" and not model.training
        return [{"arm": arm, "seed": seed, "regime": "all", "linear_accuracy": 0.6}], {}

    ns["external_evaluation"] = evaluate
    result = ns["run_stream_arm"]({"name": "dense", "kind": "dense", "mode": "dense"}, 13)
    assert result[0]["linear_accuracy"] == 0.6
    assert ns["records"]["query"] is original_rows and ns["frames"]["query"] is original_frame


@pytest.mark.parametrize("suffix", VARIANTS)
def test_copies_have_no_teacher_code_and_keep_stream_protocol(suffix: str) -> None:
    """Validate complete notebook schemas, clean outputs, source isolation and unchanged stream construction."""
    source = ROOT / f"notebooks/moe_online_expert_creation_vit_b{suffix}_comparison.ipynb"
    path = source.with_name(source.name.replace("_comparison", "_student_features_comparison"))
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    original = nbformat.read(source, as_version=4)
    original_cells = {cell.id: cell.source for cell in original.cells}
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.execution_count is None and cell.outputs == []
            assert "dino" not in cell.source.lower()
            assert "torch.hub.load(" not in cell.source
        if cell.id in {"situation-stream", "online-models", "driving-playback"}:
            assert ast.dump(ast.parse(cell.source)) == ast.dump(ast.parse(original_cells[cell.id]))
    assert notebook.metadata.cafl4ds_variant.routing_feature_source == "current_student_shared_trunk"
    assert "-student-features" in next(cell.source for cell in notebook.cells if cell.id == "creation-report")


def test_report_discloses_live_features_without_mutating_other_comparisons() -> None:
    """Reports cannot promise identical routing targets after independently trained students diverge."""
    original = copy.deepcopy(COMPARISON_GROUPS)
    methods = pd.DataFrame(
        [
            {
                "name": "gmm_dynamic",
                "baseline_eligible": False,
                "prefix_eligible": True,
                "routing_feature_source": "current_student_shared_trunk",
            }
        ]
    )
    group = next(group for group in comparison_group_specs(methods) if group["key"] == "cluster_ablation")
    assert "features and guidance targets may diverge" in group["expectation"]
    assert COMPARISON_GROUPS == original
