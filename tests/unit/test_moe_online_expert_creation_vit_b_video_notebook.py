"""Check the pretrained video student, temporal measurements and exact continuation after expert creation."""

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

from . import test_continuous_video_stream as video_tests
from . import test_moe_online_expert_creation_vit_b_notebook as pretrained_tests
from . import test_moe_router_dino_notebook as base_tests
from . import test_moe_router_online_clustering_notebook as online_tests

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_online_expert_creation_vit_b_video_comparison.ipynb"


@pytest.fixture
def pretrained_namespace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Use actual video-notebook constructors with a small checkpoint in the official encoder format."""
    monkeypatch.setattr(pretrained_tests, "NOTEBOOK", NOTEBOOK)
    return pretrained_tests.pretrained_namespace.__wrapped__(tmp_path)


def test_pretrained_video_weights_normalization_and_replay(
    pretrained_namespace: dict[str, Any], tmp_path: Path
) -> None:
    """Exercise shared encoder/decoder initialization, raw RGB targets, gradients and saved weight restoration."""
    pretrained_tests.test_pretrained_dense_and_moe_share_weights_normalization_and_decoder(pretrained_namespace)
    pretrained_tests.test_pretrained_perturbations_and_checkpoint_replay(pretrained_namespace, tmp_path)


def test_pretrained_video_initialization_audit(pretrained_namespace: dict[str, Any]) -> None:
    """Only baselines using the same pretrained checkpoint can enter the primary video comparison."""
    pretrained_tests.test_report_requires_pretrained_baselines_to_match_treatment(pretrained_namespace)


def test_pretrained_video_training_and_split_checkpoint_resume(
    pretrained_namespace: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resume real pretrained student gradients after a split and reproduce every recorded pre-update frame metric."""
    monkeypatch.setattr(video_tests, "NOTEBOOK", NOTEBOOK)
    ns = video_tests.namespace.__wrapped__(monkeypatch)
    template = online_tests.method_model(ns, "gmm_dynamic")
    ns.update(pretrained_namespace)
    model = ns["initialize_at_count"](13)["moe"]
    model.online_spec = template.online_spec
    model.adaptive_state = copy.deepcopy(template.adaptive_state)
    model.adaptive_state["settings"].update(
        structure_start=2,
        structure_interval=2,
        cooldown_steps=1,
        patience=1,
        split_trace=0.0,
        split_mass=0.0,
        allow_pruning=False,
    )
    model.augment = torch.nn.Identity()
    teacher = base_tests.RecordingTeacher().eval().requires_grad_(False)
    original_forward = teacher.forward_features
    teacher.forward_features = lambda images: {key: value * 0.01 for key, value in original_forward(images).items()}
    rows, batches, phases = video_tests.video.build_video_stream(video_tests.frame_rows(), 2)
    images = [torch.rand(2, 3, 32, 32) for _ in batches]
    ns.update(
        dino_teacher=teacher,
        dino_projection=model.adaptive_state["projection"],
        run_dir=tmp_path,
        device=torch.device("cpu"),
        protocol_hash="pretrained-video-test",
        learning_rate=1e-3,
        weight_decay=1e-4,
        epochs=1,
        steps_per_epoch=4,
        total_updates=4,
        gradient_clip=1.0,
        gradient_every_steps=100,
        training_log_every_steps=1,
        checkpoint_every_steps=1,
        evaluate_every_steps=100,
        balance_weight=0.01,
        analysis_block=1,
        records={"train": rows},
        stream_batches=batches,
        stream_phases=phases,
        fixed_masks=torch.rand(1, 16),
        perf_counter=perf_counter,
        write_status=lambda **_kwargs: None,
        loader=lambda *_args: [(image, None, None) for image in images],
        evaluate_checkpoint=lambda *_args: None,
    )
    intermediate = []
    original_replace = ns["atomic_replace"]

    def record_checkpoint(source: Path, target: Path) -> None:
        original_replace(source, target)
        if target.name == "checkpoint_last.pt" and torch.load(target, weights_only=True)["global_step"] == 2:
            intermediate.append(target.read_bytes())

    ns["atomic_replace"] = record_checkpoint
    finished = ns["train_model"](model, model.online_spec, 13)
    expected_weights = copy.deepcopy(finished.state_dict())
    expected_state = copy.deepcopy(finished.adaptive_state)
    assert len(finished.encoder.blocks[1].mlp.experts) == 3
    folder = tmp_path / "seed_13/gmm_dynamic"
    frame_log = pd.read_csv(folder / "video_frame_metrics.csv")
    expert_log = pd.read_csv(folder / "video_frame_experts.csv")
    assert frame_log.frame_id.tolist() == [row["frame_id"] for row in rows]
    assert frame_log.weights_step.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert frame_log.active_experts.tolist() == [2, 2, 2, 2, 3, 3, 3, 3]
    assert pd.read_csv(folder / "adaptive_events.csv").action.tolist() == ["split"]
    (folder / "checkpoint_last.pt").write_bytes(intermediate[0])
    resumed = ns["initialize_at_count"](13)["moe"]
    resumed.online_spec = template.online_spec
    resumed.adaptive_state = copy.deepcopy(template.adaptive_state)
    resumed.augment = torch.nn.Identity()
    actual = ns["train_model"](resumed, resumed.online_spec, 13)
    for key, value in expected_weights.items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    assert actual.adaptive_state == expected_state
    pd.testing.assert_frame_equal(pd.read_csv(folder / "video_frame_metrics.csv"), frame_log)
    pd.testing.assert_frame_equal(pd.read_csv(folder / "video_frame_experts.csv"), expert_log)


def test_video_notebook_schema_and_protocol() -> None:
    """The new notebook preserves original-frame chronology and playback while isolating all saved artifacts."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    assert notebook.metadata.cafl4ds_variant.student_architecture == "vit_base_patch16_224"
    assert notebook.metadata.cafl4ds_variant.training_source == "continuous driving videos"
    assert notebook.metadata.cafl4ds_variant.initialization == "mae_pretrained"
    original = json.loads(NOTEBOOK.with_name("moe_online_expert_creation_video_comparison.ipynb").read_text("utf-8"))
    original_cells = {cell["id"]: "".join(cell["source"]) for cell in original["cells"]}
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.execution_count is None and cell.outputs == []
        if cell.id in {"situation-stream", "illum-training", "driving-playback", "driving-behavior-plots"}:
            assert ast.dump(ast.parse(cell.source)) == ast.dump(ast.parse(original_cells[cell.id]))
    sources = "\n".join(cell.source for cell in notebook.cells)
    assert "outputs/moe-online-expert-creation-vit-b-mae-videos" in sources
    assert "outputs/moe-online-expert-creation-videos" not in sources
    assert '"warmup_frames": 32' in sources and "batch_size = 8" in sources
