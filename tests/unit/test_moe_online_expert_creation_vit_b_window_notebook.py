"""Verify bounded local replay, exposure accounting and exact mid-window checkpoint continuation."""

import ast
import copy
import json
from itertools import groupby
from pathlib import Path
from time import perf_counter
from typing import Any

import nbformat
import pandas as pd
import pytest
import torch

from cafl4ds.models.vit import TinyViTEncoder
from cafl4ds.ssl.factory import build_mae

from . import test_moe_router_dino_notebook as base_tests
from . import test_moe_router_online_clustering_notebook as online_tests
from . import test_online_expert_creation as creation_tests

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_online_expert_creation_vit_b_window_comparison.ipynb"


@pytest.fixture
def window_namespace(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Load real notebook functions with a small offline teacher and no dataset or weight downloads."""
    monkeypatch.setattr(creation_tests, "NOTEBOOK", NOTEBOOK)
    return creation_tests.creation_namespace.__wrapped__(monkeypatch)


def prepare_schedule(ns: dict[str, Any], epochs: int = 2) -> list[dict]:
    """Use unequal situations and windows to exercise partial batches and the final short window."""
    rows = [
        {"clip_id": f"{i:02d}", "path": str(i), "regime": regime, "scene": "highway"}
        for i, regime in enumerate(["daytime"] * 5 + ["night"] * 2)
    ]
    ns.update(batch_size=2, groupby=groupby, epochs=epochs)
    ordered, batches, phases = ns["build_situation_stream"](rows, ["daytime", "night"], ["highway"], 2)
    batches, phases, windows, schedule = ns["build_window_schedule"](batches, phases, 3, epochs)
    ns.update(
        stream_batches=batches,
        stream_phases=phases,
        stream_windows=windows,
        stream_update_schedule=schedule,
        steps_per_stream=len(batches),
        total_updates=len(batches),
    )
    return ordered


def test_local_epochs_finish_before_advancing_and_preserve_exposure(window_namespace: dict[str, Any]) -> None:
    """Expected visits prove no old-window replay or future-window access and correct short-batch accounting."""
    ns = window_namespace
    rows = prepare_schedule(ns)
    assert ns["stream_batches"] == [[0, 1], [2], [0, 1], [2], [3, 4], [3, 4], [5, 6], [5, 6]]
    assert [w["images"] for w in ns["stream_windows"]] == [3, 2, 2]
    assert [p["end_batch"] for p in ns["stream_phases"]] == [6, 8]
    assert [p["unique_images_seen"] for p in ns["stream_update_schedule"]] == [2, 3, 3, 3, 5, 5, 7, 7]
    assert [ns["situation_context"](i)["first_exposure_now"] for i in range(8)] == [
        True,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
    ]
    assert [ns["situation_context"](i)["last_batch_of_phase"] for i in range(8)] == [
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        True,
    ]
    panel = ns["build_training_evaluation_panel"](rows, ns["stream_batches"], {"highway"}, None, 13)
    assert len(panel) == 7
    assert {r["clip_id"]: r["first_seen_step"] for r in panel} == {
        "00": 1,
        "01": 1,
        "02": 2,
        "03": 5,
        "04": 5,
        "05": 7,
        "06": 7,
    }
    ns["training_evaluation_panel"] = panel
    assert [r["clip_id"] for r in ns["seen_training_evaluation_rows"](4)] == ["00", "01", "02"]
    assert len(ns["seen_training_evaluation_rows"](6)) == 5
    with pytest.raises(ValueError, match="outside the window schedule"):
        ns["situation_context"](8)


@pytest.mark.parametrize("size,epochs", [(0, 2), (True, 2), (3, 0), (3, 1.5)])
def test_invalid_window_settings(window_namespace: dict[str, Any], size: int, epochs: int) -> None:
    """Reject settings that would silently skip data or produce ambiguous local-epoch counts."""
    with pytest.raises(ValueError, match="positive integer"):
        window_namespace["build_window_schedule"]([], [], size, epochs)


@pytest.mark.parametrize("algorithm", ["gmm_dynamic", "gmm_fixed", "dense"])
@pytest.mark.parametrize("window_interval", [1, 5, None])
def test_real_training_and_mid_window_resume(
    window_namespace: dict[str, Any], tmp_path: Path, algorithm: str, window_interval: int | None
) -> None:
    """Train actual gradients over local repeats and compare resumed weights and adaptive state exactly."""
    ns = window_namespace
    model = online_tests.method_model(ns, "gmm_dynamic" if algorithm == "dense" else algorithm)
    if algorithm == "dense":
        model = build_mae(
            TinyViTEncoder(img_size=16, patch_size=8, embed_dim=8, depth=2, num_heads=2),
            mask_ratio=0.5,
            decoder_dim=8,
            decoder_depth=1,
            decoder_heads=2,
        )
        model.augment = torch.nn.Identity()
        spec = {"name": "dense", "kind": "dense", "mode": "none", "distance": None, "guidance_weight": 0.0}
    else:
        spec = model.online_spec
        if algorithm == "gmm_dynamic":
            model.adaptive_state["settings"].update(
                structure_start=2,
                structure_interval=2,
                cooldown_steps=1,
                patience=1,
                split_trace=0.0,
                split_mass=0.0,
                allow_pruning=False,
            )
    rows = prepare_schedule(ns)
    teacher = base_tests.RecordingTeacher().eval().requires_grad_(False)
    original_forward = teacher.forward_features
    teacher.forward_features = lambda images: {key: value * 0.01 for key, value in original_forward(images).items()}
    images = torch.rand(len(rows), 3, 16, 16)
    evaluations = []
    ns.update(
        dino_teacher=teacher,
        dino_projection=getattr(model, "adaptive_state", {}).get("projection"),
        run_dir=tmp_path,
        device=torch.device("cpu"),
        protocol_hash="window-test",
        learning_rate=1e-3,
        weight_decay=1e-4,
        gradient_clip=1.0,
        gradient_every_steps=100,
        training_log_every_steps=1,
        checkpoint_every_steps=1,
        checkpoint_every_windows=window_interval,
        evaluate_every_steps=100,
        evaluate_every_windows=window_interval,
        balance_weight=0.01,
        analysis_block=1,
        records={"train": rows},
        perf_counter=perf_counter,
        write_status=lambda **_kwargs: None,
        loader=lambda *_args: [(images[indices], None, None) for indices in ns["stream_batches"]],
        evaluate_checkpoint=lambda _model, _spec, _seed, step: evaluations.append(step),
    )
    intermediate = []
    checkpoint_steps = []
    original_replace = ns["atomic_replace"]

    def record_checkpoint(source: Path, target: Path) -> None:
        original_replace(source, target)
        if target.name == "checkpoint_last.pt":
            saved = torch.load(target, weights_only=True)
            checkpoint_steps.append(saved["global_step"])
            if saved["global_step"] == 3:  # Middle of the first window's second epoch.
                intermediate.append(target.read_bytes())

    ns["atomic_replace"] = record_checkpoint
    finished = ns["train_model"](model, spec, 13)
    expected_weights = copy.deepcopy(finished.state_dict())
    expected_state = copy.deepcopy(getattr(finished, "adaptive_state", None))
    assert evaluations == ([4, 6, 8] if window_interval == 1 else [6, 8])
    assert checkpoint_steps == list(range(1, 9))  # Regular step saves remain active with any window cadence.
    folder = tmp_path / "seed_13" / spec["name"]
    saved = torch.load(folder / "checkpoint_last.pt", weights_only=True)
    assert saved["global_step"] == 8 and saved["images_seen"] == 14 and saved["unique_images_seen"] == 7
    assert saved["window_position"]["window_id"] == 2 and saved["window_position"]["window_epoch"] == 2
    (folder / "checkpoint_last.pt").write_bytes(intermediate[0])
    if algorithm == "gmm_dynamic":
        assert pd.read_csv(folder / "adaptive_events.csv").action.tolist() == ["split"]
    resumed = copy.deepcopy(model) if algorithm == "dense" else online_tests.method_model(ns, algorithm)
    evaluations.clear()
    ns.update(evaluate_every_windows=None, checkpoint_every_windows=None)
    actual = ns["train_model"](resumed, spec, 13)
    for key, value in expected_weights.items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    assert getattr(actual, "adaptive_state", None) == expected_state
    assert evaluations == [6, 8]  # Changing monitoring on resume retains exact phase/final points.
    policies = pd.read_csv(folder / "monitoring_policy_changes.csv")
    assert policies.global_step.tolist() == [0, 3]
    assert pd.isna(policies.iloc[-1].evaluate_every_windows)
    diagnostics = pd.read_csv(folder / "stream_diagnostics.csv")
    assert diagnostics.global_step.tolist() == list(range(1, 9))
    assert diagnostics.window_epoch.tolist() == [1, 1, 2, 2, 1, 2, 1, 2]


def test_notebook_schema_and_code_are_valid() -> None:
    """Validate notebook code and schema while preserving the user's executed research outputs."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    nbformat.validate(nbformat.from_dict(notebook))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
