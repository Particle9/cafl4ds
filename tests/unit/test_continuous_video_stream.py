"""Verify temporal video training, pre-update measurements and exact checkpoint replay."""

import ast
import copy
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.optimize import linear_sum_assignment

from cafl4ds.models.vit import MoEViTEncoder
from cafl4ds.ssl.factory import build_mae
from scripts import continuous_video_stream as video

from . import test_moe_router_dino_notebook as base_tests
from . import test_moe_router_online_clustering_notebook as online_tests

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_online_expert_creation_video_comparison.ipynb"


def frame_rows() -> list[dict[str, Any]]:
    """Provide two adjacent frames per original recording, including repeated same-regime clips."""
    rows = []
    for order, regime in enumerate(["daytime", "daytime", "dawn/dusk", "night"]):
        for index in range(2):
            rows.append(
                {
                    "clip_id": f"clip{order}",
                    "frame_id": f"clip{order}:{index}",
                    "video_order": order,
                    "frame_index": index,
                    "timestamp_seconds": index / 10,
                    "stream_seconds": order + index / 10,
                    "regime": regime,
                    "scene": "highway",
                    "weather": "clear",
                    "source_fps": 10,
                    "path": str(order * 2 + index),
                }
            )
    return rows


@pytest.fixture
def namespace(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Load actual notebook definitions without accessing the BDD corpus or downloading a teacher."""
    monkeypatch.setattr(base_tests, "NOTEBOOK", NOTEBOOK)
    ns: dict[str, Any] = base_tests.dino_notebook.__wrapped__()  # type: ignore[attr-defined]  # Pytest runtime wrapper.
    ns.update(
        build_video_stream=video.build_video_stream,
        prequential_video_rows=video.prequential_video_rows,
        linear_sum_assignment=linear_sum_assignment,
        novelty_quantile=0.95,
        cluster_seed=13,
    )
    return ns


def test_weather_matching_and_deterministic_regime_order() -> None:
    """Hold weather and scene fixed, disclose shortages, and never silently substitute snowy footage."""
    candidates = [
        {"clip_id": f"{regime}{i}", "regime": regime, "scene": scene, "weather": weather}
        for regime in video.REGIMES
        for i, (scene, weather) in enumerate([("highway", "clear"), ("city street", "clear"), ("highway", "snowy")])
    ]
    selected, audit = video.select_video_sequence(candidates, per_regime=3)
    assert [row["regime"] for row in selected] == list(video.REGIMES)
    assert all(row["weather"] == "clear" and row["scene"] == "highway" for row in selected)
    assert [row["shortfall"] for row in audit] == [2, 2, 2]
    assert video.select_video_sequence(list(reversed(candidates)), per_regime=3) == (selected, audit)
    with pytest.raises(ValueError, match="every regime"):
        video.select_video_sequence([r for r in candidates if r["regime"] != "night"])
    with pytest.raises(ValueError, match="Duplicate clip"):
        video.select_video_sequence([*candidates, candidates[0]])


def test_frame_order_clip_boundaries_and_first_exposure(namespace: dict[str, Any]) -> None:
    """Chronology is numerical, batches cannot cross cuts, and a second Day clip is not a new regime."""
    rows = frame_rows()
    ordered, batches, phases = video.build_video_stream(list(reversed(rows)), 3)
    assert ordered == rows and batches == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert all(len({ordered[i]["clip_id"] for i in batch}) == 1 for batch in batches)
    namespace.update(stream_phases=phases, steps_per_epoch=4)
    contexts = [namespace["situation_context"](i) for i in range(4)]
    assert [row["new_regime_at_entry"] for row in contexts] == [True, False, True, True]
    assert [row["new_combination_at_entry"] for row in contexts] == [True, False, True, True]
    assert all(row["new_video_at_entry"] for row in contexts)
    with pytest.raises(ValueError, match="Duplicate source"):
        video.build_video_stream([*rows, rows[0]], 3)
    changed = copy.deepcopy(rows)
    changed[1]["timestamp_seconds"] = 0
    with pytest.raises(ValueError, match="increase strictly"):
        video.build_video_stream(changed, 3)


def test_still_probes_exclude_whole_training_video_clips(namespace: dict[str, Any], tmp_path: Path) -> None:
    """Exclude every still from a training video, including when the video came from official validation."""
    ns = namespace
    selected_ids = {row["clip_id"] for row in frame_rows()}
    rows = [
        {"clip_id": f"{scene}-{regime}-{i}", "split": "val", "scene": scene, "regime": regime, "weather": "clear"}
        for scene in ["highway", "city street"]
        for regime in video.REGIMES
        for i in range(4)
    ]
    rows.extend(
        {"clip_id": clip, "split": "val", "scene": "highway", "regime": "daytime", "weather": "clear"}
        for clip in selected_ids
    )
    rows.extend(
        [
            {"clip_id": "unused-train", "split": "train", "scene": "highway", "regime": "daytime", "weather": "clear"},
            {"clip_id": "snow", "split": "val", "scene": "highway", "regime": "daytime", "weather": "snowy"},
        ]
    )
    ns.update(
        split_hashlib=hashlib,
        split_math=math,
        split_defaultdict=defaultdict,
        train_fraction=0.8,
        support_fraction=0.1,
        test_fraction=0.1,
        split_mode="official",
        split_seed=13,
        split_stratify_by=("scene", "regime"),
        support_per_scene=None,
        query_per_scene_regime=None,
        dataset_root=tmp_path,
        video_weather="clear",
        reserved_video_ids=lambda: set(),
        read_bdd_stills=lambda _root: rows,
    )
    parts, scenes, _contract = ns["build_notebook_splits"](selected_ids)
    assert len(scenes) == 2
    ids = {name: {row["clip_id"] for row in values} for name, values in parts.items()}
    assert not any(selected_ids & value for value in ids.values())
    assert not ids["support"] & ids["query"]
    assert all(row["weather"] == "clear" for values in parts.values() for row in values)


def write_recording(path: Path) -> None:
    """Create a decodable clip with a known monotonically changing image and original capture rate."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for index in range(21):
        writer.write(np.full((48, 64, 3), index * 10, dtype=np.uint8))
    writer.release()


def test_real_decoder_and_exact_float_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read actual video bytes in capture order; resampling retains source indices and cache reuse never decodes."""
    recording = tmp_path / "day.avi"
    write_recording(recording)
    attrs = {"day": {"timeofday": "daytime", "weather": "clear", "scene": "highway", "split": "train"}}
    candidates = video.discover_videos([tmp_path], attrs)
    assert len(candidates) == 1 and candidates[0]["split"] == "train"
    selected = [{**candidates[0], "video_order": 0}]
    rows, timeline, contract = video.cache_video_frames(
        selected, tmp_path / "cache", img_size=32, sample_every_seconds=0.2
    )
    assert [row["frame_index"] for row in rows] == list(range(0, 21, 2))
    np.testing.assert_allclose([row["timestamp_seconds"] for row in rows], np.arange(0, 2.1, 0.2))
    assert timeline[0]["duration_seconds"] == pytest.approx(2.1)
    images = [np.load(row["path"], allow_pickle=False) for row in rows]
    assert all(image.dtype == np.float32 and image.shape == (3, 32, 32) for image in images)
    assert all(right.mean() > left.mean() for left, right in zip(images[:-1], images[1:], strict=True))

    def unexpected_decode(_path: Path) -> Any:  # noqa: ANN401 - fail before creating a reader.
        pytest.fail("A valid frame cache should not decode the recording again")

    monkeypatch.setattr(video, "decoded_frames", unexpected_decode)
    assert video.cache_video_frames(selected, tmp_path / "cache", img_size=32, sample_every_seconds=0.2) == (
        rows,
        timeline,
        contract,
    )
    Path(rows[0]["path"]).unlink()
    with pytest.raises(ValueError, match="incomplete"):
        video.cache_video_frames(selected, tmp_path / "cache", img_size=32, sample_every_seconds=0.2)


def test_prequential_measurements_are_read_only() -> None:
    """Clean routing and fixed-mask error describe pre-update weights without altering modes, RNG or parameters."""
    model = build_mae(
        MoEViTEncoder(
            img_size=32,
            patch_size=8,
            embed_dim=24,
            depth=2,
            num_heads=3,
            moe_blocks=(1,),
            num_experts=2,
            top_k=2,
            router_noise_std=1,
        ),
        norm_pix_loss=False,
    )
    model.train()
    model.adaptive_state = {"stable_ids": [0, 7]}
    images = torch.rand(2, 3, 32, 32)
    masks = torch.rand(16)
    before = copy.deepcopy(model.state_dict())
    rng = torch.random.get_rng_state()
    metrics, experts = video.prequential_video_rows(
        model,
        images,
        frame_rows()[:2],
        {"kind": "moe", "name": "gmm_dynamic"},
        13,
        3,
        masks,
        1,
        0.75,
    )
    assert model.training and all(p.grad is None for p in model.parameters())
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    assert [row["weights_step"] for row in metrics] == [2, 2]
    assert all(np.isfinite(row["pre_update_masked_rgb_mse"]) for row in metrics)
    assert {row["expert_id"] for row in experts} == {0, 7}
    np.testing.assert_allclose(pd.DataFrame(experts).groupby("frame_id").router_mass.sum(), 1)
    assert video.prequential_video_rows(
        model,
        images,
        frame_rows()[:2],
        {"kind": "moe", "name": "gmm_dynamic"},
        13,
        3,
        masks,
        1,
        0.75,
    ) == (metrics, experts)


def test_actual_video_training_and_checkpoint_resume(namespace: dict[str, Any], tmp_path: Path) -> None:
    """Execute the notebook's training loop and recover identical weights and prequential CSVs after interruption."""
    ns = namespace
    model = online_tests.method_model(ns, "gmm_dynamic")
    teacher = base_tests.RecordingTeacher().eval().requires_grad_(False)
    original_forward = teacher.forward_features
    teacher.forward_features = lambda images: {key: value * 0.01 for key, value in original_forward(images).items()}
    rows, batches, phases = video.build_video_stream(frame_rows(), 2)
    images = [torch.rand(2, 3, 16, 16) for _ in batches]
    ns.update(
        dino_teacher=teacher,
        dino_projection=model.adaptive_state["projection"],
        run_dir=tmp_path,
        device=torch.device("cpu"),
        protocol_hash="continuous-video-test",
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
        mask_ratio=0.5,
        records={"train": rows},
        stream_batches=batches,
        stream_phases=phases,
        fixed_masks=torch.rand(1, 4),
        perf_counter=perf_counter,
        write_status=lambda **_kwargs: None,
        loader=lambda *_args: [(image, None, None) for image in images],
        evaluate_checkpoint=lambda *_args: None,
    )
    intermediate: list[bytes] = []
    original_replace = ns["atomic_replace"]

    def record_checkpoint(source: Path, target: Path) -> None:
        original_replace(source, target)
        if target.name == "checkpoint_last.pt" and not intermediate:
            intermediate.append(target.read_bytes())

    ns["atomic_replace"] = record_checkpoint
    finished = ns["train_model"](model, model.online_spec, 13)
    expected = copy.deepcopy(finished.state_dict())
    folder = tmp_path / "seed_13/gmm_dynamic"
    frame_log = pd.read_csv(folder / "video_frame_metrics.csv")
    expert_log = pd.read_csv(folder / "video_frame_experts.csv")
    assert frame_log.frame_id.tolist() == [row["frame_id"] for row in rows]
    assert frame_log.weights_step.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    (folder / "checkpoint_last.pt").write_bytes(intermediate[0])
    resumed = online_tests.method_model(ns, "gmm_dynamic")
    actual = ns["train_model"](resumed, resumed.online_spec, 13)
    for key, value in expected.items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    pd.testing.assert_frame_equal(pd.read_csv(folder / "video_frame_metrics.csv"), frame_log)
    pd.testing.assert_frame_equal(pd.read_csv(folder / "video_frame_experts.csv"), expert_log)


def test_h264_playback_and_time_plots_use_recorded_observations(tmp_path: Path) -> None:
    """Render an actual video with saved model statistics, requiring no model or teacher at report time."""
    recording = tmp_path / "clip0.avi"
    write_recording(recording)
    rows = [{**row, "video_path": str(recording)} for row in frame_rows()[:2]]
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(
        [{"clip_id": "clip0", "regime": "daytime", "start_stream_seconds": 0, "end_stream_seconds": 0.2}]
    ).to_csv(tmp_path / "video_timeline.csv", index=False)
    folder = tmp_path / "seed_13/gmm_dynamic"
    folder.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                **row,
                "global_step": 1,
                "weights_step": 0,
                "active_experts": 2,
                "pre_update_masked_rgb_mse": 0.2,
                "router_entropy_normalized": 0.8,
                "mean_luminance": 0.4,
            }
            for row in rows
        ]
    ).to_csv(folder / "video_frame_metrics.csv", index=False)
    pd.DataFrame([{**row, "expert_id": expert, "router_mass": 0.5} for row in rows for expert in [0, 7]]).to_csv(
        folder / "video_frame_experts.csv",
        index=False,
    )
    target = video.render_video_behavior(tmp_path, "gmm_dynamic", 13, tmp_path / "playback.mp4")
    capture = cv2.VideoCapture(str(target))
    assert capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    assert capture.read()[0]
    capture.release()
    assert video.plot_video_behavior(tmp_path, "gmm_dynamic", 13, tmp_path / "plots")[0].stat().st_size > 1000
    (tmp_path / "protocol.json").write_text(
        json.dumps(
            {
                "protocol": {
                    "video_training": {
                        "videos": [
                            {"clip_id": "clip0", "source_sha256": "0" * 64},
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Source video changed"):
        video.render_video_behavior(tmp_path, "gmm_dynamic", 13, tmp_path / "changed.mp4")
    assert not (tmp_path / "changed.mp4").exists()


def test_notebook_is_valid_and_keeps_source_separate() -> None:
    """Validate the full notebook schema and output isolation, including otherwise unexecuted reporting cells."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    # Executed notebooks remain valid research artifacts; do not require discarding the user's saved results.
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    assert notebook.metadata.cafl4ds_variant.training_source == "continuous driving videos"
    sources = "\n".join(cell.source for cell in notebook.cells)
    assert '"outputs/moe-online-expert-creation"' not in sources
    assert '"warmup_clips"' not in sources
    assert json.loads(NOTEBOOK.read_text(encoding="utf-8"))["nbformat"] == 4
