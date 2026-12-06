"""Select real driving clips, preserve their chronology, and measure online expert behavior."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Generator, Sequence
from itertools import groupby, pairwise
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchvision.transforms import functional as TF

from cafl4ds.jsonio import dumps_valid
from cafl4ds.models.vit import patchify

REGIMES = ("daytime", "dawn/dusk", "night")
VIDEO_SUFFIXES = {".mov", ".mp4", ".avi", ".mkv"}
Record = dict[str, Any]


def file_sha256(path: Path) -> str:
    """Hash video content without loading the entire recording into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_videos(roots: Sequence[Path], attributes: dict[str, Record]) -> list[Record]:
    """Match actual local recordings to official clip attributes; ignore unlabeled files."""
    found: dict[str, Record] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            clip_id = path.stem
            attrs = attributes.get(clip_id)
            if attrs is None:
                continue
            if clip_id in found:
                continue
            found[clip_id] = {
                "path": str(path.resolve()),
                "clip_id": clip_id,
                "regime": attrs.get("timeofday", "undefined"),
                "scene": attrs.get("scene", "undefined"),
                "weather": attrs.get("weather", "undefined"),
                "split": attrs.get("split", "unrecorded"),
                "label_source": "official BDD keyframe attributes; weak clip-wide labels",
            }
    return list(found.values())


def select_video_sequence(
    candidates: list[Record],
    *,
    weather: str = "clear",
    preferred_scene: str | None = "highway",
    per_regime: int = 3,
    seed: int = 13,
) -> tuple[list[Record], list[Record]]:
    """Select matched weather/scene across all regimes, then order whole clips Day to Dusk to Night."""
    if isinstance(per_regime, bool) or not isinstance(per_regime, int) or per_regime < 1:
        raise ValueError("per_regime must be a positive integer.")
    eligible = [dict(row) for row in candidates if row.get("weather") == weather and row.get("regime") in REGIMES]
    if len({row["clip_id"] for row in eligible}) != len(eligible):
        raise ValueError("Duplicate clip IDs in video candidates.")
    scenes_by_regime = [{row["scene"] for row in eligible if row["regime"] == regime} for regime in REGIMES]
    common = set.intersection(*scenes_by_regime) - {"undefined", "unknown", ""}
    if preferred_scene is not None:
        if preferred_scene not in common:
            counts = {
                regime: sum(r["scene"] == preferred_scene and r["regime"] == regime for r in eligible)
                for regime in REGIMES
            }
            raise ValueError(
                f"Need at least one {weather}/{preferred_scene} video in every regime; available: {counts}"
            )
        scene = preferred_scene
    else:
        if not common:
            raise ValueError("No single scene has clear matching videos in all three regimes; add local video files.")
        scene = sorted(
            common,
            key=lambda name: (
                -min(sum(r["scene"] == name and r["regime"] == regime for r in eligible) for regime in REGIMES),
                name,
            ),
        )[0]
    selected: list[Record] = []
    audit: list[Record] = []
    for regime in REGIMES:
        matches = [row for row in eligible if row["regime"] == regime and row["scene"] == scene]
        matches.sort(key=lambda row: hashlib.sha256(f"{seed}|{row['clip_id']}".encode()).hexdigest())
        chosen = matches[:per_regime]
        audit.append(
            {
                "regime": regime,
                "weather": weather,
                "scene": scene,
                "available": len(matches),
                "requested": per_regime,
                "selected": len(chosen),
                "shortfall": max(0, per_regime - len(chosen)),
            }
        )
        for row in chosen:
            selected.append({**row, "video_order": len(selected)})
    return selected, audit


def decoded_frames(path: Path) -> Generator[tuple[int, float, np.ndarray, float], None, None]:
    """Decode sequentially, retaining original indices and timestamps and closing on early exit."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Cannot decode video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid source FPS: {path}")
        index, previous = 0, -1.0
        while True:
            success, bgr = capture.read()
            if not success:
                break
            reported = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            seconds = reported if math.isfinite(reported) and reported > previous else index / fps
            if seconds <= previous:
                raise ValueError(f"Nonmonotonic source timestamps: {path}, frame {index}")
            previous = seconds
            yield index, seconds, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), fps
            index += 1
        if index == 0:
            raise ValueError(f"No frames decoded from {path}")
    finally:
        capture.release()


def cache_video_frames(  # noqa: C901 - keep decoder, timestamp and atomic-cache lifecycles together.
    videos: list[Record],
    cache_root: Path,
    *,
    img_size: int,
    sample_every_seconds: float = 0.1,
    max_seconds_per_video: float | None = None,
) -> tuple[list[Record], list[Record], Record]:
    """Cache exact preprocessed float32 frames; future frames are decoded but never used to fit the student."""
    if not math.isfinite(sample_every_seconds) or sample_every_seconds < 0:
        raise ValueError("sample_every_seconds must be finite and nonnegative; zero keeps every frame.")
    if img_size < 1 or (
        max_seconds_per_video is not None and (not math.isfinite(max_seconds_per_video) or max_seconds_per_video <= 0)
    ):
        raise ValueError("Image size and optional video duration cap must be positive.")
    if not videos:
        raise ValueError("Select driving videos before extracting frames.")
    contract = {
        "version": "continuous-video-float32-v1",
        "img_size": img_size,
        "sample_every_seconds": sample_every_seconds,
        "max_seconds_per_video": max_seconds_per_video,
        "videos": [{**row, "source_sha256": file_sha256(Path(row["path"]))} for row in videos],
    }
    key = hashlib.sha256(dumps_valid(contract).encode()).hexdigest()[:20]
    directory = cache_root / key
    manifest = directory / "manifest.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["contract"] != contract or not all(Path(row["path"]).is_file() for row in saved["frames"]):
            raise ValueError("Video frame cache is incomplete or has a changed contract.")
        return saved["frames"], saved["videos"], {"key": key, "path": str(manifest), **contract}
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[Record] = []
    timeline: list[Record] = []
    stream_offset = 0.0
    for video in videos:
        start = len(rows)
        next_sample, last_seconds, last_fps = 0.0, -1.0, 0.0
        reader = decoded_frames(Path(video["path"]))
        try:
            for index, seconds, rgb, fps in reader:
                if max_seconds_per_video is not None and seconds >= max_seconds_per_video:
                    break
                last_seconds, last_fps = seconds, fps
                if seconds + 1e-9 < next_sample:
                    continue
                image = TF.resize(TF.to_tensor(rgb), [img_size, img_size], antialias=True)
                frame_path = directory / f"{video['clip_id']}_{index:08d}.npy"
                np.save(frame_path, image.numpy(), allow_pickle=False)
                rows.append(
                    {
                        **video,
                        "path": str(frame_path.resolve()),
                        "video_path": video["path"],
                        "frame_id": f"{video['clip_id']}:{index}",
                        "frame_index": index,
                        "timestamp_seconds": seconds,
                        "stream_seconds": stream_offset + seconds,
                        "source_fps": fps,
                    }
                )
                # Fixed sampling grid avoids accumulating frame-rounding drift over a long recording.
                if sample_every_seconds > 0:
                    next_sample = (math.floor((seconds + 1e-9) / sample_every_seconds) + 1) * sample_every_seconds
        finally:
            reader.close()
        if len(rows) == start:
            raise ValueError(f"No sampled frames from {video['path']}")
        duration = last_seconds + 1 / last_fps
        timeline.append(
            {
                **video,
                "start_stream_seconds": stream_offset,
                "end_stream_seconds": stream_offset + duration,
                "duration_seconds": duration,
                "sampled_frames": len(rows) - start,
                "first_frame_index": rows[start]["frame_index"],
                "last_frame_index": rows[-1]["frame_index"],
            }
        )
        stream_offset += duration
    saved = {"contract": contract, "frames": rows, "videos": timeline}
    temporary = manifest.with_suffix(".partial.json")
    temporary.write_text(dumps_valid(saved), encoding="utf-8")
    temporary.replace(manifest)
    return rows, timeline, {"key": key, "path": str(manifest), **contract}


def build_video_stream(rows: list[Record], size: int) -> tuple[list[Record], list[list[int]], list[Record]]:
    """Build batches within each recording, never crossing clip cuts or reordering its frames."""
    if size < 1 or not rows:
        raise ValueError("A nonempty video stream and positive batch size are required.")
    if len({row["frame_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source frames in the training stream.")
    regime_order = {name: i for i, name in enumerate(REGIMES)}
    ordered = sorted(rows, key=lambda row: (regime_order[row["regime"]], row["video_order"], row["frame_index"]))
    batches: list[list[int]] = []
    phases: list[Record] = []
    offset = 0
    for clip_id, iterator in groupby(ordered, key=lambda row: row["clip_id"]):
        members = list(iterator)
        first = members[0]
        if any(
            (r["regime"], r["scene"], r["weather"]) != (first["regime"], first["scene"], first["weather"])
            for r in members
        ):
            raise ValueError(f"Conflicting clip attributes: {clip_id}")
        if any(b["timestamp_seconds"] <= a["timestamp_seconds"] for a, b in pairwise(members)):
            raise ValueError(f"Frame times must increase strictly within {clip_id}")
        start = len(batches)
        for i in range(0, len(members), size):
            batches.append(list(range(offset + i, offset + min(i + size, len(members)))))
        phases.append(
            {
                "phase_id": len(phases),
                "regime": first["regime"],
                "location": first["scene"],
                "weather": first["weather"],
                "clip_id": clip_id,
                "phase_key": f"{first['regime']} | {first['scene']} | {clip_id}",
                "start_batch": start,
                "end_batch": len(batches),
                "images": len(members),
                "start_image": offset,
                "end_image": offset + len(members),
                "start_stream_seconds": first["stream_seconds"],
                "end_stream_seconds": members[-1]["stream_seconds"] + 1 / members[-1]["source_fps"],
            }
        )
        offset += len(members)
    return ordered, batches, phases


@torch.no_grad()  # type: ignore[misc]  # Torch has no stubs in the isolated mypy hook.
def prequential_video_rows(
    model: torch.nn.Module,
    images: torch.Tensor,
    rows: list[Record],
    spec: Record,
    seed: int,
    step: int,
    mask_noise: torch.Tensor,
    analysis_block: int,
    mask_ratio: float,
) -> tuple[list[Record], list[Record]]:
    """Observe each frame with pre-update weights, fixed masks and clean full-image routing."""
    was_training = model.training
    model.eval()
    try:
        result = model.encoder.forward_with_aux(
            images, mask_ratio=mask_ratio, mask_noise=mask_noise[None].expand(len(images), -1).to(images.device)
        )
        prediction = model.decoder(result.tokens, result.ids_restore)
        target = patchify(images, model.encoder.patch_size)
        error = (prediction - target).square().mean(-1)
        mse = (error * result.mask).sum(-1) / result.mask.sum(-1).clamp_min(1)
        probs = model.encoder.routing(images)[analysis_block][:, 1:].mean(1) if spec["kind"] == "moe" else None
        count = probs.shape[-1] if probs is not None else 0
        stable = list(getattr(model, "adaptive_state", {}).get("stable_ids", range(count)))
        metrics: list[Record] = []
        experts: list[Record] = []
        for i, row in enumerate(rows):
            common = {
                key: row[key]
                for key in [
                    "frame_id",
                    "clip_id",
                    "video_order",
                    "frame_index",
                    "timestamp_seconds",
                    "stream_seconds",
                    "regime",
                    "scene",
                    "weather",
                ]
            }
            common.update(arm=spec["name"], seed=seed, global_step=step, weights_step=step - 1)
            entropy = float(-(probs[i] * probs[i].clamp_min(1e-12).log()).sum()) if probs is not None else None
            metrics.append(
                {
                    **common,
                    "pre_update_masked_rgb_mse": float(mse[i]),
                    "active_experts": count,
                    "router_entropy_normalized": entropy / math.log(count)
                    if count > 1 and entropy is not None
                    else None,
                    "dominant_expert_id": stable[int(probs[i].argmax())] if probs is not None else None,
                    "mean_luminance": float(
                        (images[i] * images.new_tensor([0.2126, 0.7152, 0.0722])[:, None, None]).sum(0).mean()
                    ),
                }
            )
            if probs is not None:
                experts.extend(
                    {**common, "expert_id": expert_id, "router_mass": float(probs[i, j])}
                    for j, expert_id in enumerate(stable)
                )
        return metrics, experts
    finally:
        model.train(was_training)


def plot_video_behavior(run: Path, arm: str, seed: int, output: Path) -> list[Path]:
    """Plot actual pre-update observations against driving time, with explicit cuts and expert births."""
    folder = run / f"seed_{seed}" / arm
    metrics = pd.read_csv(folder / "video_frame_metrics.csv").sort_values("stream_seconds")
    timeline = pd.read_csv(run / "video_timeline.csv")
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, layout="constrained")
    times = metrics.stream_seconds.to_numpy()
    axes[0].plot(times, metrics.pre_update_masked_rgb_mse, color="#bbbbbb", lw=0.7, label="Each arriving frame")
    rolling = metrics.groupby("clip_id", sort=False).pre_update_masked_rgb_mse.transform(
        lambda values: values.rolling(10, min_periods=1).mean()
    )
    axes[0].plot(times, rolling, color="#d65a16", label="10-frame mean within each clip")
    axes[0].set_ylabel("Pre-update RGB MSE")
    axes[0].legend(loc="upper right")
    axes[1].plot(times, metrics.mean_luminance, color="#a98622", label="Input brightness")
    axes[1].plot(times, metrics.router_entropy_normalized, color="#4f78a0", label="Normalized routing entropy")
    axes[1].set_ylabel("Brightness / entropy")
    axes[1].legend(loc="upper right")
    axes[2].step(times, metrics.active_experts, where="post", color="#d65a16")
    axes[2].set_ylabel("Active experts")
    expert_path = folder / "video_frame_experts.csv"
    if expert_path.is_file():
        experts = pd.read_csv(expert_path)
        usage = experts.pivot(index="frame_id", columns="expert_id", values="router_mass")
        usage = usage.reindex(metrics.frame_id).fillna(0)
        axes[3].stackplot(
            times,
            usage.to_numpy().T,
            step="post",
            colors=[plt.get_cmap("tab20")(int(i) % 20) for i in usage.columns],
            labels=[f"Expert {i}" for i in usage.columns],
        )
        axes[3].legend(loc="upper right", ncol=4, fontsize=8)
    axes[3].set_ylabel("Routing mass")
    axes[3].set_ylim(0, 1)
    event_path = folder / "adaptive_events.csv"
    if event_path.is_file():
        events = pd.read_csv(event_path)
        for event in events.to_dict("records"):
            if event["action"] not in {"split", "birth"}:
                continue
            observed = metrics.loc[metrics.global_step.eq(event["global_step"])]
            if not observed.empty:
                time = observed.stream_seconds.max()
                for ax in axes:
                    ax.axvline(time, color="#c34a16", linestyle=":", alpha=0.8)
                axes[2].scatter([time], [event["after"]], marker="^", color="#c34a16", zorder=5)
    colors = {"daytime": "#f6e5ad", "dawn/dusk": "#e4c6df", "night": "#cbd9ed"}
    for row in timeline.to_dict("records"):
        for ax in axes:
            ax.axvspan(
                row["start_stream_seconds"],
                row["end_stream_seconds"],
                color=colors[row["regime"]],
                alpha=0.18,
                zorder=-2,
            )
            ax.axvline(row["start_stream_seconds"], color="gray", lw=0.7)
        axes[0].text(
            row["start_stream_seconds"],
            1.02,
            f"{row['regime']}\n{row['clip_id'][:8]}",
            transform=axes[0].get_xaxis_transform(),
            fontsize=8,
        )
    axes[-1].set_xlabel("Concatenated driving time (seconds); vertical boundaries are cuts between separate recordings")
    fig.suptitle(f"{arm}, seed {seed}: model behavior before learning each arriving batch", fontweight="bold")
    target = output / f"{arm}_seed_{seed}_driving_behavior.png"
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [target]


def verify_video_sources(run: Path, frames: pd.DataFrame) -> None:
    """Check original recording content before attaching historical measurements to playback."""
    protocol_path = run / "protocol.json"
    if not protocol_path.is_file():
        return
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))["protocol"]
    expected_hashes = {row["clip_id"]: row["source_sha256"] for row in protocol["video_training"]["videos"]}
    for source in frames[["clip_id", "video_path"]].drop_duplicates().to_dict("records"):
        clip_id = source["clip_id"]
        if clip_id in expected_hashes and file_sha256(Path(source["video_path"])) != expected_hashes[clip_id]:
            raise ValueError(f"Source video changed since training: {clip_id}")


def render_video_behavior(run: Path, arm: str, seed: int, output: Path, playback_fps: float = 10) -> Path:
    """Render original driving frames with the measurements saved before their training update."""
    if not math.isfinite(playback_fps) or playback_fps <= 0:
        raise ValueError("playback_fps must be positive.")
    folder = run / f"seed_{seed}" / arm
    metrics = pd.read_csv(folder / "video_frame_metrics.csv").set_index("frame_id")
    frames = pd.read_csv(run / "train.csv")
    frames = frames.loc[frames.frame_id.isin(metrics.index)].sort_values(["video_order", "frame_index"])
    if frames.empty:
        raise ValueError("No measured driving frames are available to render.")
    expert_path = folder / "video_frame_experts.csv"
    experts = pd.read_csv(expert_path) if expert_path.is_file() else pd.DataFrame(columns=["frame_id"])
    by_frame = dict(tuple(experts.groupby("frame_id")))
    verify_video_sources(run, frames)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (960, 544),
        fps=playback_fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    written = 0
    try:
        for _clip_id, group in frames.groupby("clip_id", sort=False):
            lookup = {int(row["frame_index"]): row for row in group.to_dict("records")}
            source_path = Path(group.iloc[0].video_path)
            reader = decoded_frames(source_path)
            try:
                for index, _seconds, rgb, _fps in reader:
                    if index not in lookup:
                        continue
                    row = lookup[index]
                    measured = metrics.loc[row["frame_id"]]
                    canvas = np.full((544, 960, 3), 22, dtype=np.uint8)
                    view = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (640, 360))
                    canvas[80:440, :640] = view
                    text = [
                        f"{row['regime']} | {row['weather']} | {row['scene']}",
                        f"Clip: {row['clip_id']} | original time {row['timestamp_seconds']:.2f}s",
                        f"{arm} | seed {seed} | weights after update {int(measured.weights_step)}",
                        f"PRE-UPDATE RGB MSE: {measured.pre_update_masked_rgb_mse:.5f}",
                        f"Experts: {int(measured.active_experts)} | stream {row['stream_seconds']:.1f}s",
                    ]
                    for y, line in zip([25, 55, 470, 498, 525], text, strict=True):
                        cv2.putText(
                            canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA
                        )
                    cv2.putText(
                        canvas,
                        "Mean expert routing",
                        (660, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (230, 230, 230),
                        1,
                        cv2.LINE_AA,
                    )
                    for j, expert in enumerate(by_frame.get(row["frame_id"], pd.DataFrame()).to_dict("records")):
                        y = 100 + j * 30
                        color = (int((expert["expert_id"] * 63 + 80) % 200 + 40), 160, 220)
                        cv2.putText(
                            canvas,
                            f"E{expert['expert_id']}",
                            (660, y + 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (230, 230, 230),
                            1,
                        )
                        cv2.rectangle(canvas, (700, y), (700 + int(230 * expert["router_mass"]), y + 18), color, -1)
                    writer.send(np.ascontiguousarray(canvas[..., ::-1]).tobytes())
                    written += 1
                    if index == max(lookup):
                        break
            finally:
                reader.close()
    finally:
        writer.close()
    if written != len(frames):
        raise ValueError(f"Rendered {written} frames, expected {len(frames)}; source video changed or decoding failed.")
    return output
