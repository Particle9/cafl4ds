"""Pre-resized BDD100k cache builder and fast loader for Colab / local continual adaptation.

Decoding 70k 1280x720 JPEGs from Google Drive inside an RL loop is completely I/O-bound.
This module pre-resizes BDD100k images once on CPU into a compact archive (``images.tar`` of
224x224 JPEGs, ~1.2 GB for Drive upload) and/or a direct ``uint8`` tensor cache (``images.npy``)
paired with integer ``weather``, ``timeofday``, and ``scene`` label arrays (``labels.npz`` +
``metadata.json``).
"""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from PIL import Image

_UNKNOWN_ATTRS = frozenset({"undefined", "", None})


@dataclass(frozen=True)
class BDDAttributeCache:
    """In-memory pre-resized BDD100k images and orthogonal attribute axes.

    Attributes:
        images: ``uint8`` tensor of shape ``[N, 3, H, W]`` in ``[0, 255]``.
        weather: ``int64`` tensor of shape ``[N]``.
        timeofday: ``int64`` tensor of shape ``[N]``.
        scene: ``int64`` tensor of shape ``[N]``.
        weather_names: Mapping from integer weather id to string label.
        timeofday_names: Mapping from integer time-of-day id to string label.
        scene_names: Mapping from integer scene id to string label.
    """

    images: torch.Tensor
    weather: torch.Tensor
    timeofday: torch.Tensor
    scene: torch.Tensor
    weather_names: dict[int, str]
    timeofday_names: dict[int, str]
    scene_names: dict[int, str]

    def __len__(self) -> int:
        """Return number of cached images."""
        return int(self.images.shape[0])

    def get_labels(self, attr: str) -> tuple[torch.Tensor, dict[int, str]]:
        """Return ``(labels_tensor, id_to_name)`` for ``weather``, ``timeofday``, or ``scene``."""
        if attr == "weather":
            return self.weather, self.weather_names
        if attr == "timeofday":
            return self.timeofday, self.timeofday_names
        if attr == "scene":
            return self.scene, self.scene_names
        raise ValueError(f"Unknown attribute {attr!r}; expected 'weather', 'timeofday', or 'scene'.")


def _detect_bdd_paths(
    bdd_root: Path,
    split: str,
    images_dir: Path | None = None,
    labels_path: Path | None = None,
) -> tuple[Path, Path, bool]:
    """Locate BDD100k images and labels, auto-detecting legacy vs. per-image JSON layout."""
    img_dir = images_dir if images_dir is not None else bdd_root / "images" / "100k" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"BDD100k images directory not found: {img_dir}")

    if labels_path is not None:
        return img_dir, labels_path, labels_path.is_file()

    legacy_file = bdd_root / "labels" / f"bdd100k_labels_images_{split}.json"
    if legacy_file.is_file():
        return img_dir, legacy_file, True

    per_img_dir = bdd_root / "labels" / "100k" / split
    if per_img_dir.is_dir():
        return img_dir, per_img_dir, False

    raise FileNotFoundError(
        f"BDD100k labels not found under {bdd_root / 'labels'}. Checked {legacy_file} and {per_img_dir}."
    )


def _iter_bdd_records(labels_path: Path, legacy_labels: bool) -> Iterator[dict[str, Any]]:
    """Yield ``{name, attributes}`` records from either legacy JSON or per-image JSON files."""
    if legacy_labels:
        data = json.loads(labels_path.read_text(encoding="utf-8"))
        for rec in data:
            yield {"name": rec["name"], "attributes": rec.get("attributes", {})}
        return

    for label_file in sorted(labels_path.glob("*.json")):
        rec = json.loads(label_file.read_text(encoding="utf-8"))
        name = rec["name"]
        yield {
            "name": name if name.endswith(".jpg") else f"{name}.jpg",
            "attributes": rec.get("attributes", {}),
        }


def _resize_to_jpeg_bytes(args: tuple[Path, int, int]) -> bytes:
    """Open an image, resize to ``(img_size, img_size)`` RGB, and encode as JPEG bytes."""
    path, img_size, jpeg_quality = args
    with Image.open(path) as img:
        resized = img.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue()


def _resize_to_chw_uint8(args: tuple[Path, int]) -> np.ndarray:
    """Open an image, resize to ``(img_size, img_size)`` RGB, and return ``[3, H, W]`` uint8."""
    path, img_size = args
    with Image.open(path) as img:
        resized = img.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.uint8)  # [H, W, 3]
        return np.transpose(arr, (2, 0, 1))


def _collect_valid_records(
    img_dir: Path,
    lbl_path: Path,
    legacy: bool,
    max_images: int | None,
) -> list[tuple[Path, str, str, str]]:
    """Collect ``(image_path, weather, timeofday, scene)`` for all attribute-valid images."""
    valid: list[tuple[Path, str, str, str]] = []
    for rec in _iter_bdd_records(lbl_path, legacy_labels=legacy):
        attrs = rec["attributes"]
        weather, timeofday, scene = attrs.get("weather"), attrs.get("timeofday"), attrs.get("scene")
        if weather in _UNKNOWN_ATTRS or timeofday in _UNKNOWN_ATTRS or scene in _UNKNOWN_ATTRS:
            continue
        p = img_dir / rec["name"]
        if not p.is_file():
            continue
        valid.append((p, str(weather), str(timeofday), str(scene)))
        if max_images is not None and len(valid) >= max_images:
            break
    if not valid:
        raise ValueError(f"No attribute-valid BDD100k images found under {img_dir}")
    return valid


def _write_jpeg_tar(
    valid: list[tuple[Path, str, str, str]],
    tar_path: Path,
    img_size: int,
    jpeg_quality: int,
    num_workers: int,
) -> None:
    """Resize images in parallel and pack them into an uncompressed tar archive."""
    n = len(valid)
    tasks = [(p, img_size, jpeg_quality) for p, _, _, _ in valid]
    with (
        tarfile.open(tar_path, "w") as tf,
        ThreadPoolExecutor(max_workers=num_workers) as pool,
    ):
        for idx, jpg_bytes in enumerate(pool.map(_resize_to_jpeg_bytes, tasks)):
            info = tarfile.TarInfo(name=f"{idx:06d}.jpg")
            info.size = len(jpg_bytes)
            tf.addfile(info, io.BytesIO(jpg_bytes))
            if (idx + 1) % 10000 == 0 or idx + 1 == n:
                logger.info(f"  packed {idx + 1}/{n} JPEGs into {tar_path.name}")


def _write_uint8_npy(
    valid: list[tuple[Path, str, str, str]],
    npy_path: Path,
    img_size: int,
    num_workers: int,
) -> None:
    """Resize images in parallel and write a memory-mapped ``[N, 3, H, W]`` uint8 array."""
    n = len(valid)
    mmap = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.uint8, shape=(n, 3, img_size, img_size))
    tasks = [(p, img_size) for p, _, _, _ in valid]
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for idx, arr in enumerate(pool.map(_resize_to_chw_uint8, tasks)):
            mmap[idx] = arr
            if (idx + 1) % 10000 == 0 or idx + 1 == n:
                logger.info(f"  wrote {idx + 1}/{n} arrays into {npy_path.name}")
    mmap.flush()


def build_bdd_cache(
    bdd_root: str | Path,
    output_dir: str | Path,
    split: str = "train",
    img_size: int = 224,
    max_images: int | None = None,
    write_tar: bool = True,
    write_npy: bool = False,
    jpeg_quality: int = 92,
    num_workers: int = 8,
    images_dir: str | Path | None = None,
    labels_path: str | Path | None = None,
) -> Path:
    """Pre-resize BDD100k images on CPU and save a compact Colab-ready cache.

    Args:
        bdd_root: Root directory of the raw BDD100k dataset.
        output_dir: Destination directory for ``labels.npz``, ``metadata.json``, and
            ``images.tar`` (and/or ``images.npy``).
        split: Dataset split (``"train"`` or ``"val"``).
        img_size: Target square resolution (default ``224`` for ViT-Tiny/16).
        max_images: Optional cap on the number of attribute-valid images.
        write_tar: Write ``images.tar`` of resized JPEGs (~1.2 GB for 70k images; ideal for Drive).
        write_npy: Also write raw ``uint8`` ``images.npy`` (instant load, ~10.5 GB for 70k images).
        jpeg_quality: JPEG quality when ``write_tar=True``.
        num_workers: Thread pool size for parallel image resizing.
        images_dir: Optional override for the raw images directory.
        labels_path: Optional override for the labels JSON file or directory.

    Returns:
        Path to ``output_dir``.
    """
    if not write_tar and not write_npy:
        raise ValueError("At least one of write_tar or write_npy must be True.")

    img_dir, lbl_path, legacy = _detect_bdd_paths(
        Path(bdd_root),
        split=split,
        images_dir=Path(images_dir) if images_dir is not None else None,
        labels_path=Path(labels_path) if labels_path is not None else None,
    )
    valid = _collect_valid_records(img_dir, lbl_path, legacy=legacy, max_images=max_images)

    weather_vocab = {name: i for i, name in enumerate(sorted({w for _, w, _, _ in valid}))}
    tod_vocab = {name: i for i, name in enumerate(sorted({t for _, _, t, _ in valid}))}
    scene_vocab = {name: i for i, name in enumerate(sorted({s for _, _, _, s in valid}))}

    weather_arr = np.array([weather_vocab[w] for _, w, _, _ in valid], dtype=np.int64)
    tod_arr = np.array([tod_vocab[t] for _, _, t, _ in valid], dtype=np.int64)
    scene_arr = np.array([scene_vocab[s] for _, _, _, s in valid], dtype=np.int64)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(valid)
    logger.info(f"Building BDD100k {split} cache ({n} images @ {img_size}x{img_size}) -> {out}")

    if write_tar:
        _write_jpeg_tar(
            valid,
            out / "images.tar",
            img_size=img_size,
            jpeg_quality=jpeg_quality,
            num_workers=num_workers,
        )
    if write_npy:
        _write_uint8_npy(valid, out / "images.npy", img_size=img_size, num_workers=num_workers)

    np.savez(out / "labels.npz", weather=weather_arr, timeofday=tod_arr, scene=scene_arr)
    metadata = {
        "split": split,
        "num_images": n,
        "img_size": img_size,
        "weather_names": {str(v): k for k, v in weather_vocab.items()},
        "timeofday_names": {str(v): k for k, v in tod_vocab.items()},
        "scene_names": {str(v): k for k, v in scene_vocab.items()},
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(f"Finished BDD100k cache at {out}")
    return out


def load_bdd_cache(
    cache_dir: str | Path,
    max_images: int | None = None,
    mmap_npy: bool = True,
) -> BDDAttributeCache:
    """Load a pre-resized BDD100k cache into a ``uint8`` tensor (zero-copy mmap when ``images.npy`` exists).

    Prefers ``images.npy`` when present (instant load and low RAM via OS page cache when
    ``mmap_npy=True``), falling back to decoding ``images.tar`` of pre-resized JPEGs.
    """
    root = Path(cache_dir)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    labels = np.load(root / "labels.npz")
    n_total = int(meta["num_images"])
    n = min(n_total, max_images) if max_images is not None else n_total
    img_size = int(meta["img_size"])

    npy_path = root / "images.npy"
    tar_path = root / "images.tar"
    if npy_path.is_file():
        arr = np.load(npy_path, mmap_mode="r" if mmap_npy else None)[:n]
        images = torch.from_numpy(arr) if mmap_npy else torch.from_numpy(np.array(arr, copy=True))
    elif tar_path.is_file():
        buf = np.empty((n, 3, img_size, img_size), dtype=np.uint8)
        with tarfile.open(tar_path, "r") as tf:
            for idx, member in enumerate(tf):
                if idx >= n:
                    break
                f = tf.extractfile(member)
                assert f is not None  # noqa: S101
                with Image.open(f) as img:
                    buf[idx] = np.transpose(np.asarray(img.convert("RGB"), dtype=np.uint8), (2, 0, 1))
        images = torch.from_numpy(buf)
    else:
        raise FileNotFoundError(f"Neither images.npy nor images.tar found in {root}")

    return BDDAttributeCache(
        images=images,
        weather=torch.from_numpy(labels["weather"][:n].astype(np.int64)),
        timeofday=torch.from_numpy(labels["timeofday"][:n].astype(np.int64)),
        scene=torch.from_numpy(labels["scene"][:n].astype(np.int64)),
        weather_names={int(k): v for k, v in meta["weather_names"].items()},
        timeofday_names={int(k): v for k, v in meta["timeofday_names"].items()},
        scene_names={int(k): v for k, v in meta["scene_names"].items()},
    )


def make_synthetic_bdd_cache(
    num_images: int = 512,
    img_size: int = 32,
    seed: int = 0,
) -> BDDAttributeCache:
    """Create a synthetic attribute-carrying cache for fast unit tests and smoke runs.

    Encodes distinct spatial/color structure per ``weather``, ``timeofday``, and ``scene``
    so linear probes on frozen embeddings achieve above-chance accuracy.
    """
    gen = torch.Generator().manual_seed(seed)
    weather_names = {0: "clear", 1: "overcast", 2: "rainy"}
    timeofday_names = {0: "daytime", 1: "dawn/dusk", 2: "night"}
    scene_names = {0: "city street", 1: "highway", 2: "residential"}

    weather = torch.randint(0, len(weather_names), (num_images,), generator=gen)
    timeofday = torch.randint(0, len(timeofday_names), (num_images,), generator=gen)
    scene = torch.randint(0, len(scene_names), (num_images,), generator=gen)

    # Inject gentle orthogonal signals into different image channels/regions.
    imgs = torch.rand((num_images, 3, img_size, img_size), generator=gen) * 0.4 + 0.2
    half = img_size // 2
    imgs[:, 0, :half, :] += weather.float().view(-1, 1, 1) * 0.15
    imgs[:, 1, half:, :] += timeofday.float().view(-1, 1, 1) * 0.15
    imgs[:, 2, :, :half] += scene.float().view(-1, 1, 1) * 0.15
    imgs_u8 = (imgs.clamp(0.0, 1.0) * 255.0).to(torch.uint8)

    return BDDAttributeCache(
        images=imgs_u8,
        weather=weather,
        timeofday=timeofday,
        scene=scene,
        weather_names=weather_names,
        timeofday_names=timeofday_names,
        scene_names=scene_names,
    )
