"""CPU script to pre-resize BDD100k into a compact Colab-ready cache.

Example (run locally on CPU before uploading to Google Drive):
    uv run python scripts/rl_prepare_bdd_cache.py \
        --bdd-root /Users/williammin/cafl4ds_datasets/BDD \
        --output-dir outputs/bdd100k_224_cache \
        --split train --img-size 224
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loguru import logger

from cafl4ds.rl.cache import build_bdd_cache


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Pre-resize BDD100k images into a fast Colab cache.")
    parser.add_argument(
        "--bdd-root",
        type=Path,
        default=Path("/Users/williammin/cafl4ds_datasets/BDD"),
        help="Root directory of the raw BDD100k dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/bdd100k_224_cache"),
        help="Output directory for images.tar, labels.npz, and metadata.json.",
    )
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap for quick tests.")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--write-npy",
        action="store_true",
        help="Also write uncompressed uint8 images.npy (fast local mmap, ~10.5 GB for 70k images).",
    )
    parser.add_argument(
        "--no-tar",
        action="store_true",
        help="Skip writing images.tar (requires --write-npy).",
    )
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional override for raw images dir.")
    parser.add_argument("--labels-path", type=Path, default=None, help="Optional override for labels JSON/dir.")
    return parser.parse_args()


def main() -> None:
    """Build the BDD100k cache and print a summary."""
    args = parse_args()
    out = build_bdd_cache(
        bdd_root=args.bdd_root,
        output_dir=args.output_dir,
        split=args.split,
        img_size=args.img_size,
        max_images=args.max_images,
        write_tar=not args.no_tar,
        write_npy=args.write_npy,
        jpeg_quality=args.jpeg_quality,
        num_workers=args.num_workers,
        images_dir=args.images_dir,
        labels_path=args.labels_path,
    )
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    logger.info(f"Cache metadata: {json.dumps(meta, indent=2)}")
    for artifact in ("images.tar", "images.npy", "labels.npz", "metadata.json"):
        p = out / artifact
        if p.is_file():
            size_mb = p.stat().st_size / (1024 * 1024)
            logger.info(f"  {artifact}: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
