"""P1.2.4 A4: how new each dataset is to the ImageNet-pretrained MAE (cafl4ds.novelty), and which candidate is admitted.

Scores 2,000 images per dataset (drawn at seed 0), each in its source's geometry: BDD train frames (P1.2.1's IID drive's
source, from its decode cache), COCO and Places365 (A1's draws, from their caches), EPIC-KITCHENS-55 (one video per
kitchen, the videos fetch_novelty.py's ``sample`` mode downloads) and Caltech Camera Traps (the source's own 2,000-image
draw; ``python3 novelty.py cct-list`` writes the list for fetch_novelty.py to download). Applies A4's pre-registered rule
and writes novelty.json beside this file: per dataset the mean normalised reconstruction error (``nre``) with a 95%
bootstrap interval over images, the raw MAE error and the trivial predictor's. Run from the repo root on CPU:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.4/novelty.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from cafl4ds.data.offdomain import CaltechCameraTrapsSource, EPICKitchensSource
from cafl4ds.novelty import load_mae_with_decoder, novelty_scores

D = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data")
CACHE = "outputs/cache"
N, SEED, NB = 2000, 0, 4000
CONFIGS = Path("cafl4ds/configs/data")


def cct(n: int = N) -> CaltechCameraTrapsSource:
    return CaltechCameraTrapsSource(
        labels=str(D / "caltech_camera_traps/caltech_camera_traps.json.zip"),
        archive=str(D / "caltech_camera_traps/images"),
        n_images=n,
        exclude=["car"],
        crop_aspect=16 / 9,
        seed=SEED,
        cache_dir=CACHE,
    )


def epic_sample_videos() -> list[str]:
    sys.path.insert(0, str(D))
    from fetch_novelty import epic_sample  # the one-video-per-kitchen draw the sample fetch used

    return epic_sample()


def draw(images: torch.Tensor) -> torch.Tensor:
    idx = np.sort(np.random.default_rng(SEED).choice(images.shape[0], size=N, replace=False))
    return images[torch.from_numpy(idx)]


def sources() -> dict[str, torch.Tensor]:
    bdd = OmegaConf.load("outputs/p121/drive/je_iid/.hydra/config.yaml").data
    bdd.bdd_root, bdd.img_size, bdd.max_images, bdd.cache_dir = str(D / "bdd100k"), 224, None, CACHE
    out = {"bdd": draw(instantiate(bdd).load().images)}
    for name in ("coco", "places365"):
        cfg = OmegaConf.load(CONFIGS / f"{name}.yaml")
        cfg.img_size, cfg.cache_dir = 224, CACHE
        out[name] = draw(instantiate(cfg).load().images)
    epic = EPICKitchensSource(
        video_info=str(D / "epic_kitchens/EPIC_video_info.csv"),
        videos=epic_sample_videos(),
        archive=str(D / "epic_kitchens/rgb"),
        n_images=N,
        exclude=[],
        crop_aspect=16 / 9,
        seed=SEED,
        cache_dir=CACHE,
    )
    out["epic_kitchens"] = epic.load().images
    out["caltech_camera_traps"] = cct().load().images
    return out


def mean_ci(x: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(0)
    boots = x[rng.integers(0, x.size, (NB, x.size))].mean(1)
    return {"mean": round(float(x.mean()), 4), "lo": round(float(np.quantile(boots, 0.025)), 4),
            "hi": round(float(np.quantile(boots, 0.975)), 4)}


def main() -> None:
    if sys.argv[1:] == ["cct-list"]:
        (D / "caltech_camera_traps/draw.txt").write_text("\n".join(cct().selected()) + "\n", encoding="utf-8")
        return
    torch.set_num_threads(8)
    model = load_mae_with_decoder(str(D / "weights/mae_visualize_vit_base.pth"))
    out: dict = {"datasets": {}}
    for name, images in sources().items():
        s = novelty_scores(model, images)
        out["datasets"][name] = {k: mean_ci(v) for k, v in s.items()} | {"n_images": int(images.shape[0])}
        print(name, out["datasets"][name], flush=True)
    nre = {k: v["nre"]["mean"] for k, v in out["datasets"].items()}
    if nre["epic_kitchens"] >= nre["bdd"]:
        chosen, admitted = "epic_kitchens", True
    elif nre["caltech_camera_traps"] >= nre["bdd"]:
        chosen, admitted = "caltech_camera_traps", True
    else:
        chosen, admitted = max(("epic_kitchens", "caltech_camera_traps"), key=nre.get), False
    out["rule"] = {"chosen": chosen, "novelty_matched": admitted}
    path = Path(__file__).with_name("novelty.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(out["rule"])


if __name__ == "__main__":
    main()
