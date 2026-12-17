"""P1.2.4 A4: a wider screen for a novelty control, scored on the yardstick novelty.py used (cafl4ds.novelty).

The two pre-registered candidates (EPIC-KITCHENS-55, Caltech Camera Traps) read below BDD on the yardstick (novelty.json).
This screen looks for a dataset at least as novel to the ImageNet-pretrained MAE as BDD, with no driving content. It
scores, on 2,000 images each, drawn at seed 0 and put in the source geometry (centre-crop to 16:9, then squash to 224 ×
224, as ``cafl4ds.data.offdomain._decode_one``):

* anchors on disk: Imagenette (an ImageNet subset, the sanity floor), EuroSAT (64 px Sentinel-2 tiles, upsampled) and
  DTD (textures); BDD train frames as a whole and COCO and Places365 (re-runs of novelty.py's draws, kept per image
  here), and BDD per time of day (the source's ``stratum``: daytime, dawn/dusk, night), to learn what makes BDD new;
* candidates fetched by ``fetch_novelty_screen.py`` (in the data share), each from the 2,000-image sample list that
  script writes as ``<dataset>/sample.txt``: five chosen to share BDD's capture (video, mounted cameras, night, water,
  infrared) without its content, and two industrial inspection sets (MVTec AD, VisA).

Per-image scores are cached under ``outputs/novelty_screen/`` so a dataset is scored once. Writes novelty_screen.json
beside this file: per dataset the mean normalised reconstruction error (``nre``) with a 95% bootstrap interval over
images, the raw MAE error and the trivial predictor's, plus the dataset's availability, content filter and licence.
Two diagnostics test whether the ratio is novelty or contrast: the mean brightness and near-grey share (channel spread
under 2/255: infrared, or very dark), and a *contrast-matched* ``nre`` — the dataset's mean ``nre`` in each decile of
BDD's trivial error, averaged with BDD's weights over the deciles the dataset covers (``coverage`` = their BDD mass).
Run from the repo root on CPU (``names`` limits the scoring to those datasets; the JSON lists every cached one):

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.4/novelty_screen.py [names ...]
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from cafl4ds.data.offdomain import _decode_one
from cafl4ds.novelty import load_mae_with_decoder, novelty_scores

D = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data")
CACHE = "outputs/cache"
SCORES = Path("outputs/novelty_screen")
N, SEED, NB = 2000, 0, 4000
ASPECT = 16 / 9


def draw_paths(pool: list[str], n: int = N) -> list[str]:
    """``n`` of the sorted ``pool`` drawn at ``SEED``, in sorted order (the off-domain sources' rule)."""
    pool = sorted(pool)
    idx = np.random.default_rng(SEED).choice(len(pool), size=n, replace=False)
    return [pool[i] for i in sorted(idx)]


def _decode_path(path: str) -> np.ndarray:
    return _decode_one(Path(path).read_bytes(), ASPECT, 224)


def decode(paths: list[str]) -> torch.Tensor:
    """The images at ``paths`` in the source geometry, uint8 ``[N, 3, 224, 224]``."""
    with ProcessPoolExecutor(8) as pool:
        return torch.from_numpy(np.stack(list(pool.map(_decode_path, paths, chunksize=32))))


def files(root: Path, suffixes: tuple[str, ...]) -> list[str]:
    return sorted(str(p) for p in root.rglob("*") if p.suffix.lower() in suffixes)


def sample_list(name: str) -> list[str]:
    """The 2,000 images fetch_novelty_screen.py drew for ``name`` (paths under ``<name>/images``)."""
    base = D / name
    rel = (base / "sample.txt").read_text(encoding="utf-8").splitlines()
    return [str(base / "images" / r) for r in rel]


# --- datasets: name -> (loader, metadata) ---------------------------------------------------------------------------


def imagenette() -> torch.Tensor:
    return decode(draw_paths(files(D / "imagenette/imagenette2-320/train", (".jpeg", ".jpg"))))


def eurosat() -> torch.Tensor:
    return decode(draw_paths(files(D / "eurosat/2750", (".jpg",))))


def dtd() -> torch.Tensor:
    return decode(draw_paths(files(D / "dtd/dtd/dtd/images", (".jpg",))))


_BDD: dict = {}


def _bdd():
    if not _BDD:
        cfg = OmegaConf.load("outputs/p121/drive/je_iid/.hydra/config.yaml").data
        cfg.bdd_root, cfg.img_size, cfg.max_images, cfg.cache_dir = str(D / "bdd100k"), 224, None, CACHE
        _BDD["data"] = instantiate(cfg).load()
    return _BDD["data"]


def bdd() -> torch.Tensor:
    images = _bdd().images
    idx = np.sort(np.random.default_rng(SEED).choice(images.shape[0], size=N, replace=False))
    return images[torch.from_numpy(idx)]


def bdd_stratum(name: str) -> Callable[[], torch.Tensor]:
    def load() -> torch.Tensor:
        data = _bdd()
        sid = {v: k for k, v in data.stratum_names.items()}[name]
        pool = torch.nonzero(data.stratum == sid).squeeze(1).numpy()
        idx = np.sort(np.random.default_rng(SEED).choice(pool.size, size=N, replace=False))
        return data.images[torch.from_numpy(pool[idx])]

    return load


def a1_control(name: str) -> Callable[[], torch.Tensor]:
    def load() -> torch.Tensor:
        cfg = OmegaConf.load(f"cafl4ds/configs/data/{name}.yaml")
        cfg.img_size, cfg.cache_dir = 224, CACHE
        images = instantiate(cfg).load().images
        idx = np.sort(np.random.default_rng(SEED).choice(images.shape[0], size=N, replace=False))
        return images[torch.from_numpy(idx)]

    return load


def candidate(name: str) -> Callable[[], torch.Tensor]:
    return lambda: decode(sample_list(name))


def bdd_count(name: str | None = None) -> int:
    data = _bdd()
    if name is None:
        return int(data.images.shape[0])
    sid = {v: k for k, v in data.stratum_names.items()}[name]
    return int((data.stratum == sid).sum())


DATASETS: dict[str, dict] = {
    "imagenette": {
        "load": imagenette,
        "n_available": 9469,
        "road": "ImageNet classes incl. garbage truck (no filter; an anchor)",
        "licence": "ImageNet terms (fast.ai subset), research use",
    },
    "eurosat": {
        "load": eurosat,
        "n_available": 27000,
        "road": "Highway class present (no filter; an anchor)",
        "licence": "MIT",
    },
    "dtd": {"load": dtd, "n_available": 5640, "road": "none (textures)", "licence": "research use only"},
    "coco": {"load": a1_control("coco"), "road": "A1's street filter", "licence": "CC BY 4.0 annotations, Flickr images"},
    "places365": {"load": a1_control("places365"), "road": "A1's category filter", "licence": "research use"},
    "bdd": {"load": bdd, "n_available": None, "road": "driving", "licence": "BDD100K licence, research use"},
    "bdd_daytime": {"load": bdd_stratum("daytime"), "stratum": "daytime"},
    "bdd_dawn_dusk": {"load": bdd_stratum("dawn/dusk"), "stratum": "dawn/dusk"},
    "bdd_night": {"load": bdd_stratum("night"), "stratum": "night"},
    "idsia_trails": {
        "load": candidate("idsia_trails"),
        "road": "no traffic; trails from alpine paths to unpaved forest roads (no labels to filter)",
        "licence": "CC BY 4.0",
        "capture": "head-mounted hiking video (GoPro / Bluefox, 3 per hiker), Swiss Alps",
    },
    "noaa_psnf": {
        "load": candidate("noaa_psnf"),
        "road": "none (underwater)",
        "licence": "CDLA-Permissive-1.0",
        "capture": "fixed underwater video at shellfish farms, Puget Sound",
    },
    "birdsai": {
        "load": candidate("birdsai"),
        "road": "none labelled (savanna; vehicles not annotated)",
        "licence": "CDLA-Permissive-1.0",
        "capture": "night thermal-infrared drone video, Southern Africa (real frames only)",
    },
    "fathomnet": {
        "load": candidate("fathomnet"),
        "road": "none (deep sea)",
        "licence": "per image: CC0-1.0 / CC-BY-4.0 / CC-BY-NC-ND-4.0",
        "capture": "ROV and drop-camera video frames, artificial light at depth",
    },
    "cct_night": {
        "load": candidate("cct_night"),
        "road": "car-labelled images excluded; some cameras face trails or roadsides",
        "licence": "CDLA-Permissive-1.0",
        "capture": "motion-triggered camera traps 21:00-04:59, mostly infrared",
    },
    "mvtec_ad": {
        "load": candidate("mvtec_ad"),
        "road": "none (industrial objects and textures)",
        "licence": "CC BY-NC-SA 4.0",
        "capture": "fixed-camera inspection close-ups, 15 categories, train + test images",
    },
    "visa": {
        "load": candidate("visa"),
        "road": "none (industrial objects)",
        "licence": "CC BY 4.0",
        "capture": "fixed-camera inspection close-ups, 12 categories, normal + anomaly images",
    },
}
CANDIDATES = ("idsia_trails", "noaa_psnf", "birdsai", "fathomnet", "cct_night", "mvtec_ad", "visa")
DRIVE = 56_000  # images one pass of A1's drive needs


def mean_ci(x: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(0)
    boots = x[rng.integers(0, x.size, (NB, x.size))].mean(1)
    return {"mean": round(float(x.mean()), 4), "lo": round(float(np.quantile(boots, 0.025)), 4),
            "hi": round(float(np.quantile(boots, 0.975)), 4)}


def score(names: list[str]) -> None:
    torch.set_num_threads(8)
    model = None
    SCORES.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = SCORES / f"{name}.npz"
        if path.is_file():
            continue
        images = DATASETS[name]["load"]()
        if model is None:
            model = load_mae_with_decoder(str(D / "weights/mae_visualize_vit_base.pth"))
        s = novelty_scores(model, images)
        px = images.float()
        s["brightness"] = px.mean((1, 2, 3)).numpy() / 255  # darkness and grey (infrared) frames, for the caveats
        s["grey"] = ((px - px.mean(1, keepdim=True)).abs().mean((1, 2, 3)) < 2).numpy().astype(float)
        if name.startswith("bdd"):  # the pool size, so the report need not reload BDD
            s["n_available"] = np.array(bdd_count(DATASETS[name].get("stratum")))
        np.savez(path, **s)
        print(name, {k: round(float(np.mean(v)), 4) for k, v in s.items()}, flush=True)


def availability(name: str) -> dict:
    """The eligible pool, the passes a matched drive would need, and its download (whole archive for tar-only sets)."""
    n = len((D / name / "pool.txt").read_text(encoding="utf-8").splitlines())
    mb = float(np.mean([Path(p).stat().st_size for p in sample_list(name)])) / 1e6
    archive = D / name / "archive"
    gb = archive.stat().st_size / 1e9 if archive.is_file() else mb * min(DRIVE, n) / 1e3
    return {
        "n_available": n,
        "passes_for_drive": round(DRIVE / n, 2),
        "sample_mb_per_image": round(mb, 3),
        "drive_download_gb": round(gb, 1),
    }


def contrast_matched(s: np.lib.npyio.NpzFile, ref: np.lib.npyio.NpzFile) -> dict[str, float]:
    """Mean ``nre`` per decile of the reference's trivial error, averaged with the reference's (equal) decile weights."""
    edges = np.quantile(ref["trivial"], np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    bins = np.digitize(s["trivial"], edges[1:-1])
    means = [s["nre"][bins == b].mean() for b in range(10) if (bins == b).sum() >= 20]
    return {"nre": round(float(np.mean(means)), 4) if means else float("nan"), "coverage": len(means) / 10}


def report() -> None:
    out: dict = {"n": N, "seed": SEED, "geometry": "centre-crop 16:9, squash to 224", "datasets": {}}
    ref = np.load(SCORES / "bdd.npz")
    for name, spec in DATASETS.items():
        path = SCORES / f"{name}.npz"
        if not path.is_file():
            continue
        s = np.load(path)
        meta = {k: v for k, v in spec.items() if k not in ("load", "stratum")}
        if "n_available" in s:
            meta["n_available"] = int(s["n_available"])
        if name in CANDIDATES:
            meta |= availability(name)
        row = {k: mean_ci(s[k]) for k in ("nre", "mse", "trivial")} | {"n_images": int(s["nre"].size)}
        row |= {k: round(float(s[k].mean()), 4) for k in ("brightness", "grey")}
        row["nre_contrast_matched"] = contrast_matched(s, ref)
        out["datasets"][name] = row | meta
    path = Path(__file__).with_name("novelty_screen.json")
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    score(sys.argv[1:] or list(DATASETS))
    report()


if __name__ == "__main__":
    main()
