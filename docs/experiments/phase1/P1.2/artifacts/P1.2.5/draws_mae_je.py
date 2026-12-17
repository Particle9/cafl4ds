"""MAE-init JE with the protections (arm mae_je): its fine-tune rungs re-read with 40 label draws (P1.2 audit, A3, C1).

Every checkpoint of the walk is re-read, and the IID ends are fine-tuned for the first time; the 9e-5 recipe's
counterpart is draws_9e-5.py.

Reads the re-read of run_p12audit_a3d.sh (outputs/p12audit/a3d): the walk's five seeds at every saved checkpoint
(walk_a: seeds 0-1, walk_b: seeds 2-4) and the five IID ends (iid). The floor is B5's 40-draw read from
run_p12audit_a3c.sh (a3c/p121_je_walk, entry b5): the same frozen MAE encoder read on the same pool. Draw d is seeded by
d, so the walk's and the floor's first three draws must repeat P1.2.5's G3 re-read (outputs/p125/ladder_ft/mae_je),
which this script checks, with the pools. Writes draws_mae_je.json beside this file: walk − floor at every checkpoint
and walk − IID at the end, on the fine-tune rungs at 3, 10 and 40 draws, each with its draw-aware 95% interval (images
within class, shared; seeds per arm; draws paired) and the bootstrap share at or below zero; and the drive's read by the
logic of P1.1.4's label (as in walk_iid_label.py), the frozen rungs from walk_iid_label.json and the fine-tune rungs at
40 draws. Run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.5/draws_mae_je.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

A3D = Path("outputs/p12audit/a3d")
FLOOR = Path("outputs/p12audit/a3c/p121_je_walk")
ORIG = Path("outputs/p125/ladder_ft/mae_je")
LABEL = Path(__file__).with_name("walk_iid_label.json")
TASKS = ["scene", "presence_cell:traffic light"]
FT = ["ft10", "ft100"]
FROZEN = ["knn", "linear"]
DRAWS = (3, 10, 40)
NB = 4000
CKPTS = ["t00100", "t00212", "t00423", "t00846", "t01269", "end"]
SEEDS = range(5)
IID = [f"iid_s{s}_end" for s in SEEDS]


def _walk_dir(seed: int) -> Path:
    return A3D / ("walk_a" if seed < 2 else "walk_b")


def _pool(d: Path) -> dict:
    p = np.load(d / "pool.npz")
    return {k: p[k] for k in p.files}


def _corr(d: Path, name: str, key: str) -> np.ndarray:
    """Per-image correctness ``[draws, images]``."""
    a = np.load(d / f"{name}.npz")[key].astype(np.float64)
    return a.reshape(-1, a.shape[-1])


def draw_aware(arm: np.ndarray, ref: np.ndarray, lab: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap Δs of ``arm`` minus ``ref`` (both ``[seeds, draws, images]``, same draws)."""
    d = arm.shape[1]
    classes = np.unique(lab)
    w = np.zeros((NB, lab.size))
    for c in classes:
        mem = np.flatnonzero(lab == c)
        w[:, mem] = rng.multinomial(mem.size, np.full(mem.size, 1 / mem.size), size=NB) / mem.size / classes.size
    draws = rng.integers(0, d, (NB, d))

    def resampled(x: np.ndarray) -> np.ndarray:
        s = x.shape[0]
        rec = np.einsum("bn,sdn->bsd", w, x)
        seeds = rng.integers(0, s, (NB, s))
        r = np.take_along_axis(rec, seeds[:, :, None].repeat(d, 2), 1)
        return np.take_along_axis(r, draws[:, None, :].repeat(s, 1), 2).mean((1, 2))

    return resampled(arm) - resampled(ref)


def _bal(x: np.ndarray, lab: np.ndarray) -> float:
    return float(np.mean([adaptation.balanced_accuracy(x[s].mean(0), lab) for s in range(x.shape[0])]))


def _contrast(arm: np.ndarray, ref: np.ndarray, lab: np.ndarray, rng: np.random.Generator) -> dict:
    out = {}
    for nd in DRAWS:
        a, r = arm[:, :nd], ref[:, :nd]
        deltas = draw_aware(a, r, lab, rng)
        out[str(nd)] = {
            "delta": round(_bal(a, lab) - _bal(r, lab), 4),
            "ci95": [round(float(q), 4) for q in np.quantile(deltas, [0.025, 0.975])],
            "p_no_gain": round(float(np.mean(deltas <= 0)), 4),
        }
    return out


def _checks() -> dict:
    """Same pools everywhere; the fine-tune rungs' first three draws repeat the original read (raises otherwise)."""
    dirs = [A3D / "walk_a", A3D / "walk_b", A3D / "iid", FLOOR, ORIG]
    pools = [_pool(d) for d in dirs]
    for d, p in zip(dirs[1:], pools[1:], strict=True):
        if set(p) != set(pools[0]) or not all(np.array_equal(p[k], pools[0][k]) for k in p):
            raise ValueError(f"{d} built a different pool from {dirs[0]}")
    pairs = [(FLOOR, "b5", "floor")] + [
        (_walk_dir(s), f"walk_s{s}_{c}", f"walk_s{s}_{c}") for s in SEEDS for c in CKPTS
    ]
    frozen_repeat = True
    for d, name, orig in pairs:
        a, b = np.load(d / f"{name}.npz"), np.load(ORIG / f"{orig}.npz")
        for task in TASKS:
            for rung in FT:
                key = f"{task}|{rung}"
                if a[key].shape[0] != 40 or not np.array_equal(a[key][:3], b[key]):
                    raise ValueError(f"{name} {key}: the first three draws do not repeat the original read")
            for rung in FROZEN:
                key = f"{task}|{rung}"
                if name != "b5":
                    frozen_repeat &= bool(np.array_equal(a[key], b[key]))
    return {
        "pools_equal": True,
        "ft_first_three_draws_repeat": True,
        "frozen_rungs_repeat_walk": frozen_repeat,
        "n_walk_reads": len(pairs) - 1,
    }


def main() -> None:  # noqa: C901
    """Check the re-read, then write the contrasts and the label read."""
    out: dict = {"checks": _checks(), "walk_minus_floor": {}, "walk_minus_iid": {}}
    pool = _pool(A3D / "walk_a")
    lab = {t: pool[f"labels|{t}"][pool[f"pos|{t}"]] for t in TASKS}
    rng = np.random.default_rng(0)
    for task in TASKS:
        for rung in FT:
            key = f"{task}|{rung}"
            floor = _corr(FLOOR, "b5", key)[None]
            iid = np.stack([_corr(A3D / "iid", n, key) for n in IID])
            for c in CKPTS:
                walk = np.stack([_corr(_walk_dir(s), f"walk_s{s}_{c}", key) for s in SEEDS])
                out["walk_minus_floor"].setdefault(c, {})[key] = _contrast(walk, floor, lab[task], rng)
                if c == "end":
                    out["walk_minus_iid"][key] = _contrast(walk, iid, lab[task], rng)
    frozen = json.loads(LABEL.read_text(encoding="utf-8"))["mae_init_je_protected"]
    reads = {}
    for task in TASKS:
        rungs = dict(frozen[task]["rungs"])
        for rung in FT:
            rungs[rung] = out["walk_minus_iid"][f"{task}|{rung}"]["40"]

        def drops(r: str, rungs: dict = rungs) -> bool:
            return rungs[r]["ci95"][1] < 0

        if drops("linear"):
            reads[task] = "degradation (linear)"
        elif drops("knn") and (drops("ft10") or drops("ft100")):
            reads[task] = "degradation (kNN with a fine-tune rung)"
        elif drops("knn"):
            reads[task] = "geometry"
        elif any(drops(r) and rungs[r]["delta"] <= -0.02 for r in FT):
            reads[task] = "quiet, trainability flag"
        else:
            reads[task] = "quiet"
    out["label_logic_40_draws"] = reads
    path = Path(__file__).with_name("draws_mae_je.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
