"""P1.2.5's gain against layer-chosen floors, with each layer chosen on val by cross-fit instead of the selection set.

layer_floors.py chose every readout layer on the train-side selection set (P1.2.5's 450 + 450 for P1.2.5's arms).
P1.2.4's review (its layers.py) showed that this choice is too noisy: it flipped task-level conclusions. This script re-reads layer_floors.py's arms and floors
with the layers chosen on val, the way P1.2.4's floor_layers_val.py does for P1.2.4's recipes. Descriptive: the
pre-registered verdicts stand as run.

- ``arms``: each adapted arm's five walk ends minus its frozen start (and minus any extra floor listed for it), per task
  and frozen rung. The start is the arm's own per-block val read of it (``floor`` or ``b5``); an extra floor is the P1.2
  audit's per-block val read (outputs/p12audit/b1/val/<floor>). Reads per cell: ``output`` (both at the output);
  ``as_reported_selection`` and ``as_reported_val_best`` (the arm at its output, the floor at its selection-chosen and
  its val-best layer: layer_floors.py's linear table); ``as_reported_arm_layer`` (both at their selection-chosen layers:
  layer_floors.py's kNN read); ``output_vs_floor_crossfit`` (the arm at its output, the floor cross-fit);
  ``crossfit`` (both sides' layers by cross-fit, the main read); ``both_val_best`` (each side at its in-sample val-best
  layer); and ``arm_crossfit_vs_floor_val_best`` (the arm out of sample against the floor's upper bound: the
  conservative read). Seed x image bootstrap, with the seed-level t-test and the number of seeds above the floor beside
  it.
- ``best_floor``: each arm against the best of the four frozen floors (B5, DINO, DINO's released student, the
  supervised ViT-B), per task and rung. ``as_reported``: the floor with the highest val read at its selection-chosen
  layer, the arm at its selection-chosen layer (layer_floors.py's). ``crossfit``: the floor with the highest cross-fit
  read, both sides cross-fit. ``conservative``: the floor with the highest val-best read, at that layer, against the
  arm cross-fit.
- ``floors``: each frozen floor at its output, its selection-chosen layer, cross-fit and its val-best layer; the spread
  of the four (and of the top three) on each read, and B5 minus DINO under each rule (image bootstrap).

Cross-fit as in P1.2.4's layers.py: the val query images split in two halves within class (seed 0); each side's layer is
chosen on one half (an adapted arm's by the mean over its seeds) and scored on the other, then the halves swap.

The arm list is a parameter (``--arms``, default every registered arm). An arm whose per-block val read is absent is
skipped; one without a selection-set read skips the as-reported rows.

Checks: every read shares the audit's val pool (the full pool, not just ``query_index``); each arm's per-block output
read repeats its as-run ladder (walk ends and start, image by image); the as-reported reads repeat layer_floors.json
(layers, Δ and interval); the floor reads repeat P1.2.4's floor_layers_val.json. Recorded, not
enforced: how many images' correctness differs between an arm's own read of its start and the audit's read of the same
frozen encoder. Writes layer_floors_val.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.5/layer_floors_val.py [--arms NAME ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "P1.2.4"))
from layers import LAYERS, NB, RUNGS, TASKS, WALK, O, crossfit, halves, name, pick, rows, vs_floor  # noqa: E402

from cafl4ds import adaptation  # noqa: E402

torch.set_num_threads(8)
A = O / "p12audit/b1"
B1_VAL, B1_SEL = A / "val", A / "sel"
FLOORS = ["b5", "dino", "student", "sup"]
# name: (val per-block read, selection-set per-block read, the start's audit floor, extra floors from the audit's reads)
ARMS: dict[str, tuple[Path, Path, str, tuple[str, ...]]] = {
    "mae_init_je_p121": (O / "p122/blocks/je", B1_SEL / "p121_je", "b5", ()),
    "mae_init_je_protected_p125": (B1_VAL / "mae_je", B1_SEL / "mae_je", "b5", ()),
    "dino_init_simsiam_3e-5": (B1_VAL / "dino_simsiam", B1_SEL / "dino_simsiam", "dino", ()),
    "dino_init_simsiam_9e-5_claim": (B1_VAL / "dino_simsiam_p9e-5", B1_SEL / "dino_simsiam_p9e-5", "dino", ()),
    "dino_init_dino": (B1_VAL / "dino_dino", B1_SEL / "dino_dino", "dino", ("student",)),
    "mae_init_mae_p121": (B1_VAL / "p121_mae", B1_SEL / "p121_mae", "b5", ()),
    "dino_init_simsiam_unprotected": (B1_VAL / "dino_simsiam_np", B1_SEL / "dino_simsiam_np", "dino", ()),
    "mae_init_je_unprotected": (B1_VAL / "mae_je_np", B1_SEL / "mae_je_np", "b5", ()),
}
START = ("floor", "b5", "dino")  # how an arm's own read names its frozen start
REPORTED = HERE / "layer_floors.json"
P124 = HERE.parent / "P1.2.4/floor_layers_val.json"
LADDER = {  # each arm's as-run ladder, whose output reads the per-block read must repeat
    "mae_init_je_p121": O / "p121/ladder/je",
    "mae_init_je_protected_p125": O / "p125/ladder/mae_je",
    "dino_init_simsiam_3e-5": O / "p125/ladder/dino_simsiam",
    "dino_init_simsiam_9e-5_claim": O / "p125/ladder/dino_simsiam_p9e-5",
    "dino_init_dino": O / "p125/ladder/dino_dino",
    "mae_init_mae_p121": O / "p121/ladder/mae",
    "dino_init_simsiam_unprotected": O / "p125/ladder/dino_simsiam_np",
    "mae_init_je_unprotected": O / "p125/ladder/mae_je_np",
}


def start_name(d: Path) -> str:
    return next(n for n in START if (d / f"{n}.npz").exists())


def sel_choice(d: Path, names: list[str], key: str) -> str:
    """The layer with the highest selection-set read (mean over ``names``), as layer_floors.py chose it."""
    enc = json.loads((d / "summary.json").read_text())["encoders"]
    by = {L: float(np.mean([enc[n]["bacc"][key + L]["pooled"] for n in names])) for L in LAYERS}
    return max(by, key=by.get)


def same_full_pool(a: Path, b: Path) -> None:
    pa, pb = np.load(a / "pool.npz"), np.load(b / "pool.npz")
    if set(pa.files) != set(pb.files) or not all(np.array_equal(pa[k], pb[k]) for k in pa.files):
        raise ValueError(f"{a} and {b} read different pools")


def vs(arm: np.ndarray, ref: np.ndarray, lab: np.ndarray) -> dict:
    """``vs_floor``, with the number of seeds above the floor."""
    above = sum(adaptation.balanced_accuracy(a, lab) > adaptation.balanced_accuracy(ref, lab) for a in arm)
    return vs_floor(arm, ref, lab) | {"seeds_above": int(above)}


class Floor:
    """One frozen floor's read of a task and rung: its rows at each rule's layer, and the layers chosen."""

    def __init__(self, val: Path, sel: Path | None, n: str, key: str, lab: np.ndarray, h: np.ndarray) -> None:
        every = np.ones(lab.size, dtype=bool)
        self.output = rows(val, [n], key)[0]
        self.val_best_layer = pick(val, [n], key, lab, every)
        self.val_best = rows(val, [n], key + self.val_best_layer)[0]
        cf, self.crossfit_layers = crossfit(val, [n], key, lab, h)
        self.crossfit = cf[0]
        self.selection_layer = sel_choice(sel, [n], key) if sel is not None else None
        self.selection = rows(val, [n], key + self.selection_layer)[0] if self.selection_layer is not None else None

    def layers(self) -> dict:
        return {
            "floor_selection": None if self.selection_layer is None else name(self.selection_layer),
            "floor_val_best": name(self.val_best_layer),
            "floor_crossfit_layers": self.crossfit_layers,
        }


def floors(pool) -> tuple[dict, dict]:
    """The four frozen floors per task and rung, and their ``Floor`` reads for the best-floor contrasts."""
    out: dict = {}
    reads: dict = {}
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        h = halves(lab)
        for rung in RUNGS:
            key = f"{task}|{rung}"
            fl = {f: Floor(B1_VAL / f, B1_SEL / f, f, key, lab, h) for f in FLOORS}
            reads[key] = fl
            per = {
                f: {
                    "selection_layer": name(x.selection_layer),
                    "crossfit_layers": x.crossfit_layers,
                    "val_best_layer": name(x.val_best_layer),
                }
                | {r: round(adaptation.balanced_accuracy(getattr(x, r), lab), 4) for r in ("output", "selection", "crossfit", "val_best")}
                for f, x in fl.items()
            }
            cell: dict = {"floors": per}
            for r in ("output", "selection", "crossfit", "val_best"):
                acc = sorted((adaptation.balanced_accuracy(getattr(fl[f], r), lab) for f in FLOORS), reverse=True)
                b = adaptation.bootstrap_delta(getattr(fl["b5"], r)[None], getattr(fl["dino"], r), lab, n_boot=NB)
                cell[r] = {
                    "spread_all_four": round(float(acc[0] - acc[-1]), 4),
                    "spread_top_three": round(float(acc[0] - acc[2]), 4),
                    "b5_minus_dino": {k: round(float(b[k]), 4) for k in ("delta", "lo", "hi")},
                }
            out[f"{t}|{rung}"] = cell
    return out, reads


def best_of(fl: dict, rule: str, lab: np.ndarray) -> str:
    return max(FLOORS, key=lambda f: adaptation.balanced_accuracy(getattr(fl[f], rule), lab))


def arm_reads(arm: str, pool, floor_reads: dict) -> tuple[dict, dict]:
    vd, sd, audit, extra = ARMS[arm]
    sel = sd if (sd / "summary.json").exists() else None
    start = start_name(vd)
    out: dict = {"start": start, "selection_read": sel is not None}
    differ: dict = {}
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        h, every = halves(lab), np.ones(lab.size, dtype=bool)
        for rung in RUNGS:
            key = f"{task}|{rung}"
            la_val = pick(vd, WALK, key, lab, every)
            arm_cf, arm_l = crossfit(vd, WALK, key, lab, h)
            arm_out = rows(vd, WALK, key)
            la_sel = sel_choice(sel, WALK, key) if sel is not None else None
            arm_sel = rows(vd, WALK, key + la_sel) if la_sel is not None else None
            cells: dict = {}
            sides = {start: Floor(vd, sel, start, key, lab, h)} | {f: Floor(B1_VAL / f, B1_SEL / f, f, key, lab, h) for f in extra}
            for f, fl in sides.items():
                row = {"arm_val_best": name(la_val), "arm_crossfit_layers": arm_l, "arm_selection": None if la_sel is None else name(la_sel)}
                row |= fl.layers()
                row["output"] = vs(arm_out, fl.output, lab)
                if arm_sel is not None:
                    row["as_reported_selection"] = vs(arm_out, fl.selection, lab)
                    row["as_reported_arm_layer"] = vs(arm_sel, fl.selection, lab)
                row["as_reported_val_best"] = vs(arm_out, fl.val_best, lab)
                row["output_vs_floor_crossfit"] = vs(arm_out, fl.crossfit, lab)
                row["crossfit"] = vs(arm_cf, fl.crossfit, lab)
                row["both_val_best"] = vs(rows(vd, WALK, key + la_val), fl.val_best, lab)
                row["arm_crossfit_vs_floor_val_best"] = vs(arm_cf, fl.val_best, lab)
                cells[f] = row
            fr = floor_reads[key]
            best: dict = {}
            if arm_sel is not None:
                bf = max(FLOORS, key=lambda f: adaptation.balanced_accuracy(fr[f].selection, lab))
                best["as_reported"] = {"floor": f"{bf}@{name(fr[bf].selection_layer)}"} | vs(arm_sel, fr[bf].selection, lab)
            bf = best_of(fr, "crossfit", lab)
            best["crossfit"] = {"floor": f"{bf}@{'/'.join(fr[bf].crossfit_layers)}"} | vs(arm_cf, fr[bf].crossfit, lab)
            bf = best_of(fr, "val_best", lab)
            best["conservative"] = {"floor": f"{bf}@{name(fr[bf].val_best_layer)}"} | vs(arm_cf, fr[bf].val_best, lab)
            cells["best_floor"] = best
            out[f"{t}|{rung}"] = cells
            d = {name(L): int((rows(vd, [start], key + L)[0] != rows(B1_VAL / audit, [audit], key + L)[0]).sum()) for L in LAYERS}
            differ[f"{t}|{rung}"] = {"audit_floor": audit} | {k: v for k, v in d.items() if v}
    return out, differ


def check_reported(arm: str, cells: dict) -> list[str]:
    """The as-reported reads against layer_floors.json (its four arms only)."""
    rep = json.loads(REPORTED.read_text(encoding="utf-8"))["arms"].get(arm)
    if rep is None:
        return []
    bad = []
    pairs = {
        "output_vs_start_output": "output",
        "output_vs_start_selection_layer": "as_reported_selection",
        "output_vs_start_val_best_layer": "as_reported_val_best",
        "arm_layer_vs_start_selection_layer": "as_reported_arm_layer",
    }
    for key, r in rep.items():
        c = cells[key]
        mine = c[cells["start"]]
        lay = {"arm_layer": mine["arm_selection"], "start_layer_selection": mine["floor_selection"], "start_layer_val_best": mine["floor_val_best"]}
        bad += [f"{arm} {key} {k}: reported {r[k]}, recomputed {v}" for k, v in lay.items() if r[k] != v]
        for theirs, ours in pairs.items():
            if any(abs(r[theirs][q] - mine[ours][q]) > 1e-4 for q in ("delta", "lo", "hi")):
                bad.append(f"{arm} {key} {theirs}: reported {r[theirs]}, recomputed {mine[ours]}")
        if "best_floor" in r:
            b = c["best_floor"]["as_reported"]
            if r["best_floor"] != b["floor"] or any(abs(r["arm_layer_vs_best_floor"][q] - b[q]) > 1e-4 for q in ("delta", "lo", "hi")):
                bad.append(f"{arm} {key} best_floor: reported {r['best_floor']} {r['arm_layer_vs_best_floor']}, recomputed {b}")
    return bad


def check_floors(mine: dict) -> list[str]:
    """The floor reads against P1.2.4's floor_layers_val.json."""
    theirs = json.loads(P124.read_text(encoding="utf-8"))["floors"]
    bad = []
    for key, cell in theirs.items():
        for f, v in cell["floors"].items():
            m = mine[key]["floors"][f]
            bad += [f"floors {key} {f} {k}: P1.2.4 {v[k]}, here {m[k]}" for k in m if v.get(k) != m[k]]
        for r in ("output", "selection", "crossfit", "val_best"):
            if cell[r] != mine[key][r]:
                bad.append(f"floors {key} {r}: P1.2.4 {cell[r]}, here {mine[key][r]}")
    return bad


def check_ladder(arm: str) -> dict:
    """The per-block read's output against the arm's ladder (walk ends and start): images differing, and Δ bacc.

    A ladder may read more tasks than the per-block read; the pool entries the two share must agree.
    """
    vd, ld = ARMS[arm][0], LADDER[arm]
    pa, pb = np.load(vd / "pool.npz"), np.load(ld / "pool.npz")
    if not set(pa.files) <= set(pb.files) or not all(np.array_equal(pa[k], pb[k]) for k in pa.files):
        raise ValueError(f"{vd} and {ld} read different pools")
    out: dict = {}
    for task in TASKS.values():
        lab = pa[f"labels|{task}"][pa[f"pos|{task}"]]
        for rung in RUNGS:
            key = f"{task}|{rung}"
            for n in (*WALK, start_name(vd)):
                m = start_name(ld) if n not in WALK else n
                a, b = rows(vd, [n], key)[0], rows(ld, [m], key)[0]
                d = int((a != b).sum())
                if d:
                    gap = adaptation.balanced_accuracy(a, lab) - adaptation.balanced_accuracy(b, lab)
                    out[f"{key}|{n}"] = {"images": d, "bacc_gap": round(float(gap), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    args = ap.parse_args()
    present = [a for a in args.arms if (ARMS[a][0] / "summary.json").exists()]
    skipped = [a for a in args.arms if a not in present]
    ref = B1_VAL / "b5"
    for d in [*(B1_VAL / f for f in FLOORS), *(ARMS[a][0] for a in present)]:
        same_full_pool(ref, d)
    pool = np.load(ref / "pool.npz")
    out: dict = {"checks": {"same_pool_everywhere": True, "arms_read": present, "arms_skipped_no_read": skipped}}
    out["floors"], floor_reads = floors(pool)
    mismatches = check_floors(out["floors"])
    out["arms"], differ = {}, {}
    for a in present:
        out["arms"][a], differ[a] = arm_reads(a, pool, floor_reads)
        mismatches += check_reported(a, out["arms"][a])
    ladder = {a: check_ladder(a) for a in present}
    out["checks"]["output_repeats_ladder"] = {a: not v for a, v in ladder.items()}
    out["checks"]["output_vs_ladder_differences"] = {a: v for a, v in ladder.items() if v}
    out["checks"] |= {"repeats_earlier_json": not mismatches, "mismatches": mismatches, "images_differing_start_vs_audit_floor": differ}
    path = HERE / "layer_floors_val.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    print("checks:", {k: v for k, v in out["checks"].items() if k != "images_differing_start_vs_audit_floor"})
    print("start reads differing from the audit's floor read (images):", json.dumps(differ))
    pt = lambda r: f"{100 * r['delta']:+.1f} ({100 * r['lo']:+.1f},{100 * r['hi']:+.1f})"  # noqa: E731
    for a, by_key in out["arms"].items():
        for key, cells in by_key.items():
            if not isinstance(cells, dict):
                continue
            for f, r in cells.items():
                if f == "best_floor":
                    print(f"  {a} {key} BEST", {w: f"{b['floor']} {pt(b)}" for w, b in r.items()})
                    continue
                reads = [w for w in ("output", "as_reported_selection", "as_reported_val_best", "as_reported_arm_layer", "output_vs_floor_crossfit", "crossfit", "both_val_best", "arm_crossfit_vs_floor_val_best") if w in r]
                print(f"{a} {key} vs {f}:", {w: pt(r[w]) for w in reads})
                print("    layers arm sel/val/cf", r["arm_selection"], r["arm_val_best"], r["arm_crossfit_layers"], "floor sel/val/cf", r["floor_selection"], r["floor_val_best"], r["floor_crossfit_layers"], "seeds>", r["crossfit"]["seeds_above"], "p_seed", r["crossfit"]["p_seed_level"])
    for key, cell in out["floors"].items():
        print("floors", key, {f: (v["output"], v["selection"], v["crossfit"], v["val_best"], v["crossfit_layers"]) for f, v in cell["floors"].items()})
        print("    b5-dino", {r: cell[r]["b5_minus_dino"]["delta"] for r in ("output", "selection", "crossfit", "val_best")})


if __name__ == "__main__":
    main()
