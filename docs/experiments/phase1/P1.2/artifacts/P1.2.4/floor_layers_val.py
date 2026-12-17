"""P1.2.4's remaining best-layer floor reads, with each layer chosen on val instead of the selection set.

layers.py showed that P1.2.1's 150 + 150 selection set chooses readout layers too noisily, and re-ran the gate against B5
and the attribution with val-chosen layers. This script does the same for the best-layer reads that still rest on the
selection set: the floor tests against the strong frozen floors (from floor_test_confirm_layers.py and
floor_test_p121.py, which take each floor's layer from P1.2.5's layer_floors.json), and the claim that the frozen floors
converge at their best layers. Descriptive: the pre-registered verdicts stand as run.

- ``floor_test``: each recipe's five walk ends minus DINO and minus the supervised ViT-B (and minus B5), per task and
  frozen rung. The protected recipe is P1.2.4's confirmation (per-block val read, outputs/p124/review/blocks/val/confirm);
  the unprotected recipe is P1.2.1's (P1.2.2's per-block val read, outputs/p122/blocks/je). Each floor's per-block val
  read is the P1.2 audit's (outputs/p12audit/b1/val/<floor>). Six reads per cell: ``output`` (both at the output);
  ``as_reported_selection`` and ``as_reported_val_best`` (the arm at its output, the floor at its selection-chosen and
  its val-best layer, as floor_test_confirm_layers.json and floor_test_p121.json report); ``crossfit`` (both sides'
  layers by cross-fit on val, the main read); ``both_val_best`` (each side at its in-sample val-best layer); and
  ``arm_crossfit_vs_floor_val_best`` (the arm out of sample against the floor's upper bound: the conservative read of
  "does adaptation beat the frozen floor at its best layer"). Seed x image bootstrap, with the seed-level t-test and
  the number of seeds above the floor beside it.
- The per-block reads mean-pool every encoder's tokens. For DINO that is its output readout too; the supervised ViT-B's
  own readout is its class token, which P1.2.4's A2 floor read (outputs/p124/floors/sup) and the per-block read never
  sees. So the supervised rows add the arm, at its output and cross-fit, against that class-token read
  (``output_vs_sup_cls``, ``arm_crossfit_vs_sup_cls``).
- ``floors``: each frozen floor (B5, DINO, DINO's released student, the supervised ViT-B) per task and rung, at its
  output, its selection-chosen layer, cross-fit on val and its val-best layer (and the supervised ViT-B's class token);
  the spread of the four (and of the top three) on each read, and B5 minus DINO under each rule (image bootstrap).

Cross-fit as in layers.py: the val query images split in two halves within class (seed 0); each side's layer is chosen
on one half (an adapted arm's by the mean over its seeds) and scored on the other, then the halves swap.

Checks: every read shares the confirmation ladder's pool (the full pool, not just ``query_index``); each per-block read's
output repeats its ladder (the confirmation's, P1.2.1's); the as-reported reads repeat floor_test_confirm_layers.json and
floor_test_p121.json. Recorded, not enforced: how many images' correctness differs between two reads of the same frozen
encoder (B5 in P1.2.2's and the audit's per-block reads; DINO and the supervised ViT-B at the output in the audit's
per-block read and P1.2.4's A2 floor read). Writes floor_layers_val.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.4/floor_layers_val.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from layers import (  # noqa: E402
    CONF_VAL,
    CONFIRM,
    LAYERS,
    NB,
    RUNGS,
    TASKS,
    WALK,
    O,
    crossfit,
    halves,
    name,
    pick,
    rows,
    vs_floor,
)

from cafl4ds import adaptation  # noqa: E402

torch.set_num_threads(8)
HERE = Path(__file__).parent
B1_VAL, B1_SEL = O / "p12audit/b1/val", O / "p12audit/b1/sel"
P121_VAL, P121_LADDER = O / "p122/blocks/je", O / "p121/ladder/je"
ARMS = {"protected": (CONF_VAL, CONFIRM), "unprotected": (P121_VAL, P121_LADDER)}
STRONG = ["dino", "sup"]
TESTED = ["b5", *STRONG]  # B5 too, for the protected recipe's table row (its gate has its own read in layers.py)
FLOORS = ["b5", "dino", "student", "sup"]
SUP_CLS = O / "p124/floors/sup"  # the supervised ViT-B's class token, P1.2.4's A2 floor (the per-block reads mean-pool)
REPORTED = {"protected": HERE / "floor_test_confirm_layers.json", "unprotected": HERE / "floor_test_p121.json"}


def same_full_pool(a: Path, b: Path) -> None:
    pa, pb = np.load(a / "pool.npz"), np.load(b / "pool.npz")
    if set(pa.files) != set(pb.files) or not all(np.array_equal(pa[k], pb[k]) for k in pa.files):
        raise ValueError(f"{a} and {b} read different pools")


def sel_choice(f: str, key: str) -> str:
    """The floor's selection-chosen layer, as layer_floors.py chose it."""
    enc = json.loads((B1_SEL / f / "summary.json").read_text())["encoders"][f]["bacc"]
    by = {L: enc[key + L]["pooled"] for L in LAYERS}
    return max(by, key=by.get)


def floor_rows(f: str, key: str) -> np.ndarray:
    return rows(B1_VAL / f, [f], key)[0]


def checks() -> dict:
    for d in (*(a for a, _ in ARMS.values()), P121_LADDER, SUP_CLS, *(B1_VAL / f for f in FLOORS)):
        same_full_pool(CONFIRM, d)
    for arm, (blocks, ladder) in ARMS.items():
        for t in TASKS.values():
            for rung in RUNGS:
                if not np.array_equal(rows(blocks, WALK, f"{t}|{rung}"), rows(ladder, WALK, f"{t}|{rung}")):
                    raise ValueError(f"{arm}: the per-block read's output does not repeat its ladder ({t}|{rung})")
    differ: dict = {}
    for t in TASKS.values():
        for rung in RUNGS:
            key = f"{t}|{rung}"
            d = {f"b5_{name(L)}": int((rows(P121_VAL, ["b5"], key + L)[0] != floor_rows("b5", key + L)).sum()) for L in LAYERS}
            d |= {f"{f}_output_vs_a2": int((rows(O / "p124/floors" / f, [f], key)[0] != floor_rows(f, key)).sum()) for f in STRONG}
            differ[key] = {k: v for k, v in d.items() if v} | {"n_images": int(floor_rows("b5", key).size)}
    return {"same_pool_everywhere": True, "outputs_repeat_ladders": True, "images_differing_same_encoder": differ}


def reported(arm: str, f: str, task: str, which: str) -> dict | None:
    """The as-reported linear read from the earlier scripts' JSON (None where none was reported)."""
    d = json.loads(REPORTED[arm].read_text(encoding="utf-8"))
    if arm == "protected":
        r = d[f][task][which]
    elif f == "dino":
        r = d["dino_layer_chosen"][task][which]
    else:
        return None
    return {"delta": r["delta"], "lo": r["ci95"][0], "hi": r["ci95"][1], "layer": r["layer"]}


def vs(arm: np.ndarray, ref: np.ndarray, lab: np.ndarray) -> dict:
    """``vs_floor``, with the number of seeds above the floor."""
    above = sum(adaptation.balanced_accuracy(a, lab) > adaptation.balanced_accuracy(ref, lab) for a in arm)
    return vs_floor(arm, ref, lab) | {"seeds_above": int(above)}


def floor_test(pool) -> tuple[dict, list[str]]:
    out: dict = {}
    mismatches: list[str] = []
    for arm, (vd, _) in ARMS.items():
        for t, task in TASKS.items():
            lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
            h, every = halves(lab), np.ones(lab.size, dtype=bool)
            for rung in RUNGS:
                key = f"{task}|{rung}"
                la = pick(vd, WALK, key, lab, every)
                arm_cf, arm_l = crossfit(vd, WALK, key, lab, h)
                for f in TESTED:
                    fd = B1_VAL / f
                    ls, lv = sel_choice(f, key), pick(fd, [f], key, lab, every)
                    f_cf, f_l = crossfit(fd, [f], key, lab, h)
                    row = {
                        "arm_val_best": name(la),
                        "arm_crossfit_layers": arm_l,
                        "floor_selection": name(ls),
                        "floor_val_best": name(lv),
                        "floor_crossfit_layers": f_l,
                        "output": vs(rows(vd, WALK, key), floor_rows(f, key), lab),
                        "as_reported_selection": vs(rows(vd, WALK, key), floor_rows(f, key + ls), lab),
                        "as_reported_val_best": vs(rows(vd, WALK, key), floor_rows(f, key + lv), lab),
                        "crossfit": vs(arm_cf, f_cf[0], lab),
                        "both_val_best": vs(rows(vd, WALK, key + la), floor_rows(f, key + lv), lab),
                        "arm_crossfit_vs_floor_val_best": vs(arm_cf, floor_rows(f, key + lv), lab),
                    }
                    if f == "sup":
                        cls = rows(SUP_CLS, ["sup"], key)[0]
                        row["output_vs_sup_cls"] = vs(rows(vd, WALK, key), cls, lab)
                        row["arm_crossfit_vs_sup_cls"] = vs(arm_cf, cls, lab)
                    if rung == "linear":
                        for which, mine in (("selection_chosen", "as_reported_selection"), ("val_best", "as_reported_val_best")):
                            r = reported(arm, f, task, which)
                            if r is not None and (r["layer"] != name(ls if which == "selection_chosen" else lv) or abs(r["delta"] - row[mine]["delta"]) > 1e-4):
                                mismatches.append(f"{arm} {f} {key} {which}: reported {r}, recomputed {row[mine]['delta']}")
                    out.setdefault(arm, {}).setdefault(f, {})[f"{t}|{rung}"] = row
    return out, mismatches


def floors(pool) -> dict:
    out: dict = {}
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        h, every = halves(lab), np.ones(lab.size, dtype=bool)
        for rung in RUNGS:
            key = f"{task}|{rung}"
            per: dict = {}
            reads: dict = {"output": {}, "selection": {}, "crossfit": {}, "val_best": {}}
            for f in FLOORS:
                ls, lv = sel_choice(f, key), pick(B1_VAL / f, [f], key, lab, every)
                cf, cl = crossfit(B1_VAL / f, [f], key, lab, h)
                reads["output"][f] = floor_rows(f, key)
                reads["selection"][f] = floor_rows(f, key + ls)
                reads["crossfit"][f] = cf[0]
                reads["val_best"][f] = floor_rows(f, key + lv)
                per[f] = {"selection_layer": name(ls), "crossfit_layers": cl, "val_best_layer": name(lv)} | {
                    k: round(adaptation.balanced_accuracy(v[f], lab), 4) for k, v in reads.items()
                }
            per["sup"]["cls_output"] = round(adaptation.balanced_accuracy(rows(SUP_CLS, ["sup"], key)[0], lab), 4)
            cell: dict = {"floors": per}
            for k, v in reads.items():
                acc = {f: adaptation.balanced_accuracy(v[f], lab) for f in FLOORS}
                top = sorted(acc.values(), reverse=True)
                cell[k] = {
                    "spread_all_four": round(top[0] - top[-1], 4),
                    "spread_top_three": round(top[0] - top[2], 4),
                    "b5_minus_dino": {kk: round(float(vv), 4) for kk, vv in adaptation.bootstrap_delta(v["b5"][None], v["dino"], lab, n_boot=NB).items() if kk in ("delta", "lo", "hi")},
                }
            out[f"{t}|{rung}"] = cell
    return out


def main() -> None:
    pool = np.load(CONFIRM / "pool.npz")
    out: dict = {"checks": checks()}
    out["floor_test"], mismatches = floor_test(pool)
    out["checks"]["as_reported_repeats_earlier_json"] = not mismatches
    out["checks"]["mismatches"] = mismatches
    out["floors"] = floors(pool)
    path = HERE / "floor_layers_val.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    print(json.dumps(out["checks"]))
    reads = ("output", "as_reported_selection", "as_reported_val_best", "crossfit", "both_val_best", "arm_crossfit_vs_floor_val_best")
    for arm, by_floor in out["floor_test"].items():
        for f, cells in by_floor.items():
            for k, r in cells.items():
                print(arm, f, k, {w: (r[w]["delta"], r[w]["lo"], r[w]["hi"], r[w]["p_one_sided"], r[w]["p_seed_level"]) for w in reads})
                print("   layers", r["arm_val_best"], r["arm_crossfit_layers"], r["floor_selection"], r["floor_val_best"], r["floor_crossfit_layers"])
    for k, cell in out["floors"].items():
        print("floors", k, {f: v for f, v in cell["floors"].items()})
        print("   ", {w: cell[w] for w in ("output", "selection", "crossfit", "val_best")})


if __name__ == "__main__":
    main()
