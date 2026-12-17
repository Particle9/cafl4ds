"""P1.2.5's attribution controls read per layer (P1.2 audit, B1): does the stream-specific share survive when each side
is read at its own layer?

Data: run_p12audit_b1ctrl.sh's per-block val reads (outputs/p12audit/b1/val/<arm>_<control>): the frozen rungs (kNN,
linear) at the output and at blocks 4-12, on scene and cell-balanced traffic light, for the BDD IID ends (x5), COCO ends
(x3) and Places365 ends (x5) of four arms: mae_je (MAE-init JE, protected; Part D), mae_je_np (unprotected; Part G),
dino_simsiam (DINO-init SimSiam at 3e-5; Part D) and dino_simsiam_p9e-5 (the claim arm; Part G).

Method: the attribution contrast D_c = Δ_BDD-IID − Δ_c is the BDD IID read minus the control's read (both are the same
arm's start, so the floor term cancels): the seed x image two-sample bootstrap (images within class, shared; each arm's
seeds resampled independently; adaptation.bootstrap_contrast, 4,000 resamples, seed 0, as analyze_adaptation.py) and its
one-sided p. Three reads per arm x control x task x rung:

- ``output``: both sides at the output (P1.2.5's pre-registered read).
- ``crossfit``: each side's layer picked on one within-class half of the val query images (seed-0 split, the mean over
  the side's seeds) and scored on the other, then swapped (P1.2.4's layers.py ``halves``/``crossfit``), so every image is
  scored at a layer chosen without it.
- ``conservative``: the BDD IID side cross-fit as above, the control at its in-sample val-best layer (all val images):
  the most generous version of the shortcut "adapt once offline on generic images, freeze, and pick a layer".

Verdicts follow P1.2.4's pre-registered rule (adaptation.attribution_verdict, P1.2.4.md "Pass bars", Attribution (A1))
on the primary rung, linear: STREAM-SPECIFIC if D_c's one-sided p clears Holm over the two gate tasks at 0.05, GENERIC
if D_c's upper 97.5% bound is below +0.01 on both tasks, MIXED otherwise; the arm's claim is the weaker control's. The kNN
rung gets the same verdict, descriptive only.

Checks: every per-block read shares the arm's val ladder's query pool (outputs/p125/ladder/<arm>); the output-layer read
of every control end repeats its ladder's per-image correctness (recorded per rung; linear training need not be
bit-deterministic across runs); the output-layer linear contrasts repeat P1.2.5's reported Part D (adaptation_report.json)
and Part G (partG.json) attribution numbers. Writes attribution_layers.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.5/attribution_layers.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

HERE = Path(__file__).parent
B1 = Path("outputs/p12audit/b1/val")
LADDER = Path("outputs/p125/ladder")
REPORTS = {"mae_je": "adaptation_report.json", "dino_simsiam": "adaptation_report.json",
           "mae_je_np": "partG.json", "dino_simsiam_p9e-5": "partG.json"}
ARMS = list(REPORTS)
TASKS = {"scene": "scene", "traffic_light": "presence_cell:traffic light"}
RUNGS = ["linear", "knn"]
PRIMARY = "linear"
LAYERS = [""] + [f"@block{b:02d}" for b in range(4, 13)]
SIDES = {"iid": 5, "coco": 3, "places365": 5}
CONTROLS = ["coco", "places365"]
NB = 4000


def name(layer: str) -> str:
    return "output" if layer == "" else layer[1:]


def ends(side: str) -> list[str]:
    return [f"{side}_s{s}_end" for s in range(SIDES[side])]


def rows(d: Path, names: list[str], key: str) -> np.ndarray:
    """Per-image correctness ``[S, N]`` (any draws axis averaged)."""
    return np.stack([np.load(d / f"{n}.npz")[key].astype(float).mean(0) for n in names])


def halves(lab: np.ndarray) -> np.ndarray:
    """A within-class split of the query images into two halves (0/1), seed 0 (as P1.2.4's layers.py)."""
    rng = np.random.default_rng(0)
    h = np.zeros(lab.size, dtype=int)
    for c in np.unique(lab):
        idx = rng.permutation(np.flatnonzero(lab == c))
        h[idx[: idx.size // 2]] = 1
    return h


def pick(by_layer: dict[str, np.ndarray], lab: np.ndarray, mask: np.ndarray) -> str:
    """The layer with the highest mean balanced accuracy over the seeds on the images in ``mask``."""
    score = {L: float(np.mean([adaptation.balanced_accuracy(r[mask], lab[mask]) for r in x])) for L, x in by_layer.items()}
    return max(score, key=score.get)


def crossfit(by_layer: dict[str, np.ndarray], lab: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Per-image correctness ``[S, N]``, each half scored at the layer the other half chose."""
    out = np.zeros_like(by_layer[""])
    chosen = []
    for half in (0, 1):
        L = pick(by_layer, lab, h != half)
        chosen.append(name(L))
        out[:, h == half] = by_layer[L][:, h == half]
    return out, chosen


def contrast(first: np.ndarray, second: np.ndarray, lab: np.ndarray) -> dict:
    b = adaptation.bootstrap_contrast(first, second, lab, n_boot=NB, seed=0)
    return {k: round(float(b[k]), 4) for k in ("delta", "lo", "hi", "p_one_sided")}


def verdict(tasks: dict[str, dict]) -> dict:
    v = adaptation.attribution_verdict(tasks, generic_ceiling=0.01, alpha=0.05)
    return {"verdict": v["verdict"], "holm": v["holm"], "max_upper": round(float(v["max_upper"]), 4)}


def checks() -> dict:
    out: dict = {"same_pool": True, "output_repeats_ladder": {}, "repeats_report": {}}
    for arm in ARMS:
        ref = np.load(LADDER / arm / "pool.npz")
        for side in SIDES:
            d = B1 / f"{arm}_{side}"
            p = np.load(d / "pool.npz")
            same = np.array_equal(p["query_index"], ref["query_index"]) and all(
                np.array_equal(p[f"labels|{t}"][p[f"pos|{t}"]], ref[f"labels|{t}"][ref[f"pos|{t}"]]) for t in TASKS.values()
            )
            if not same:
                raise ValueError(f"{d} and {LADDER / arm} read different query pools or labels")
            for task in TASKS.values():
                for rung in RUNGS:
                    key = f"{task}|{rung}"
                    a, b = rows(d, ends(side), key), rows(LADDER / arm, ends(side), key)
                    out["output_repeats_ladder"].setdefault(arm, {}).setdefault(rung, True)
                    out["output_repeats_ladder"][arm][rung] &= bool(np.array_equal(a, b))
    return out


def per_arm(arm: str, pool) -> dict:
    out: dict = {"tasks": {}, "verdicts": {}}
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        h, every = halves(lab), np.ones(lab.size, dtype=bool)
        for rung in RUNGS:
            key = f"{task}|{rung}"
            by = {s: {L: rows(B1 / f"{arm}_{s}", ends(s), key + L) for L in LAYERS} for s in SIDES}
            iid_cf, iid_l = crossfit(by["iid"], lab, h)
            row: dict = {"iid_crossfit_layers": iid_l}
            for c in CONTROLS:
                ctl_cf, ctl_l = crossfit(by[c], lab, h)
                lv = pick(by[c], lab, every)
                row[c] = {
                    "output": contrast(by["iid"][""], by[c][""], lab),
                    "crossfit": contrast(iid_cf, ctl_cf, lab) | {"control_layers": ctl_l},
                    "conservative": contrast(iid_cf, by[c][lv], lab) | {"control_val_best": name(lv)},
                }
            out["tasks"].setdefault(rung, {})[t] = row
    for rung in RUNGS:
        for mode in ("output", "crossfit", "conservative"):
            per_c = {c: verdict({TASKS[t]: out["tasks"][rung][t][c][mode] for t in TASKS}) for c in CONTROLS}
            claim = adaptation.weakest_attribution([v["verdict"] for v in per_c.values()])
            out["verdicts"].setdefault(rung, {})[mode] = {"controls": per_c, "claim": claim}
    return out


def repeats_report(arm: str, res: dict) -> dict:
    """The output-layer linear contrasts against P1.2.5's reported numbers (rounded to 4 places)."""
    rep = json.loads((HERE / REPORTS[arm]).read_text(encoding="utf-8"))["arms"][arm]["attribution"]
    ok, diffs = True, {}
    for c in CONTROLS:
        for t, task in TASKS.items():
            mine = res["tasks"][PRIMARY][t][c]["output"]
            theirs = rep["controls"][c]["tasks"][task]
            d = max(abs(mine[k] - round(float(theirs[k]), 4)) for k in ("delta", "lo", "hi", "p_one_sided"))
            diffs[f"{c}|{t}"] = round(d, 4)
            ok &= d < 1e-4
        ok &= res["verdicts"][PRIMARY]["output"]["controls"][c]["verdict"] == rep["controls"][c]["verdict"]
    ok &= res["verdicts"][PRIMARY]["output"]["claim"] == rep["claim"]
    return {"equal": bool(ok), "max_abs_diff": diffs}


def main() -> None:
    out: dict = {"checks": checks(), "arms": {}}
    for arm in ARMS:
        pool = np.load(B1 / f"{arm}_iid" / "pool.npz")
        out["arms"][arm] = per_arm(arm, pool)
        out["checks"]["repeats_report"][arm] = repeats_report(arm, out["arms"][arm])
    path = HERE / "attribution_layers.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    print(json.dumps(out["checks"]))
    for arm, r in out["arms"].items():
        for mode, v in r["verdicts"][PRIMARY].items():
            print(arm, mode, v["claim"], {c: x["verdict"] for c, x in v["controls"].items()})


if __name__ == "__main__":
    main()
