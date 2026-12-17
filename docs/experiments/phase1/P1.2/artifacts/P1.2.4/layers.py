"""P1.2.4's review reads (run_p124_layers.sh): the gate, the night kNN read and the attribution read per layer, and the
fine-tune rungs at 40 label draws.

Every pre-registered P1.2.4 read takes each encoder at its output. This script asks which of those reads survive when
each encoder is read at its own layer, chosen on P1.2.1's train-side selection set (the mean over an arm's seeds; never
on val), as P1.2.5's layer_floors.py and P1.2.1's iid_blocks.py do. Descriptive: the pre-registered verdicts stand as run.

- ``gate``: the protected recipe's five walk ends minus B5, per task and frozen rung, at the output, with each side at
  its selection-chosen layer, and against B5 at its val-best layer (the conservative bound). Seed x image bootstrap,
  seed-level t-test beside it. ``night``: the scene kNN rung on night frames only, the same three ways.
- ``attribution``: D = BDD IID minus each control (the B5 term cancels), on the linear and kNN rungs, at the output,
  with each arm at its own chosen layer, and at every common block; the two-sample bootstrap and Welch beside it, and the
  share of BDD's gain the control does not recover (against B5 at the same layer).
- ``val_layers``: the gate and the attribution again, with the layers chosen on val instead of the selection set.
  ``both_val_best`` picks each side's layer on all of val (in-sample: it flatters both sides). ``crossfit`` splits the
  query images in two halves (within class, seed 0), picks each side's layer on one half and scores the other, then
  swaps, so every image is scored at a layer chosen without it. The selection set holds 150 + 150 frames per scene; a
  val half holds about 2,600 scene images, so the cross-fit choice is far less noisy and still out of sample.
- ``vs_p125_repeat``: the protected recipe's walk ends here minus P1.2.5's repeat of the same recipe (its per-block val
  read, outputs/p12audit/b1/val/mae_je, the same val pool), linear rung, at every layer: where the two runs differ.
- ``draws40``: the protected recipe minus B5 on the fine-tune rungs at 3, 10 and 40 label draws, draw-aware (the label
  draws resampled, paired across arms). B5's 40-draw read is the P1.2 audit's (outputs/p12audit/a3c/p121_je_walk).

Checks: every val read shares the confirmation ladder's pool; B5 reads identically at every layer in the three val
per-block reads; the 40-draw reads' first three draws repeat the confirmation's three-draw read. Writes layers.json
beside this file; run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.4/layers.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

O = Path("outputs")
R = O / "p124/review"
CONFIRM = O / "p124/confirm/ladder/je"
CONF_VAL, CONF_SEL = R / "blocks/val/confirm", R / "blocks/sel/confirm"
OFF_VAL, OFF_SEL = R / "blocks/val/offdomain", R / "blocks/sel/offdomain"
IID_VAL, IID_SEL = O / "p121/iid_blocks/val", O / "p121/iid_blocks/sel"
B5_SEL = O / "p12audit/b1/sel/p121_je"  # B5 per block on P1.2.1's selection set (P1.2 audit, B1)
B5_D40 = O / "p12audit/a3c/p121_je_walk"
P125 = O / "p12audit/b1/val/mae_je"  # P1.2.5's repeat of the protected recipe, per block on the same val pool
D40 = [R / "draws40/a", R / "draws40/b"]
LAYERS = [""] + [f"@block{b:02d}" for b in range(4, 13)]
TASKS = {"scene": "scene", "traffic_light": "presence_cell:traffic light"}
RUNGS = ["knn", "linear"]
WALK = [f"walk_s{s}_end" for s in range(5)]
IID = [f"iid_s{s}_end" for s in range(3)]
CONTROLS = {c: [f"{c}_s{s}_end" for s in range(3)] for c in ("coco", "places365")}
NB = 4000


def name(layer: str) -> str:
    return "output" if layer == "" else layer[1:]


def same_pool(a: Path, b: Path) -> None:
    pa, pb = np.load(a / "pool.npz"), np.load(b / "pool.npz")
    if not np.array_equal(pa["query_index"], pb["query_index"]):
        raise ValueError(f"{a} and {b} read different query pools")


def reads(d: Path) -> dict:
    return json.loads((d / "summary.json").read_text())["encoders"]


def choose(sel_dir: Path, names: list[str], key: str) -> str:
    """The layer with the highest selection-set read (mean over ``names``)."""
    enc = reads(sel_dir)
    by = {L: float(np.mean([enc[n]["bacc"][key + L]["pooled"] for n in names])) for L in LAYERS}
    return max(by, key=by.get)


def val_best(val_dir: Path, n: str, key: str) -> str:
    enc = reads(val_dir)[n]["bacc"]
    by = {L: enc[key + L]["pooled"] for L in LAYERS}
    return max(by, key=by.get)


def rows(d: Path, names: list[str], key: str, mask: np.ndarray | None = None) -> np.ndarray:
    """Per-image correctness ``[S, N]`` (any draws axis averaged), optionally restricted to ``mask``."""
    x = np.stack([np.load(d / f"{n}.npz")[key].astype(float).mean(0) for n in names])
    return x if mask is None else x[:, mask]


def r4(b: dict, keys: tuple[str, ...] = ("delta", "lo", "hi", "p_one_sided")) -> dict:
    return {k: round(float(b[k]), 4) for k in keys}


def vs_floor(arm: np.ndarray, ref: np.ndarray, lab: np.ndarray) -> dict:
    out = r4(adaptation.bootstrap_delta(arm, ref, lab, n_boot=NB))
    acc = [adaptation.balanced_accuracy(a, lab) for a in arm]
    out["p_seed_level"] = round(adaptation.seed_ttest(np.array(acc), adaptation.balanced_accuracy(ref, lab))["p_one_sided"], 4)
    return out


def two_sample(first: np.ndarray, second: np.ndarray, lab: np.ndarray) -> dict:
    out = r4(adaptation.bootstrap_contrast(first, second, lab, n_boot=NB))
    a = np.array([adaptation.balanced_accuracy(x, lab) for x in first])
    b = np.array([adaptation.balanced_accuracy(x, lab) for x in second])
    out["p_seed_level"] = round(adaptation.seed_welch(a, b)["p_one_sided"], 4)
    return out


def checks() -> dict:
    for d in (CONF_VAL, OFF_VAL, IID_VAL, B5_D40, *D40):
        same_pool(CONFIRM, d)
    out = {}
    for t in TASKS.values():
        for rung in RUNGS:
            key = f"{t}|{rung}"
            ref = [rows(IID_VAL, ["b5"], key + L) for L in LAYERS]
            out[key] = all(
                np.array_equal(rows(d, ["b5"], key + L), r) for d in (CONF_VAL, OFF_VAL) for L, r in zip(LAYERS, ref)
            )
            if not np.array_equal(rows(CONF_VAL, WALK, key), rows(CONFIRM, WALK, key)):
                raise ValueError(f"the per-block read's output does not repeat the confirmation ladder ({key})")
    return {"b5_identical_every_layer": out, "output_repeats_confirmation": True}


def gate(pool) -> dict:
    out: dict = {}
    night_id = [k for k, v in reads_meta(CONF_VAL)["stratum_names"].items() if v == "night"][0]
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        for rung in RUNGS:
            key = f"{task}|{rung}"
            la, lb, lv = choose(CONF_SEL, WALK, key), choose(B5_SEL, ["b5"], key), val_best(CONF_VAL, "b5", key)
            row = {"arm_layer": name(la), "b5_layer": name(lb), "b5_val_best": name(lv)}
            for which, (a, b) in {"output": ("", ""), "each_at_chosen": (la, lb), "arm_chosen_vs_b5_val_best": (la, lv)}.items():
                row[which] = vs_floor(rows(CONF_VAL, WALK, key + a), rows(CONF_VAL, ["b5"], key + b)[0], lab)
            out[f"{t}|{rung}"] = row
            if t == "scene" and rung == "knn":
                m = pool["stratum"][pool[f"pos|{task}"]] == int(night_id)
                out["night|scene|knn"] = {
                    which: vs_floor(rows(CONF_VAL, WALK, key + a, m), rows(CONF_VAL, ["b5"], key + b, m)[0], lab[m])
                    for which, (a, b) in {"output": ("", ""), "each_at_chosen": (la, lb), "arm_chosen_vs_b5_val_best": (la, lv)}.items()
                } | {"arm_layer": name(la), "b5_layer": name(lb), "b5_val_best": name(lv), "n_images": int(m.sum())}
    return out


def reads_meta(d: Path) -> dict:
    return json.loads((d / "summary.json").read_text())


def attribution(pool) -> dict:
    out: dict = {}
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        for rung in RUNGS:
            key = f"{task}|{rung}"
            li = choose(IID_SEL, IID, key)
            lb = choose(B5_SEL, ["b5"], key)
            bdd_gain = {
                L: adaptation.balanced_accuracy(rows(IID_VAL, IID, key + L).mean(0), lab)
                - adaptation.balanced_accuracy(rows(IID_VAL, ["b5"], key + L)[0], lab)
                for L in LAYERS
            }
            for c, names in CONTROLS.items():
                lc = choose(OFF_SEL, names, key)
                row: dict = {"bdd_layer": name(li), "control_layer": name(lc)}
                row["output"] = two_sample(rows(IID_VAL, IID, key), rows(OFF_VAL, names, key), lab)
                row["output"]["share_stream"] = round(row["output"]["delta"] / bdd_gain[""], 3)
                row["each_at_chosen"] = two_sample(rows(IID_VAL, IID, key + li), rows(OFF_VAL, names, key + lc), lab)
                gain = adaptation.balanced_accuracy(rows(IID_VAL, IID, key + li).mean(0), lab) - adaptation.balanced_accuracy(
                    rows(IID_VAL, ["b5"], key + lb)[0], lab
                )
                row["each_at_chosen"]["bdd_gain_vs_b5_chosen"] = round(gain, 4)
                row["each_at_chosen"]["share_stream"] = round(row["each_at_chosen"]["delta"] / gain, 3) if gain > 0 else None
                row["same_layer"] = {}
                for L in LAYERS[1:]:
                    r = two_sample(rows(IID_VAL, IID, key + L), rows(OFF_VAL, names, key + L), lab)
                    r["bdd_gain"] = round(bdd_gain[L], 4)
                    row["same_layer"][name(L)] = r
                out.setdefault(f"{t}|{rung}", {})[c] = row
    return out


def halves(lab: np.ndarray) -> np.ndarray:
    """A within-class split of the query images into two halves (0/1), seed 0."""
    rng = np.random.default_rng(0)
    h = np.zeros(lab.size, dtype=int)
    for c in np.unique(lab):
        idx = rng.permutation(np.flatnonzero(lab == c))
        h[idx[: idx.size // 2]] = 1
    return h


def pick(d: Path, names: list[str], key: str, lab: np.ndarray, mask: np.ndarray) -> str:
    """The layer with the highest mean balanced accuracy over ``names`` on the images in ``mask``."""
    by = {L: float(np.mean([adaptation.balanced_accuracy(r, lab[mask]) for r in rows(d, names, key + L, mask)])) for L in LAYERS}
    return max(by, key=by.get)


def crossfit(d: Path, names: list[str], key: str, lab: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Per-image correctness ``[S, N]``, each half scored at the layer the other half chose."""
    out = np.zeros((len(names), lab.size))
    chosen = []
    for half in (0, 1):
        L = pick(d, names, key, lab, h != half)
        chosen.append(name(L))
        out[:, h == half] = rows(d, names, key + L)[:, h == half]
    return out, chosen


def val_layers(pool) -> dict:
    out: dict = {"gate": {}, "attribution": {}}
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        h, every = halves(lab), np.ones(lab.size, dtype=bool)
        for rung in RUNGS:
            key = f"{task}|{rung}"
            la, lb = pick(CONF_VAL, WALK, key, lab, every), pick(CONF_VAL, ["b5"], key, lab, every)
            arm_cf, arm_l = crossfit(CONF_VAL, WALK, key, lab, h)
            b5_cf, b5_l = crossfit(CONF_VAL, ["b5"], key, lab, h)
            out["gate"][f"{t}|{rung}"] = {
                "both_val_best": vs_floor(rows(CONF_VAL, WALK, key + la), rows(CONF_VAL, ["b5"], key + lb)[0], lab)
                | {"arm_layer": name(la), "b5_layer": name(lb)},
                "crossfit": vs_floor(arm_cf, b5_cf[0], lab) | {"arm_layers": arm_l, "b5_layers": b5_l},
            }
            if t == "scene" and rung == "knn":
                night = [k for k, v in reads_meta(CONF_VAL)["stratum_names"].items() if v == "night"][0]
                m = pool["stratum"][pool[f"pos|{task}"]] == int(night)
                out["gate"]["night|scene|knn"] = {
                    "both_val_best": vs_floor(rows(CONF_VAL, WALK, key + la, m), rows(CONF_VAL, ["b5"], key + lb, m)[0], lab[m]),
                    "crossfit": vs_floor(arm_cf[:, m], b5_cf[0, m], lab[m]),
                }
            li = pick(IID_VAL, IID, key, lab, every)
            iid_cf, iid_l = crossfit(IID_VAL, IID, key, lab, h)
            for c, names in CONTROLS.items():
                lc = pick(OFF_VAL, names, key, lab, every)
                ctl_cf, ctl_l = crossfit(OFF_VAL, names, key, lab, h)
                out["attribution"].setdefault(f"{t}|{rung}", {})[c] = {
                    "both_val_best": two_sample(rows(IID_VAL, IID, key + li), rows(OFF_VAL, names, key + lc), lab)
                    | {"bdd_layer": name(li), "control_layer": name(lc)},
                    "crossfit": two_sample(iid_cf, ctl_cf, lab) | {"bdd_layers": iid_l, "control_layers": ctl_l},
                }
    return out


def vs_p125_repeat(pool) -> dict:
    same_pool(CONFIRM, P125)
    out: dict = {}
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        key = f"{task}|linear"
        out[t] = {name(L): two_sample(rows(CONF_VAL, WALK, key + L), rows(P125, WALK, key + L), lab) for L in LAYERS}
    return out


def draws40(pool) -> dict:
    out: dict = {}
    for d in D40:
        for n in reads(d):
            new, old = np.load(d / f"{n}.npz"), np.load(CONFIRM / f"{n}.npz")
            for t in TASKS.values():
                for rung in ("ft10", "ft100"):
                    if not np.array_equal(new[f"{t}|{rung}"][:3], old[f"{t}|{rung}"]):
                        raise ValueError(f"{d}/{n} {t}|{rung}: the first three draws do not repeat the confirmation")
    src = {n: d for d in D40 for n in reads(d)}
    for t, task in TASKS.items():
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        for rung in ("ft10", "ft100"):
            key = f"{task}|{rung}"
            arm = np.stack([np.load(src[n] / f"{n}.npz")[key].astype(float) for n in WALK])  # [S, D, N]
            ref = np.load(B5_D40 / "b5.npz")[key].astype(float)  # [D, N]
            for nd in (3, 10, 40):
                b = adaptation.bootstrap_delta(arm[:, :nd], ref[:nd], lab, n_boot=NB)
                row = r4(b)
                row["arm_mean"] = round(float(np.mean([adaptation.balanced_accuracy(a[:nd].mean(0), lab) for a in arm])), 4)
                row["b5_mean"] = round(float(np.mean([adaptation.balanced_accuracy(r, lab) for r in ref[:nd]])), 4)
                out.setdefault(f"{t}|{rung}", {})[str(nd)] = row
    return out


def main() -> None:
    pool = np.load(CONFIRM / "pool.npz")
    out = {"checks": checks(), "gate": gate(pool), "attribution": attribution(pool), "vs_p125_repeat": vs_p125_repeat(pool),
           "val_layers": val_layers(pool)}
    if all((d / "summary.json").exists() for d in D40):
        out["draws40"] = draws40(pool)
    path = Path(__file__).with_name("layers.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    print(json.dumps(out["checks"]))
    for k, v in out["gate"].items():
        print("gate", k, {w: (v[w]["delta"], v[w]["lo"], v[w]["hi"]) for w in ("output", "each_at_chosen", "arm_chosen_vs_b5_val_best")},
              v["arm_layer"], v["b5_layer"], v["b5_val_best"])
    for k, v in out["attribution"].items():
        for c, r in v.items():
            print("D", k, c, r["bdd_layer"], r["control_layer"], "out", r["output"], "chosen", r["each_at_chosen"])
    for k, v in out.get("draws40", {}).items():
        print("draws", k, v)


if __name__ == "__main__":
    main()
