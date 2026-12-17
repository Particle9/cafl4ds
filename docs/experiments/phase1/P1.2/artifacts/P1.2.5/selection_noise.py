"""P1.2.5 Part G's recipe choice: how noisy the selection-set read is, and whether the choice held up on val.

Part G chose its recipe on the train-side selection set (450 support + 450 query frames per scene class, 3 classes)
by the best 3-seed mean of the end-of-drive scene linear read, over 6 cells x seeds 0, 6, 7 (select/partG/choice.json).
This script asks whether a set of that size, at 3 seeds, can separate recipes as close as the top cells. Descriptive:
the pre-registered choice stands as run.

- ``selection``: the per-image correctness of every Part G selection read (outputs/p125/partG/select, read by
  scripts/read_adaptation.py ``pool.kind=selection``; the linear probe fits on the 1,350 support frames, read on the
  1,350 query frames). The noise of a cell's read is split into
  *image noise* (the finite query set: the class-stratified image bootstrap, computed analytically — the variance the
  substudy's bootstrap resamples) and *seed noise* (different drives of the same recipe). The seed-to-seed spread of
  reads on fixed images carries a seed x image share (drives disagree image by image), estimated from the per-image
  variance across seeds; it is moved to the image side, because it shrinks with more images. The seed side is pooled
  over the 6 x 3 table by a two-way (cell + seed) decomposition: the seed main effect is what pairing drives by seed
  cancels, the cell x seed residual is what it does not.
  ``contrasts``: for every pair of cells, the variance of the 3-seed mean difference (same images; paired by seed and
  unpaired), its parts, and the minimum detectable difference (two-sided 5%, 80% power: 2.80 SE) at 3 / 5 / 10 seeds
  and 1x / 2x / 4x the images (image terms scale as 1 / images, seed terms as 1 / seeds, the seed x image term as
  both). The pure seed term rests on 10 df, so the grid is repeated with it at its 95% upper bound
  (``paired_seed_upper95``) and at the val estimate of the same recipes (``paired_seed_from_val``: 3 arms x 5 seeds
  on 5,252 val frames). Beside it, the substudy's own arm-vs-arm bootstrap (``bootstrap_contrast``, seeds resampled
  independently) on the selection set as read; it counts the seed x image share twice (once in the seed resample,
  once in the image resample), so it is wider than the grid's SE.
  Not covered: the support side. The probe is fitted once on one fixed support set, shared by every cell, so its
  sampling noise is not in any interval here; growing the set grows the support too, which this does not model.
- ``val``: the three top cells' five-seed val confirmations (outputs/p125/ladder/<arm>, walk ends s0-s4): each against
  its frozen floor, and the claim arm (protected, lr 9e-5) minus protected 3e-5 and minus unprotected 3e-5, on scene
  and traffic-light linear. Read by analyze_adaptation's own ``_versus_floor`` / ``_between_arms`` (the seed x image
  bootstrap, the one-sided Welch seed test beside it), as Part G's recipe contrast is; Holm over the four contrasts.

Checks: every selection read repeats choice.json (per seed and the floor, to 4 decimals); the val ladders read the
same query set; the template contrast (protected minus unprotected, both at 3e-5) repeats partG.json. Writes
selection_noise.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.5/selection_noise.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from scipy import stats

sys.path.insert(0, "scripts")
import analyze_adaptation as aa  # noqa: E402

from cafl4ds import adaptation  # noqa: E402

HERE = Path(__file__).parent
O = Path("outputs")
SEL = O / "p125/partG/select"
CHOICE = HERE / "select/partG/choice.json"
PARTG = HERE / "partG.json"
SEEDS = (0, 6, 7)
KEY = "scene|linear"
K_GRID, M_GRID = (3, 5, 10), (1, 2, 4)
Z80 = 1.959964 + 0.841621  # two-sided 5%, 80% power
CONFIG = OmegaConf.create({"n_boot": 4000, "seed": 0, "per_draw": False})
VAL = {"claim_prot_9e-5": "dino_simsiam_p9e-5", "prot_3e-5": "dino_simsiam", "noprot_3e-5": "dino_simsiam_np"}
VAL_TASKS = ("scene", "presence_cell:traffic light")
WALK = [f"walk_s{s}_end" for s in range(5)]


def image_var(x: np.ndarray, labels: np.ndarray) -> float:
    """Variance of a balanced accuracy of per-image values ``x`` under the class-stratified image bootstrap."""
    classes = np.unique(labels)
    return float(sum(x[labels == c].var() / (labels == c).sum() for c in classes) / classes.size**2)


def interaction(rows: np.ndarray, labels: np.ndarray) -> float:
    """The seed x image share of one drive's read variance: per-image variance across seeds, in balanced-accuracy units."""
    per_image = rows.var(axis=0, ddof=1)
    classes = np.unique(labels)
    return float(sum(per_image[labels == c].mean() / (labels == c).sum() for c in classes) / classes.size**2)


def selection(val_seed_var: float) -> dict[str, Any]:
    choice = json.loads(CHOICE.read_text(encoding="utf-8"))
    ladder = aa.Ladder(SEL)
    labels = ladder.labels["scene"]
    cells = list(choice["reads"])
    rows = {c: ladder.rows([f"{c}_s{s}" for s in SEEDS], KEY) for c in cells}
    reads = {c: np.array([adaptation.balanced_accuracy(r, labels) for r in rows[c]]) for c in cells}
    for c in cells:
        for s, v in zip(SEEDS, reads[c], strict=True):
            assert round(float(v), 4) == choice["reads"][c][str(s)], (c, s, v)
    floor = ladder.rows(["floor"], KEY)[0]
    assert round(adaptation.balanced_accuracy(floor, labels), 4) == choice["floor"]

    out: dict[str, Any] = {"n_query": int(labels.size), "per_class": int((labels == 0).sum()), "seeds": list(SEEDS)}
    per_cell: dict[str, Any] = {}
    for c in cells:
        inter = interaction(rows[c], labels)
        seed_var = float(reads[c].var(ddof=1))
        per_cell[c] = {
            "reads": [round(float(v), 4) for v in reads[c]],
            "mean": float(reads[c].mean()),
            "seed_sd_observed": seed_var**0.5,
            "image_sd_single_drive": float(np.mean([image_var(r, labels) for r in rows[c]])) ** 0.5,
            "image_sd_3seed_mean": image_var(rows[c].mean(axis=0), labels) ** 0.5,
            "seed_x_image_sd": inter**0.5,
            "seed_sd_pure": max(seed_var - inter, 0.0) ** 0.5,
            "knn_mean": float(
                np.mean([adaptation.balanced_accuracy(r, labels) for r in ladder.rows([f"{c}_s{s}" for s in SEEDS],
                                                                                         "scene|knn")])
            ),
        }
    out["cells"] = per_cell

    # two-way decomposition of the 6 x 3 table (cell + seed), pooled over cells
    table = np.stack([reads[c] for c in cells])  # [cells, seeds]
    n_c, n_s = table.shape
    grand = table.mean()
    resid = table - table.mean(axis=1, keepdims=True) - table.mean(axis=0, keepdims=True) + grand
    ms_seed = n_c * float(((table.mean(axis=0) - grand) ** 2).sum()) / (n_s - 1)
    ms_res = float((resid**2).sum()) / ((n_c - 1) * (n_s - 1))
    inter_pool = float(np.mean([interaction(rows[c], labels) for c in cells]))
    var_seed_main = max((ms_seed - ms_res) / n_c, 0.0)
    var_res_pure = max(ms_res - inter_pool, 0.0)
    df_res = (n_c - 1) * (n_s - 1)
    var_res_upper = max(df_res * ms_res / stats.chi2.ppf(0.025, df_res) - inter_pool, 0.0)  # 95% upper bound
    out["pooled"] = {
        "cell_x_seed_sd_pure_upper95": var_res_upper**0.5,
        "seed_sd_pure_from_val": val_seed_var**0.5,
        "seed_main_sd": var_seed_main**0.5,
        "cell_x_seed_sd_observed": ms_res**0.5,
        "seed_x_image_sd": inter_pool**0.5,
        "cell_x_seed_sd_pure": var_res_pure**0.5,
        "within_cell_seed_sd_observed": float(np.mean([reads[c].var(ddof=1) for c in cells])) ** 0.5,
        "ms_seed": ms_seed,
        "ms_res": ms_res,
        "df": {"seed": n_s - 1, "residual": (n_c - 1) * (n_s - 1)},
        "note": "seed main effect = what pairing drives by seed cancels; cell x seed = what it does not; the "
        "seed x image share is moved to the image side (it shrinks with more images).",
    }

    contrasts: dict[str, Any] = {}
    for a, b in itertools.combinations(sorted(cells, key=lambda c: -reads[c].mean()), 2):
        ia, ib = interaction(rows[a], labels), interaction(rows[b], labels)
        diff = rows[a].mean(axis=0) - rows[b].mean(axis=0)
        img_diff3 = image_var(diff, labels)
        img_delta = max(img_diff3 - (ia + ib) / n_s, 0.0)  # the cells' own per-image difference

        def var(
            k: int, m: int, seed_var: float, ia: float = ia, ib: float = ib, img_delta: float = img_delta
        ) -> dict[str, float]:
            image = (img_delta + (ia + ib) / k) / m
            seed = 2 * seed_var / k
            return {"image_var": image, "seed_var": seed, "se": (image + seed) ** 0.5, "mdd80": Z80 * (image + seed) ** 0.5}

        point = float(reads[a].mean() - reads[b].mean())
        seed_vars = {
            "paired": var_res_pure,
            "unpaired": var_res_pure + var_seed_main,
            "paired_seed_upper95": var_res_upper,
            "paired_seed_from_val": val_seed_var,
        }
        grid = {name: {f"k{k}_m{m}": var(k, m, sv) for k in K_GRID for m in M_GRID} for name, sv in seed_vars.items()}
        boot = adaptation.bootstrap_contrast(rows[a], rows[b], labels, n_boot=4000, seed=0)
        contrasts[f"{a} - {b}"] = {
            "delta": point,
            "z_paired_k3_m1": point / grid["paired"]["k3_m1"]["se"],
            "seed_paired_diffs": [round(float(v), 4) for v in reads[a] - reads[b]],
            "image_sd_of_diff_3seed": img_diff3**0.5,
            "components_k3_m1_sd": {
                "image_only": img_delta**0.5,  # the cells' own per-image difference: shrinks with images only
                "seed_x_image": ((ia + ib) / n_s) ** 0.5,  # shrinks with images or seeds
                "seed_only": (2 * var_res_pure / n_s) ** 0.5,  # shrinks with seeds only
            },
            "grid": grid,
            "bootstrap_contrast_as_read": boot,
        }
    out["contrasts"] = contrasts

    # P1.2.4's repeat at 150 + 150 per class, one seed: the predicted spread of two drives of one recipe
    m124 = 150 / 450
    single = 2 * (var_seed_main + var_res_pure) + 2 * inter_pool / m124
    out["p124_repeat_prediction"] = {
        "sd_of_difference_two_drives_150perclass": single**0.5,
        "note": "same-recipe repeat, unpaired, image noise of the read itself (each drive on the same 150/class "
        "query) only via the seed x image share; P1.2.4 measured 0.018 on a different arm (setup differs).",
    }
    return out


def val() -> dict[str, Any]:
    ladders = {a: aa.Ladder(O / "p125/ladder" / d) for a, d in VAL.items()}
    first = next(iter(ladders.values()))
    for lad in ladders.values():
        aa._check_aligned(first, lad)
    out: dict[str, Any] = {"vs_floor": {}, "contrasts": {}}
    for task in VAL_TASKS:
        key = f"{task}|linear"
        out["vs_floor"][task] = {a: aa._versus_floor(lad, WALK, "floor", task, key, CONFIG) for a, lad in ladders.items()}
        out["contrasts"][task] = {
            f"claim_prot_9e-5 - {b}": aa._between_arms(
                (ladders["claim_prot_9e-5"], WALK), (ladders[b], WALK), task, key, CONFIG
            )
            for b in ("prot_3e-5", "noprot_3e-5")
        }
        # the template: Part G's recipe contrast (protected - unprotected, both 3e-5) must repeat partG.json
        template = aa._between_arms((ladders["prot_3e-5"], WALK), (ladders["noprot_3e-5"], WALK), task, key, CONFIG)
        ref = json.loads(PARTG.read_text(encoding="utf-8"))["recipe"]["dino_simsiam_np"]["points"]["end"][task]["linear"]
        for k in ("delta", "lo", "hi", "p_one_sided"):
            assert round(template[k], 4) == ref[k], (task, k, template[k], ref[k])  # partG.json keeps 4 decimals
        out["contrasts"][task]["template_prot_3e-5 - noprot_3e-5"] = template
    pvals = {f"{t} | {c}": v["p_one_sided"] for t, cs in out["contrasts"].items() for c, v in cs.items()
             if c.startswith("claim")}
    out["holm_4"] = adaptation.holm(pvals, 0.05)

    # the seed noise of the same three recipes on val (5 seeds, 5,252 scene frames): a second estimate, more df
    labels = first.labels["scene"]
    seed_read: dict[str, Any] = {}
    for a, lad in ladders.items():
        rows = lad.rows(WALK, "scene|linear")
        reads = np.array([adaptation.balanced_accuracy(r, labels) for r in rows])
        inter = interaction(rows, labels)
        seed_read[a] = {
            "reads": [round(float(v), 4) for v in reads],
            "seed_sd_observed": float(reads.std(ddof=1)),
            "seed_x_image_sd": inter**0.5,
            "seed_sd_pure": max(float(reads.var(ddof=1)) - inter, 0.0) ** 0.5,
        }
    pure = float(np.mean([v["seed_sd_pure"] ** 2 for v in seed_read.values()]))
    out["seed_noise_scene_linear"] = {"arms": seed_read, "pooled_seed_sd_pure": pure**0.5}
    return out


def main() -> None:
    val_read = val()
    result = {"selection": selection(val_read["seed_noise_scene_linear"]["pooled_seed_sd_pure"] ** 2), "val": val_read}
    (HERE / "selection_noise.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HERE / 'selection_noise.json'}")


if __name__ == "__main__":
    main()
