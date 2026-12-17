"""Multiple-comparisons sensitivity check on P1.2.5's exploratory reads (Parts F and G, and walk against IID).

P1.2.5 reports many exploratory 95% seed x image bootstrap intervals, uncorrected. This script does not recast them as
tests or change any verdict. It asks which headline leads would survive a correction, reported beside the uncorrected
reads. Each family is corrected on its own: Benjamini-Hochberg (BH) at q = 0.05 and q = 0.10 (false discovery rate),
and Holm at alpha = 0.05 (family-wise error) for comparison.

Families (every read in a family is two-sided, so each family's sidedness is consistent):

- F1, the wider panel: 15 size tasks x {linear, kNN}, end of drive minus the frozen floor, on eight drives
  (partF_p125_sizes.json, partF_p121_sizes.json, partG_sizes.json). Pooled over drives (primary), and also one family
  per drive (secondary).
- F2, regime windows: every window in partF_p125_gate.json and partF_p121_gate.json (tracking, forgetting, pooled_late,
  and the weather / night-weather windows), on {linear, kNN}.
- F3, schedules: every window in partF3_windows.json (tracking, forgetting, pooled_late, refresh, after_refresh,
  early_freeze) x {linear, kNN, ft10, ft100}. F3's tracking / forgetting / pooled_late windows on the linear and kNN
  rungs re-read F2's gate-task windows on the same drives, so the two families overlap.
- WI, walk minus IID: walk_iid_label.json's frozen rungs (seven drives x two gate tasks x {linear, kNN}), plus the
  fine-tune rungs where the IID ends carry a valid fine-tune read: P1.2.1's MAE from walk_iid_label.json, and the
  40-draw re-reads for P1.2.1's hybrid (../P1.2.1/draws.json, je_walk_minus_iid) and the 9e-5 recipe
  (draws_9e-5.json, walk_minus_iid; its label_logic_40_draws key holds the labels only). The 40-draw reads replace
  walk_iid_label.json's three-draw read of the hybrid's fine-tunes. Also reported one-sided (a loss), the direction the
  label reads.
- G, the protections ablation: partG.json `recipe`, protected minus unprotected at 3e-5, every checkpoint, six tasks,
  {linear, kNN, ft10, ft100}, minus the four end-of-drive gate-task linear contrasts already Holm-tested in the doc.
  Also reported with the `cls` readouts (knn@cls, linear@cls) added.

P-values. Where an artifact gives a bootstrap tail, it is used: partF3_windows.json and partG.json carry p_one_sided,
the add-one share of resamples with delta <= 0 (n_boot = 4000); draws.json files carry p_no_gain, the plain share
(converted to add-one). The opposite tail is 1 - p + 1/(B + 1), and the two-sided p is twice the smaller tail, capped
at 1. Where an artifact gives only delta and a 95% interval (F1, F2, the frozen walk - IID rungs), the two-sided p is a
normal approximation: z = delta / ((hi - lo) / 3.92), p = 2 * (1 - Phi(|z|)). On F3 and G, where both exist, the
approximation is checked against the bootstrap p (the agreement is written to the output).

"Uncorrected" counts reads with p < 0.05. The doc's own criterion, an interval excluding zero, is counted beside it.
Writes fdr_check.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.5/fdr_check.py
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
B = 4000
SIZE_FILES = {"p125": "partF_p125_sizes.json", "p121": "partF_p121_sizes.json", "G": "partG_sizes.json"}
GATE_FILES = {"p125": "partF_p125_gate.json", "p121": "partF_p121_gate.json"}
REGIME_WINDOWS = ("tracking", "forgetting", "pooled_late")
HOLM_TESTED = {("end", "scene", "linear"), ("end", "presence_cell:traffic light", "linear")}

Read = dict[str, Any]


def load(name: str) -> Any:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def p_normal(delta: float, lo: float, hi: float, side: str = "two") -> float:
    """P-value from a 95% interval by a normal approximation; ``side`` is ``two`` or ``less`` (a loss)."""
    z = delta / ((hi - lo) / 3.92)
    if side == "less":
        return 0.5 * math.erfc(-z / math.sqrt(2))
    return math.erfc(abs(z) / math.sqrt(2))


def p_boot(p_le: float, side: str = "two") -> float:
    """P-value from an add-one bootstrap share of resamples with delta <= 0."""
    p_ge = min(1.0, 1.0 - p_le + 1.0 / (B + 1))
    if side == "less":
        return p_ge
    return min(1.0, 2.0 * min(p_le, p_ge))


def read(rid: str, delta: float, lo: float, hi: float, p: float, source: str, **extra: Any) -> Read:
    return {
        "id": rid,
        "delta": round(100 * delta, 2),
        "lo": round(100 * lo, 2),
        "hi": round(100 * hi, 2),
        "p": p,
        "p_source": source,
        "ci_excludes_zero": lo > 0 or hi < 0,
        **extra,
    }


def bh(ps: list[float], q: float) -> list[bool]:
    """Benjamini-Hochberg step-up rejections."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    k = max((r + 1 for r, i in enumerate(order) if ps[i] <= (r + 1) * q / m), default=0)
    rej = [False] * m
    for r in range(k):
        rej[order[r]] = True
    return rej


def bh_adjusted(ps: list[float]) -> list[float]:
    """BH-adjusted p-values (q-values)."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [1.0] * m
    running = 1.0
    for r in range(m - 1, -1, -1):
        i = order[r]
        running = min(running, ps[i] * m / (r + 1))
        adj[i] = running
    return adj


def holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down rejections."""
    m = len(ps)
    rej = [False] * m
    for r, i in enumerate(sorted(range(m), key=lambda i: ps[i])):
        if ps[i] > alpha / (m - r):
            break
        rej[i] = True
    return rej


def correct(reads: list[Read], key: str = "p") -> dict[str, Any]:
    """Annotate reads with BH / Holm outcomes under ``key``; return the family's counts."""
    ps = [r[key] for r in reads]
    b05, b10, h05, adj = bh(ps, 0.05), bh(ps, 0.10), holm(ps), bh_adjusted(ps)
    for r, a, x, y, z in zip(reads, adj, b05, b10, h05, strict=True):
        r["q_bh"], r["bh05"], r["bh10"], r["holm05"] = a, x, y, z
    return {
        "n_reads": len(reads),
        "uncorrected_p05": sum(p < 0.05 for p in ps),
        "ci_excludes_zero": sum(r["ci_excludes_zero"] for r in reads),
        "expected_by_chance": round(0.05 * len(reads), 1),
        "bh05": sum(b05),
        "bh10": sum(b10),
        "holm05": sum(h05),
        "largest_p_kept_bh05": max((p for p, x in zip(ps, b05, strict=True) if x), default=None),
        "largest_p_kept_bh10": max((p for p, x in zip(ps, b10, strict=True) if x), default=None),
    }


def family_f1() -> list[Read]:
    out = []
    for tag, name in SIZE_FILES.items():
        j = load(name)
        for arm, tasks in j["arms"].items():
            for task in j["read"]:
                for rung in ("linear", "knn"):
                    e = tasks[task][rung]["curve"]["all"]["end"]
                    p = p_normal(e["delta"], e["lo"], e["hi"])
                    out.append(read(f"{tag}:{arm}|{task}|{rung}", e["delta"], e["lo"], e["hi"], p, "normal"))
    return out


def family_f2() -> list[Read]:
    out = []
    for tag, name in GATE_FILES.items():
        for arm, tasks in load(name)["arms"].items():
            for task, cell in tasks.items():
                for rung in ("linear", "knn"):
                    for win, v in cell[rung]["windows"].items():
                        if not v or "delta" not in v:
                            continue
                        p = p_normal(v["delta"], v["lo"], v["hi"])
                        kind = "regime" if win in REGIME_WINDOWS else "weather"
                        rid = f"{tag}:{arm}|{task}|{rung}|{win}"
                        out.append(read(rid, v["delta"], v["lo"], v["hi"], p, "normal", kind=kind))
    return out


def family_f3() -> list[Read]:
    out = []
    for arm, tasks in load("partF3_windows.json")["drives"].items():
        for task, rungs in tasks.items():
            for rung, wins in rungs.items():
                for win, v in wins.items():
                    p = p_boot(v["p_one_sided"])
                    pn = p_normal(v["delta"], v["lo"], v["hi"])
                    out.append(
                        read(f"{arm}|{task}|{rung}|{win}", v["delta"], v["lo"], v["hi"], p, "bootstrap", p_normal=pn)
                    )
    return out


def family_wi(side: str) -> list[Read]:
    out = []
    for arm, v in load("walk_iid_label.json").items():
        for task in ("scene", "presence_cell:traffic light"):
            for rung, c in v[task]["rungs"].items():
                if rung.startswith("ft") and arm != "mae_p121":
                    continue  # the hybrid's fine-tunes are read at 40 draws below
                lo, hi = c["ci95"]
                p = p_normal(c["delta"], lo, hi, side)
                out.append(read(f"{arm}|{task}|{rung}", c["delta"], lo, hi, p, "normal"))
    draws = {
        "mae_init_je_p121": load("../P1.2.1/draws.json")["je_walk_minus_iid"],
        "dino_init_simsiam_9e-5": load("draws_9e-5.json")["walk_minus_iid"],
    }
    for arm, cells in draws.items():
        for key, by_draws in cells.items():
            task, rung = key.split("|")
            c = by_draws["40"]
            p_le = (c["p_no_gain"] * B + 1) / (B + 1)
            lo, hi = c["ci95"]
            rid = f"{arm}|{task}|{rung}"
            out.append(read(rid, c["delta"], lo, hi, p_boot(p_le, side), "bootstrap_40_draws"))
    return out


def family_g(with_cls: bool) -> list[Read]:
    rungs = ("linear", "knn", "ft10", "ft100") + (("linear@cls", "knn@cls") if with_cls else ())
    out = []
    for arm, r in load("partG.json")["recipe"].items():
        for ck, tasks in r["points"].items():
            for task, cells in tasks.items():
                for rung, v in cells.items():
                    if rung not in rungs or not v or (ck, task, rung) in HOLM_TESTED:
                        continue
                    p, pn = p_boot(v["p_one_sided"]), p_normal(v["delta"], v["lo"], v["hi"])
                    out.append(
                        read(f"{arm}|{ck}|{task}|{rung}", v["delta"], v["lo"], v["hi"], p, "bootstrap", p_normal=pn)
                    )
    return out


# Headline leads: (family, read id, the doc's stated delta in points).
SUB = ":0:0.005102"
LEADS: dict[str, list[tuple[str, float]]] = {
    "F1": [
        ("p125:mae_je|presence_cell:pedestrian|linear", 3.3),
        (f"p125:mae_je|size_cell:pedestrian{SUB}|linear", 4.6),
        (f"p125:mae_je|size_cell:truck{SUB}|linear", 6.0),
        (f"p125:mae_je|size_cell:bus{SUB}|linear", 4.9),
        ("p125:mae_je|presence_cell:rider|linear", 4.5),
        ("p121:je|presence_cell:pedestrian|linear", 3.3),
        (f"p121:je|size_cell:pedestrian{SUB}|linear", 4.0),
        (f"p121:je|size_cell:truck{SUB}|linear", 5.4),
        (f"p121:je|size_cell:bus{SUB}|linear", 6.0),
        ("p121:je|presence_cell:rider|linear", 5.7),
        (f"G:dino_simsiam_np|size_cell:traffic sign{SUB}|linear", 3.1),
        (f"G:dino_simsiam_np|size_cell:pedestrian{SUB}|linear", 3.6),
        (f"G:dino_simsiam_np|size_cell:truck{SUB}|linear", 3.7),
    ],
    "F2": [
        ("p125:dino_dino|scene|knn|forgetting", 0.9),
        ("p125:dino_simsiam|scene|knn|forgetting", -2.7),
        ("p125:dino_simsiam|scene|knn|pooled_late", -2.5),
        ("p125:dino_simsiam|weather|knn|forgetting", -6.2),
        ("p125:mae_je|scene|knn|tracking", -4.9),
        ("p125:mae_je|scene|knn|pooled_late", -2.2),
        ("p125:mae_je|weather|knn|forgetting", -3.6),
        ("p121:je|scene|knn|tracking", -5.7),
        ("p121:je|scene|knn|forgetting", -3.8),
        ("p121:je|scene|knn|pooled_late", -4.3),
        ("p121:mae|presence_cell:traffic light|linear|tracking", -2.2),
        ("p125:mae_je|presence_cell:bus|knn|weather_snowy", 14.2),
    ],
    "F3": [
        ("dino_simsiam_p9e-5|scene|linear|tracking", 2.7),
        ("dino_simsiam_p9e-5|scene|ft10|tracking", 4.2),
        ("dino_simsiam_p9e-5|scene|ft10|refresh", 5.4),
        ("dino_simsiam_np|scene|linear|refresh", 3.2),
        ("dino_simsiam_p9e-5|scene|linear|early_freeze", 2.0),
        ("mae_je_np|scene|linear|early_freeze", 1.6),
        ("dino_simsiam_np|scene|linear|early_freeze", 1.8),
        ("mae_je|scene|knn|early_freeze", -3.3),
        ("dino_simsiam|scene|knn|early_freeze", -3.0),
        ("dino_simsiam_p9e-5|scene|knn|early_freeze", -5.7),
        ("mae_je_np|scene|knn|early_freeze", -3.7),
        ("dino_simsiam_np|scene|knn|early_freeze", -4.7),
        ("p121_mae_je|scene|knn|early_freeze", -4.2),
        ("p121_mae|scene|knn|early_freeze", -1.6),
        ("mae_je|scene|ft100|forgetting", -1.1),
        ("dino_simsiam|scene|ft100|forgetting", -1.4),
        ("dino_simsiam_p9e-5|scene|ft100|forgetting", -1.7),
        ("dino_simsiam_np|scene|ft100|forgetting", -2.5),
    ],
    "WI": [
        ("dino_init_simsiam_9e-5|scene|knn", -3.8),
        ("mae_init_je_protected|scene|knn", -1.9),
        ("mae_init_je_unprotected|scene|knn", -2.9),
        ("mae_init_je_unprotected|presence_cell:traffic light|knn", -1.8),
        ("mae_init_je_p121|scene|knn", -3.0),
        ("mae_init_je_p121|scene|ft10", -2.4),
    ],
    "G": [
        ("dino_simsiam_np|end|large_cell:car,bus,truck:0.02|linear", 3.5),
        ("mae_je_np|end|large_cell:car,bus,truck:0.02|linear", 2.9),
        ("dino_simsiam_np|end|weather|linear", 2.5),
        ("dino_simsiam_np|end|scene|knn", 10.6),
        ("mae_je_np|end|scene|knn", 4.3),
        ("dino_simsiam_np|end|scene|ft10", 8.0),
        ("dino_simsiam_np|end|scene|ft100", 5.9),
        ("mae_je_np|end|scene|ft10", 2.5),
        ("mae_je_np|end|scene|ft100", 2.7),
        ("dino_simsiam_np|t00846|scene|linear", 1.4),
        ("mae_je_np|t01269|presence_cell:traffic light|linear", -1.7),
        ("dino_simsiam_np|t00100|scene|knn", 1.8),
        ("dino_simsiam_np|t00423|scene|knn", 9.0),
        ("dino_simsiam_np|t01269|scene|knn", 11.7),
    ],
}


def leads(fam: str, reads: list[Read]) -> list[dict[str, Any]]:
    by_id = {r["id"]: r for r in reads}
    out = []
    for rid, doc in LEADS[fam]:
        r = by_id[rid]
        keys = ("delta", "lo", "hi", "p", "q_bh", "bh05", "bh10", "holm05")
        out.append(
            {"id": rid, "doc_delta": doc, "matches_doc": abs(r["delta"] - doc) <= 0.051} | {k: r[k] for k in keys}
        )
    return out


def f1_tally(reads: list[Read]) -> dict[str, dict[str, list[int]]]:
    """Per drive and rung: [gains, losses] by interval, and by BH 0.05 within the pooled family."""
    tally: dict[str, dict[str, list[int]]] = {}
    for r in reads:
        drive, _, rung = r["id"].split("|")
        t = tally.setdefault(drive, {}).setdefault(rung, [0, 0, 0, 0])
        up = r["delta"] > 0
        if r["ci_excludes_zero"]:
            t[0 if up else 1] += 1
        if r["bh05"]:
            t[2 if up else 3] += 1
    return tally


def approx_check(reads: list[Read]) -> dict[str, Any]:
    """Agreement of the normal approximation with the bootstrap p, at p < 0.05."""
    agree = Counter((r["p"] < 0.05, r["p_normal"] < 0.05) for r in reads)
    ratio = sorted(r["p_normal"] / r["p"] for r in reads if r["p"] < 0.05)
    return {
        "both_sig": agree[(True, True)],
        "boot_only": agree[(True, False)],
        "normal_only": agree[(False, True)],
        "median_ratio_normal_over_boot_where_sig": ratio[len(ratio) // 2] if ratio else None,
        # The bootstrap p floors at 2 / (B + 1) two-sided, above Holm's first threshold on these families, so Holm
        # cannot reject on it; the counts under the normal approximation show what Holm gives without that floor.
        "counts_under_normal_p": correct([dict(r) for r in reads], key="p_normal"),
    }


def slim(reads: list[Read]) -> list[Read]:
    """Keep only reads with p < 0.10, sorted by p, to keep the artifact small."""
    return sorted((r for r in reads if r["p"] < 0.10), key=lambda r: r["p"])


def sig4(o: Any) -> Any:
    """Round every float to four significant digits for the written artifact."""
    if isinstance(o, dict):
        return {k: sig4(v) for k, v in o.items()}
    if isinstance(o, list):
        return [sig4(v) for v in o]
    if isinstance(o, float):
        return float(f"{o:.4g}")
    return o


def main() -> None:
    out: dict[str, Any] = {
        "note": (
            "Multiple-comparisons sensitivity check on P1.2.5's exploratory reads; see fdr_check.py's docstring. "
            "Deltas in points. Two-sided p unless stated. 'reads' lists only reads with p < 0.10."
        ),
        "families": {},
    }
    fams = out["families"]

    f1 = family_f1()
    fams["F1"] = {"sides": "two", "p_source": "normal approximation", "counts": correct(f1)}
    fams["F1"]["leads"] = leads("F1", f1)
    fams["F1"]["tally_gains_losses_ci_then_bh05"] = f1_tally(f1)
    per_drive = {}
    for drive in sorted({r["id"].split("|")[0] for r in f1}):
        sub = [dict(r) for r in f1 if r["id"].startswith(drive + "|")]
        per_drive[drive] = correct(sub)
        per_drive[drive]["leads_bh05_bh10"] = {
            rid: [r["bh05"], r["bh10"]] for rid, _ in LEADS["F1"] for r in sub if r["id"] == rid
        }
    fams["F1"]["per_drive_families"] = per_drive
    fams["F1"]["reads"] = slim(f1)

    f2 = family_f2()
    fams["F2"] = {"sides": "two", "p_source": "normal approximation", "counts": correct(f2)}
    fams["F2"]["by_kind_within_family"] = {
        k: {"n": sum(r["kind"] == k for r in f2), "bh05": sum(r["bh05"] for r in f2 if r["kind"] == k)}
        for k in ("regime", "weather")
    }
    fams["F2"]["leads"] = leads("F2", f2)
    fams["F2"]["reads"] = slim(f2)

    f3 = family_f3()
    fams["F3"] = {"sides": "two", "p_source": "bootstrap p_one_sided, two-sided", "counts": correct(f3)}
    fams["F3"]["normal_approx_check"] = approx_check(f3)
    fams["F3"]["leads"] = leads("F3", f3)
    fams["F3"]["reads"] = slim(f3)

    wi = family_wi("two")
    fams["WI"] = {
        "sides": "two",
        "p_source": "normal approximation (frozen rungs, P1.2.1 MAE fine-tunes); bootstrap at 40 draws (fine-tunes)",
        "counts": correct(wi),
    }
    fams["WI"]["leads"] = leads("WI", wi)
    wi1 = family_wi("less")
    fams["WI"]["one_sided_loss"] = {"counts": correct(wi1), "leads": leads("WI", wi1)}
    fams["WI"]["reads"] = slim(wi)

    g = family_g(with_cls=False)
    fams["G"] = {
        "sides": "two",
        "p_source": "bootstrap p_one_sided, two-sided",
        "excluded_holm_tested": sorted("|".join(k) for k in HOLM_TESTED),
        "counts": correct(g),
    }
    fams["G"]["normal_approx_check"] = approx_check(g)
    fams["G"]["leads"] = leads("G", g)
    g_cls = family_g(with_cls=True)
    fams["G"]["with_cls_readouts"] = {"counts": correct(g_cls), "leads": leads("G", g_cls)}
    fams["G"]["reads"] = slim(g)

    path = HERE / "fdr_check.json"
    path.write_text(json.dumps(sig4(out), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    for name, f in fams.items():
        c = f["counts"]
        print(
            f"{name}: n={c['n_reads']} unc={c['uncorrected_p05']} ci={c['ci_excludes_zero']} "
            f"bh05={c['bh05']} bh10={c['bh10']} holm={c['holm05']}"
        )


if __name__ == "__main__":
    main()
