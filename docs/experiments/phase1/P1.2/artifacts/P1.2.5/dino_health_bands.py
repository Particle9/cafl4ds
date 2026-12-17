"""DINO's objective, read against healthy bands: is the label-free panel a calibrated collapse reader? (P1.2.5, Part E).

Part E's bar asked the health signals and the canary to fire on two forced-collapse switches (centring off, sharpening
off). On DINO's objective a healthy drive's projector RankMe itself falls with the learning rate, so fixed thresholds
false-alarm. This reads the switches the way P1.1.4's label reads a drive: against healthy bands fitted on healthy
drives of the same recipe.

Data (every drive logs the JE health vector every 25 steps, 69 readings over the 1,692-step pass; ``corpus/health.csv``,
``arm == live``). All on the protected recipe, DINO's objective, DINO init, lr 9e-5:

* healthy walks: the confirmation walk ``drive/dino_dino_walk`` (seeds 1-5) and Part E's unswitched full drive
  ``drive/dino_dino_lr9e-5`` (seed 0, the switched drives' twin: same seed, same image order);
* healthy IID drives: ``drive/dino_dino_iid`` (seeds 1-3);
* forced collapse: ``partE/nocenter_full`` (centring off) and ``partE/nosharpen_full`` (sharpening off), seed 0;
* descriptive only: the 600-step drives ``partE/hi/{dino,nocenter,nosharpen}_lr{3e-4,1e-3}`` (25 readings), read
  against the 9e-5 bands restricted to their steps. No band is fitted across learning rates.

Band method: P1.1.4's, by its own code (``cafl4ds.reading_protocol``), which applies to label-free signals unchanged.
Per instrument and reading, the band centre is the healthy drives' mean; the scale is a local SD of the leave-one-out
residuals, pooled over the drives and +-8 neighbouring readings, floored at 0.25 of the drive-wide SD; ``z`` is the
residual in the harmful direction over that scale. RankMe is one-sided (a fall is harm); uniformity has no registered
direction and is read two-sided, as in P1.1.4 (the sign of each excursion is recorded). The label-free signals are read
raw; the canary is smoothed over 5 readings and read pooled plus per time-of-day stratum. A threshold on the max ``z``
over the drive is set by a Gumbel law fitted to the healthy drives' leave-one-out maxima, alpha = 0.05, floored at the
largest healthy maximum. Two thresholds are read: per signal (a panel of one, for per-signal rates) and per panel,
P1.1.4's shared threshold (label-free: the three signals here; canary kNN; canary linear).

Band pools: ``walk`` (primary): the six healthy walks (confirmation seeds 1-5 and the twin), the switched drives'
matched order. ``pooled`` (sensitivity): all nine healthy drives, walks and IID. Each pool is also read with projector
uniformity one-sided, a rise toward 0 as harm (``*_uniformity_one_sided``; not P1.1.4's setting).

Scoring:

* Quiet on healthy: each pool member is scored against bands *and* threshold recalibrated without it (a full replay, as
  ``leave_one_out_fired``); healthy drives outside the pool (the IID drives under ``walk``) against the full pool's.
  False-alarm rate per signal and panel, with a Wilson interval.
* Fires on collapse: the switched drives against the full pool's bands; per signal the first step over threshold, the
  share of readings over it from then on, whether it stays out to the end, and the final ``z``.

Writes ``dino_health_bands.json`` beside this file; run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.5/dino_health_bands.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cafl4ds import reading_protocol as rp
from cafl4ds.null_envelope import read_corpus

ROOT = Path("outputs/p125")
OUT = Path(__file__).with_suffix(".json")
ALPHA = 0.05
SPAN, FLOOR, CANARY_WINDOW = 8, 0.25, 5  # P1.1.4's settings on P1.2.5's 25-step corpora

LABEL_FREE = ["rankme_proj", "uniformity_proj", "rankme"]
STRATA = ["", "_daytime", "_dawn_dusk", "_night"]
PANELS = {
    "label_free": LABEL_FREE,
    "canary_knn": [f"knn_acc{s}" for s in STRATA],
    "canary_linear": [f"linear_acc{s}" for s in STRATA],
}
SIGNALS = [s for p in PANELS.values() for s in p]
SETTINGS = {
    s: {"window": 1 if s in LABEL_FREE else CANARY_WINDOW, "span": SPAN, "floor": FLOOR, "transform": "none"}
    for s in SIGNALS
}

WALKS = [("drive/dino_dino_walk", k) for k in (1, 2, 3, 4, 5)] + [("drive/dino_dino_lr9e-5", 0)]
IIDS = [("drive/dino_dino_iid", k) for k in (1, 2, 3)]
SWITCHED = {"centring_off": ("partE/nocenter_full", 0), "sharpening_off": ("partE/nosharpen_full", 0)}
HI = {f"{n}_lr{lr}": (f"partE/hi/{n}_lr{lr}", 0) for lr in ("3e-4", "1e-3") for n in ("dino", "nocenter", "nosharpen")}


def load(run: str, seed: int) -> dict[str, np.ndarray]:
    """One drive's live readings: ``step`` and every signal, ordered by step."""
    rows = [r for r in read_corpus(ROOT / run / "corpus" / "health.csv") if r.get("arm") == "live"]
    rows = sorted((r for r in rows if int(r["seed"]) == seed), key=lambda r: float(r["step"]))
    if not rows:
        raise FileNotFoundError(f"{run} seed {seed}: no live rows")
    out = {"step": np.array([float(r["step"]) for r in rows])}
    for s in SIGNALS:
        out[s] = np.array([float(r[s]) if r.get(s) not in (None, "") else math.nan for r in rows])
    return out


def name(run: str, seed: int) -> str:
    """A drive's key: ``<run>:s<seed>``."""
    return f"{run}:s{seed}"


def signed_z(traj: np.ndarray, b: rp.Bands) -> np.ndarray:
    """``z`` before the two-sided fold (positive = the harmful side for one-sided rules; raw sign for two-sided)."""
    x = rp.apply_transform(traj, b.transform) - b.mean
    r = np.where(np.isnan(x), np.nan, rp.trailing_mean(x, b.window))
    return r / (b.sd * rp.smoothing_profile(b.rho, b.window, r.shape[-1]))


def calibrate(pool: list[dict[str, np.ndarray]]) -> dict[str, dict[str, rp.Bands]]:
    """Per-signal rules (a panel of one each) and P1.1.4's per-panel rules, both on ``pool``."""
    per_signal = {s: rp.calibrate(np.stack([d[s] for d in pool]), s, alpha=ALPHA, **SETTINGS[s]) for s in SIGNALS}
    per_panel = {}
    for sigs in PANELS.values():
        per_panel.update(rp.calibrate_panel({s: np.stack([d[s] for d in pool]) for s in sigs}, SETTINGS, ALPHA))
    return {"signal": per_signal, "panel": per_panel}


def score(drive: dict[str, np.ndarray], rules: dict[str, dict[str, rp.Bands]], steps: np.ndarray) -> dict[str, Any]:
    """One drive against both rule sets: per signal its call (with first step) and per panel whether any fired."""
    # A short drive's final reading falls one step before the grid's (599 against 600): matched to it.
    idx = np.minimum(np.searchsorted(steps, drive["step"]), len(steps) - 1)
    if np.abs(steps[idx] - drive["step"]).max() > 1:
        raise ValueError("drive's steps are not on the bands' grid")
    out: dict[str, Any] = {}
    for kind, rules_k in rules.items():
        sig = {}
        for s in SIGNALS:
            b = rules_k[s].restrict(idx) if len(idx) != len(steps) else rules_k[s]
            z = rp.zscores(drive[s], b)
            over = np.nan_to_num(z, nan=-np.inf) > b.threshold
            c = rp.call(drive[s], b)
            first = c["first"]
            after = over[first:] if first is not None else over[:0]
            sz = signed_z(drive[s], b)
            band_lo = b.mean - b.threshold * b.sd
            band_hi = b.mean + b.threshold * b.sd
            sig[s] = {
                "fired": c["fired"],
                "first_step": int(drive["step"][first]) if first is not None else None,
                "frac_over_after_first": float(after.mean()) if after.size else None,
                "stays_out": bool(after.size and after.all()),
                "out_at_end": bool(over[-1]),
                "max_z": round(c["max_z"], 3),
                "final_z": round(c["final_z"], 3),
                "sign_at_first": None if first is None else int(np.sign(sz[first])),
                "threshold": round(b.threshold, 3),
                "end_value": round(float(drive[s][-1]), 4),
                "end_band": [round(float(band_lo[-1]), 4), round(float(band_hi[-1]), 4)],
            }
        panels = {p: any(sig[s]["fired"] for s in sigs) for p, sigs in PANELS.items()}
        out[kind] = {"signals": sig, "panels": panels}
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    """Wilson 95% interval on ``k`` of ``n``."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def false_alarm_rates(members: dict[str, Any]) -> dict[str, Any]:
    """Per signal and panel, how many of ``members`` (scored healthy drives) fired, with a Wilson interval."""
    rates: dict[str, Any] = {}
    for kind in ("signal", "panel"):
        rates[kind] = {}
        for s in SIGNALS:
            fired = [h[kind]["signals"][s]["fired"] for h in members.values()]
            rates[kind][s] = {
                "fired": int(sum(fired)),
                "of": len(fired),
                "wilson95": wilson(int(sum(fired)), len(fired)),
            }
        if kind == "panel":
            for p in PANELS:
                fired = [h[kind]["panels"][p] for h in members.values()]
                rates[kind][f"panel:{p}"] = {
                    "fired": int(sum(fired)),
                    "of": len(fired),
                    "wilson95": wilson(int(sum(fired)), len(fired)),
                }
    return rates


def read_pool(pool_ids: list[tuple[str, int]], others: list[tuple[str, int]], drives: dict) -> dict[str, Any]:
    """Healthy leave-one-out + out-of-pool scores, false-alarm rates, then the switched and 600-step drives."""
    steps = drives[name(*pool_ids[0])]["step"]
    for i in pool_ids + others + list(SWITCHED.values()):
        if not np.array_equal(drives[name(*i)]["step"], steps):
            raise ValueError(f"{name(*i)} is not on the 9e-5 grid")
    healthy = {}
    for i in pool_ids:
        rules = calibrate([drives[name(*j)] for j in pool_ids if j != i])
        healthy[name(*i)] = {"scored": "leave-one-out", **score(drives[name(*i)], rules, steps)}
    full = calibrate([drives[name(*j)] for j in pool_ids])
    for i in others:
        healthy[name(*i)] = {"scored": "against the full pool", **score(drives[name(*i)], full, steps)}

    rates = false_alarm_rates(healthy)
    rates_walks = false_alarm_rates({k: v for k, v in healthy.items() if "iid" not in k})

    switched = {k: score(drives[name(*v)], full, steps) for k, v in SWITCHED.items()}
    order = {}
    for k, v in switched.items():
        f = {s: v["signal"]["signals"][s]["first_step"] for s in LABEL_FREE}
        proj = [f[s] for s in ("rankme_proj", "uniformity_proj") if f[s] is not None]
        order[k] = {
            "first_step": f,
            "projector_before_backbone": (
                None if not proj else (True if f["rankme"] is None else min(proj) < f["rankme"])
            ),
        }
    hi = {k: score(drives[name(*v)], full, steps) for k, v in HI.items() if name(*v) in drives}
    thresholds = {kind: {s: round(full[kind][s].threshold, 3) for s in SIGNALS} for kind in full}
    return {
        "pool": [name(*i) for i in pool_ids],
        "thresholds": thresholds,
        "false_alarms": rates,
        "false_alarms_walks_only": rates_walks,
        "healthy": healthy,
        "switched": switched,
        "temporal_order_per_signal_rule": order,
        "hi_lr_descriptive": hi,
    }


def main() -> None:
    """Load the drives, read every pool, write the JSON and print a digest."""
    ids = WALKS + IIDS + list(SWITCHED.values())
    drives = {name(*i): load(*i) for i in ids}
    for v in HI.values():
        if (ROOT / v[0] / "corpus" / "health.csv").is_file():
            drives[name(*v)] = load(*v)
    out = {
        "note": (
            "DINO-init DINO, protected recipe, lr 9e-5: health signals read against P1.1.4-style healthy bands "
            "(cafl4ds.reading_protocol; span 8, floor 0.25, alpha 0.05, canary window 5). Per-signal and per-panel "
            "thresholds; healthy drives scored leave-one-out; switched drives against the full pool. See the docstring."
        ),
        "steps": [int(x) for x in drives[name(*WALKS[0])]["step"]],
        "end_values": {
            k: {s: round(float(d[s][-1]), 4) for s in LABEL_FREE + ["knn_acc", "linear_acc"]} for k, d in drives.items()
        },
        "start_values": {
            k: {s: round(float(d[s][0]), 4) for s in LABEL_FREE + ["knn_acc", "linear_acc"]} for k, d in drives.items()
        },
        "pools": {
            "walk": read_pool(WALKS, IIDS, drives),
            "pooled": read_pool(WALKS + IIDS, [], drives),
        },
    }
    # Sensitivity: projector uniformity read one-sided, a rise (toward 0, less uniform) as harm -- collapse's direction.
    # Not P1.1.4's setting (it has no registered direction there); bands and thresholds are recalibrated under it.
    rp._DIRECTION["uniformity_proj"] = 1  # noqa: SLF001 -- a scoped override for this read only
    try:
        out["pools"]["walk_uniformity_one_sided"] = read_pool(WALKS, IIDS, drives)
        out["pools"]["pooled_uniformity_one_sided"] = read_pool(WALKS + IIDS, [], drives)
    finally:
        del rp._DIRECTION["uniformity_proj"]  # noqa: SLF001
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for pn, p in out["pools"].items():
        print(f"== pool {pn} ({len(p['pool'])} drives); thresholds per signal: {p['thresholds']['signal']}")
        for kind in ("signal", "panel"):
            print(
                f"  false alarms [{kind}]:", {s: f"{r['fired']}/{r['of']}" for s, r in p["false_alarms"][kind].items()}
            )
        for k, v in p["switched"].items():
            for kind in ("signal", "panel"):
                print(
                    f"  {k} [{kind}]",
                    {
                        s: (x["first_step"], x["stays_out"], x["final_z"])
                        for s, x in v[kind]["signals"].items()
                        if s in LABEL_FREE or s in ("knn_acc", "linear_acc")
                    },
                    v[kind]["panels"],
                )
        print("  order:", p["temporal_order_per_signal_rule"])


if __name__ == "__main__":
    main()
