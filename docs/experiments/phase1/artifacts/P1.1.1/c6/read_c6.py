"""P1.1 audit C6: does a forced collapse undo under the recovery pass as fast as the walk's compression?

Reads only the promoted corpora (this directory, and ``../recover`` and ``../reading_report.json`` for the walk), and
writes ``c6_report.json`` beside this file. Run from the repo root: ``uv run python -I <this file>``.

For each instrument, the gap to the control is read on windows, since single readings jitter (projector RankMe ~±1):
the start gap over the 5 readings before the saved state (the walk: its night-block end gap, the last 8 readings), then
the mean gap over recovery steps 8-12 and 48-52. "Closed" is 1 - gap@8-12 / start gap. The pre-registered bar: collapse
"undoes as fast" if it closes at least 75% on both projector RankMe and uniformity. The single-reading form (recovery
step 0 -> step 10) is reported too.
"""

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = (0, 1, 2)
LENSES = ("rankme_proj", "uniformity_proj")
# The dial branch's readings just before each saved state (step 118 is a skipped 1-frame batch).
STATE_WINDOWS = {"step00100": range(95, 100), "final": range(113, 118)}
BAR = 0.75


def load(run: Path) -> dict[int, dict[int, dict[str, str]]]:
    """Live-arm health rows of one promoted run, as ``{seed: {step: row}}``."""
    out: dict[int, dict[int, dict[str, str]]] = {}
    with open(run / "health.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("arm", "live") == "live":
                out.setdefault(int(row["seed"]), {})[int(float(row["step"]))] = row
    return out


def mean(run: dict, seed: int, steps, key: str) -> float:
    """Mean of ``key`` over the given steps (missing readings skipped)."""
    vals = [float(run[seed][t][key]) for t in steps if t in run[seed] and run[seed][t].get(key) not in (None, "")]
    return statistics.mean(vals)


def compare(start_gap: dict, col: dict, ctl: dict) -> dict:
    """Per lens and seed: start gap, windowed gaps, the closed fraction, and the single-reading form."""
    out = {}
    for key in LENSES:
        per_seed = {}
        for s in SEEDS:
            g0 = start_gap[key][s]
            g10 = mean(col, s, range(8, 13), key) - mean(ctl, s, range(8, 13), key)
            g50 = mean(col, s, range(48, 53), key) - mean(ctl, s, range(48, 53), key)
            r0 = mean(col, s, [0], key) - mean(ctl, s, [0], key)
            r10 = mean(col, s, [10], key) - mean(ctl, s, [10], key)
            per_seed[str(s)] = {
                "start": g0,
                "at_8_12": g10,
                "at_48_52": g50,
                "closed": 1 - g10 / g0,
                "single_reading_closed": 1 - r10 / r0,
            }
        closed = [v["closed"] for v in per_seed.values()]
        out[key] = {"per_seed": per_seed, "median_closed": statistics.median(closed)}
    out["meets_bar"] = all(out[k]["median_closed"] >= BAR for k in LENSES)
    return out


def main() -> None:
    """Score the walk and every collapse state against the bar; write ``c6_report.json``."""
    report: dict = {"bar": BAR, "windows": {"start": "5 readings before the state", "early": "8-12", "late": "48-52"}}
    rev = json.loads((ROOT / "reading_report.json").read_text(encoding="utf-8"))["je"]["reversion"]
    walk_start = {k: {s: rev[k]["blocks"]["night"][s] for s in SEEDS} for k in LENSES}
    report["walk_lr3e-5"] = compare(walk_start, load(ROOT / "recover/je_walk"), load(ROOT / "recover/je_iid"))
    a1, a0 = load(HERE / "dial_iid_alpha1.0_lr1e-4"), load(HERE / "dial_iid_alpha0.0_lr1e-4")
    # Sanity check against the original dial: seed-mean RankMe over the last 8 readings (steps 110-117).
    report["dial_end_state"] = {
        f"alpha{a}": {k: statistics.mean(mean(run, s, range(110, 118), k) for s in SEEDS) for k in ("rankme_proj", "rankme")}
        for a, run in (("1.0", a1), ("0.0", a0))
    }
    for state, steps in STATE_WINDOWS.items():
        start = {k: {s: mean(a1, s, steps, k) - mean(a0, s, steps, k) for s in SEEDS} for k in LENSES}
        for lr, prefix in (("3e-5", "recover"), ("1e-4", "recover_lr1e-4")):
            col = load(HERE / f"{prefix}_alpha1.0_{state}")
            ctl = load(HERE / f"{prefix}_alpha0.0_{state}")
            report[f"alpha1_{state}_lr{lr}"] = compare(start, col, ctl)
    (HERE / "c6_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, res in report.items():
        if isinstance(res, dict) and "meets_bar" in res:
            meds = ", ".join(f"{k} {res[k]['median_closed']:.0%}" for k in LENSES)
            print(f"{name:28} median closed: {meds}; meets bar: {res['meets_bar']}")


if __name__ == "__main__":
    main()
