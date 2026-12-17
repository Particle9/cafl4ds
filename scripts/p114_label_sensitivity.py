"""P1.1.4 — how much the `degradation` label depends on its definition (three rules, no new runs).

Re-reads Part 1b's drives and Parts 2-3's branches under three adjudication rules:

* ``A`` — P1.1.1's merged canary: the kNN and linear canary channels in one panel (one Gumbel threshold,
  fitted as the others), any canary fire = ``degradation``; the label-free panel alone = ``movement``;
* ``B`` — the rule as reported (:func:`cafl4ds.reading_protocol.adjudicate_split`: the linear canary, or
  the kNN canary with the calibrated fine-tune panel firing at or after the kNN fire), reproduced as a
  check against ``bands_1b.json`` / ``branches.json``;
* ``C`` — ``B``, plus the calibrated fine-tune panel firing on its own (from the drive's first reading,
  a branch's from its start state) = ``degradation``;
* ``C_split`` — ``C`` with the label's two stand-alone routes sharing its error budget: the linear canary
  and the stand-alone fine-tune panel each at ``alpha / 2`` (the kNN route, already a conjunction with a
  fine-tune drop, unchanged); ``B_split`` is the same without the fine-tune route (the split's cost);
* ``C_floor`` — ``C``, the stand-alone fine-tune fire also required to sit ``floor_pts`` (the referee's
  2-point target) below the healthy seeds' mean at a read past the threshold;
* ``C_both`` — both changes;
* ``L`` — one read, one meaning: the linear canary alone labels ``degradation``, a kNN fire alone stays
  ``geometry``, and the fine-tune panel is reported apart as ``trainability`` (its stand-alone fire at
  least ``floor_pts`` deep, as in ``C_floor``), never a route to ``degradation``.

Read on, per arm: the 15 out-of-sample IID drives (leave-one-out over seeds 1-10, fresh 11-15), the 5
walks, and every branch (twin, re-init, noise doses) and the walk from the branch point. Where the
fine-tune panel cannot be read (P1.2.5's IID drives saved only their end, without fine-tunes), ``C``
keeps ``B``'s label and the drive is flagged ``ft_readable: false``. Each reader's Part 2 bar is
re-scored from ``branches.json`` with each rule's called seeds.

Example::

    uv run --extra cpu python scripts/p114_label_sensitivity.py root=outputs \
        out_sensitivity=outputs/p114/label_sensitivity.json
"""

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from threadpoolctl import threadpool_limits

from cafl4ds.null_envelope import checkpoint_steps
from cafl4ds.reading_protocol import adjudicate_split, calibrate_panel, zscores
from scripts.analyze_p114 import FinetunePanel, LadderSet, _first_fire, _load, _loo_calls, _seeds, three_panels
from scripts.analyze_p114_branches import branch_kinds, reader_bar
from scripts.analyze_reading import _finite, _matrix, _settings, read_arm, skipped_steps

logger.remove()
logger.add(sys.stdout, level="INFO")

_ARTIFACTS = Path("docs/experiments/phase1/P1.1/artifacts/P1.1.4")


def label_a(fired: dict[str, bool]) -> str:
    """P1.1.1's merged-canary label: any canary fire is ``degradation``."""
    if fired.get("canary", False):
        return "degradation"
    return "movement" if fired.get("label_free", False) else "quiet"


def label_c(label_b: str, ft_fire: bool | None) -> str:
    """``B``'s label, with a fine-tune panel fire alone also ``degradation`` (``None`` = unreadable: ``B``)."""
    return "degradation" if ft_fire else label_b


def _ft(ft: FinetunePanel, prefix: str, seed: int, after: float, source: LadderSet | None = None) -> bool | None:
    fired = ft.check(prefix, seed, after, source)["calibrated"]
    return None if fired is None else bool(fired)


def ft_alone(
    ft: FinetunePanel, prefix: str, seed: int, after: float, source: LadderSet | None, floor_pts: float
) -> dict[str, Any] | None:
    """The calibrated fine-tune panel on its own: every read past its threshold at or after ``after``.

    Each fire carries its drop in points below the healthy seeds' mean at that read (the seeds the bands
    were fitted on); ``fired_floor`` keeps only fires at least ``floor_pts`` deep. ``None`` = unreadable.
    """
    exclude = seed if prefix == "iid" and source is None else None
    keep = [i for i, s in enumerate(ft.seeds) if s != exclude]
    if len(keep) < 4:  # noqa: PLR2004 — FinetunePanel.check's minimum
        return None
    rules = ft.rules(exclude)
    threshold = float(next(iter(rules.values())).threshold)
    fires, readable = [], False
    for k in ft.keys:
        traj = ft._trajectory(prefix, seed, k, source)  # noqa: SLF001
        if not np.isfinite(traj).any():
            continue
        readable = True
        z = zscores(traj, rules[f"finetune_acc_{k}"])
        drop = 100 * (ft.healthy[k][keep].mean(0) - traj)
        fires += [
            {"key": k, "checkpoint": c, "z": float(z[j]), "drop_pts": float(drop[j])}
            for j, c in enumerate(ft.checkpoints)
            if ft.steps[c] >= after and np.isfinite(z[j]) and z[j] > threshold
        ]
    if not readable:
        return None
    return {
        "threshold": threshold,
        "fires": fires,
        "fired": bool(fires),
        "fired_floor": any(f["drop_pts"] >= floor_pts for f in fires),
    }


def _panels(iid: list[dict[str, Any]], signals: list[str], arbiters: list[str]) -> dict[str, list[str]]:
    """Part 1b's three panels and the merged canary (linear and kNN channels together)."""
    groups = three_panels(iid, signals, arbiters)
    return groups | {"canary": [a for a in arbiters if a in groups["canary_linear"] + groups["canary_knn"]]}


def _fit(
    iid: list[dict[str, Any]], panels: dict[str, list[str]], config: DictConfig, skip: set[int]
) -> dict[str, dict[str, Any]]:
    """Each panel's rules (seeds 1-10) — one dict per panel, since the merged canary reuses channel names."""
    arbiters = list(config.arbiters)
    return {
        name: calibrate_panel(
            {s: _matrix(iid, s, skip) for s in panel}, _settings(panel, arbiters, config), float(config.alpha)
        )
        for name, panel in panels.items()
    }


def _read(
    rows: list[dict[str, Any]], rules: dict[str, dict[str, Any]], grid: list[int], config: DictConfig, skip: set[int]
) -> dict[int, dict[str, Any]]:
    """Per seed: each panel's fire and first step, on the drive's own stretch of the grid."""
    out: dict[int, dict[str, Any]] = {}
    for name, panel_rules in rules.items():
        read = read_arm(rows, panel_rules, grid, list(config.arbiters), skip)
        for seed, entry in read["per_seed"].items():
            calls = entry["calls"]
            firsts = [c["first_step"] for c in calls.values() if c["fired"]]
            out.setdefault(int(seed), {"fired": {}, "first_step": {}})
            out[int(seed)]["fired"][name] = bool(firsts)
            out[int(seed)]["first_step"][name] = min(firsts) if firsts else None
    return out


RULES = ("A", "B", "C", "B_split", "C_split", "C_floor", "C_both", "L")


def _with_ft(label: str, alone: dict[str, Any] | None, key: str) -> str:
    return "degradation" if alone is not None and alone[key] else label


def _labels(  # noqa: PLR0913, PLR0917
    calls: dict[str, Any],
    linear_split: bool,
    fts: tuple[FinetunePanel, FinetunePanel],
    prefix: str,
    seed: int,
    start: float,
    source: LadderSet | None,
    floor_pts: float,
) -> dict[str, Any]:
    """Every rule's label for one drive (``fts`` = the fine-tune panel at ``alpha`` and at ``alpha / 2``)."""
    ft, ft_split = fts
    fired, first = calls["fired"], calls["first_step"]
    three = {p: fired[p] for p in ("label_free", "canary_linear", "canary_knn")}
    drop = None
    if first["canary_knn"] is not None:
        drop = _ft(ft, prefix, seed, float(first["canary_knn"]), source)
    b = adjudicate_split(three, drop)
    b_split = adjudicate_split(three | {"canary_linear": linear_split}, drop)
    alone = ft_alone(ft, prefix, seed, start, source, floor_pts)
    alone_split = ft_alone(ft_split, prefix, seed, start, source, floor_pts)
    ft_fire = None if alone is None else alone["fired"]
    if ft_fire != _ft(ft, prefix, seed, start, source):  # same panel as FinetunePanel.check
        raise RuntimeError(f"ft_alone disagrees with FinetunePanel.check on {prefix} {seed}")
    return {
        "fired": fired | {"canary_linear_split": linear_split},
        "first_step": first,
        "ft_after_knn": drop,
        "ft_fire": ft_fire,
        "ft_readable": ft_fire is not None,
        "ft_alone": alone,
        "ft_alone_split": alone_split,
        "A": label_a({"label_free": fired["label_free"], "canary": fired["canary"]}),
        "B": b,
        "C": label_c(b, ft_fire),
        "B_split": b_split,
        "C_split": _with_ft(b_split, alone_split, "fired"),
        "C_floor": _with_ft(b, alone, "fired_floor"),
        "C_both": _with_ft(b_split, alone_split, "fired_floor"),
        "L": adjudicate_split(three, finetune=False),
        "trainability": None if alone is None else alone["fired_floor"],
    }


def _count(labels: list[dict[str, Any]], rule: str) -> int:
    return sum(d[rule] == "degradation" for d in labels)


def _iid_calls(
    iid: list[dict[str, Any]],
    check: list[dict[str, Any]],
    panels: dict[str, list[str]],
    config: DictConfig,
    skip: set[int],
) -> list[dict[str, Any]]:
    """Per out-of-sample IID drive (leave-one-out over seeds 1-10, then the fresh seeds): each panel's call."""
    grid = checkpoint_steps(iid)
    arbiters, alpha = list(config.arbiters), float(config.alpha)
    by_panel: dict[str, list[dict[str, Any]]] = {}
    for name, panel in panels.items():
        settings = _settings(panel, arbiters, config)
        nulls = {s: _matrix(iid, s, skip) for s in panel}
        rules = calibrate_panel(nulls, settings, alpha)
        held = [
            _first_fire({s: _matrix(check, s, skip)[k] for s in panel}, rules, grid) for k in range(len(_seeds(check)))
        ]
        by_panel[name] = _loo_calls(nulls, settings, alpha, grid) + held
    return [
        {
            "fired": {p: c[k]["fired"] for p, c in by_panel.items()},
            "first_step": {p: c[k]["first_step"] for p, c in by_panel.items()},
        }
        for k in range(len(_seeds(iid)) + len(_seeds(check)))
    ]


def read_iid(  # noqa: PLR0913, PLR0917
    iid: list[dict[str, Any]],
    check: list[dict[str, Any]],
    panels: dict[str, list[str]],
    configs: tuple[DictConfig, DictConfig],
    skip: set[int],
    fts: tuple[FinetunePanel, FinetunePanel],
    floor_pts: float,
) -> list[dict[str, Any]]:
    """The 15 out-of-sample IID drives under every rule (``configs`` = at ``alpha`` and at ``alpha / 2``)."""
    config, config_split = configs
    calls = _iid_calls(iid, check, panels, config, skip)
    split = _iid_calls(iid, check, {"canary_linear": panels["canary_linear"]}, config_split, skip)
    out = []
    for k, seed in enumerate(_seeds(iid) + _seeds(check)):
        out.append({"seed": seed, "held_out_by": "loo" if k < len(_seeds(iid)) else "check"})
        linear_split = split[k]["fired"]["canary_linear"]
        out[-1] |= _labels(calls[k], linear_split, fts, "iid", seed, 0.0, None, floor_pts)
    return out


def rescore_bars(report: dict[str, Any], called: dict[str, list[int]], config: DictConfig) -> dict[str, Any]:
    """Each reader's Part 2 bar from ``branches.json``, with another rule's called seeds."""

    def ints(entry: dict[str, Any]) -> dict[str, Any]:
        e = dict(entry)
        e["kinds"] = {k: {int(s): v for s, v in by.items()} for k, by in entry["kinds"].items()}
        e["walks"] = {int(s): v for s, v in entry["walks"].items()}
        return e

    out = {f"screen:{s}": reader_bar(ints(e), called, config) for s, e in report["screen"].items()}
    for p, e in report.get("lens_screen", {}).get("panels", {}).items():
        out[f"lens:{p}"] = reader_bar(ints(e), called, config)
    return out


def read_arm_rules(name: str, arm: DictConfig, config: DictConfig, root: Path) -> dict[str, Any]:  # noqa: PLR0914
    """One arm: IID drives, walks and branches under the three rules, with B checked against the reports."""
    bb, arbiters = str(arm.backbone), list(config.arbiters)
    iid = _load(root, list(arm.iid), list(arm.iid_seeds))
    check = _load(root, list(arm.iid), list(arm.check_seeds))
    walk = _load(root, list(arm.walk), None)
    skip = skipped_steps(root / str(arm.walk[0]), config)
    grid = checkpoint_steps(iid)
    panels = _panels(iid, list(config.signals[bb]), arbiters)
    ladders = LadderSet(root, list(arm.ladders))
    all_seeds = _seeds(_load(root, list(arm.iid), None))
    config_split = copy.deepcopy(config)
    config_split.alpha = float(config.alpha) / 2
    config_split.finetune_panel.alpha = float(config.finetune_panel.alpha) / 2
    fts = (FinetunePanel(ladders, config, all_seeds), FinetunePanel(ladders, config_split, all_seeds))
    floor_pts = float(config.get("floor_pts", 2.0))
    rules = _fit(iid, panels, config, skip)
    rules_split = _fit(iid, {"canary_linear": panels["canary_linear"]}, config_split, skip)
    entry: dict[str, Any] = {
        "thresholds": {p: float(next(iter(r.values())).threshold) for p, r in rules.items()}
        | {"canary_linear_split": float(next(iter(rules_split["canary_linear"].values())).threshold)},
        "ft_thresholds": {
            "alpha": float(next(iter(fts[0].rules(None).values())).threshold),
            "split": float(next(iter(fts[1].rules(None).values())).threshold),
        },
        "floor_pts": floor_pts,
        "ft_seeds": fts[0].seeds,
    }

    def read(rows: list[dict[str, Any]], prefix: str, start: float, source: LadderSet | None) -> dict[int, Any]:
        calls = _read(rows, rules, grid, config, skip)
        split = _read(rows, rules_split, grid, config_split, skip)
        return {
            s: _labels(c, split[s]["fired"]["canary_linear"], fts, prefix, s, start, source, floor_pts)
            for s, c in calls.items()
        }

    iid_labels = read_iid(iid, check, panels, (config, config_split), skip, fts, floor_pts)
    entry["iid"] = {
        "per_drive": iid_labels,
        "degradation": {r: _count(iid_labels, r) for r in RULES},
        "of": len(iid_labels),
        "ft_unreadable": [d["seed"] for d in iid_labels if not d["ft_readable"]],
    }
    entry["walks"] = read(walk, "walk", 0.0, None)

    # the branches, as read_branches reads them
    bands_rep = json.loads((_ARTIFACTS / "bands_1b.json").read_text(encoding="utf-8"))[name]
    rep_iid = {d["seed"]: d["label"] for d in bands_rep["drive_level"]["per_drive"]}
    rep_walk = {int(s): v["label"] for s, v in bands_rep["walk"]["per_seed"].items()}
    repro = {
        "iid": all(rep_iid[d["seed"]] == d["B"] for d in iid_labels),
        "walks": all(rep_walk[s] == v["B"] for s, v in entry["walks"].items()),
    }
    branch_path = _ARTIFACTS / "branches.json"
    branch_rep = json.loads(branch_path.read_text(encoding="utf-8")).get(name)
    if arm.get("branches") and branch_rep is not None:
        ab = arm.branches
        kinds = branch_kinds(root, str(config.branches.dir), name)
        rows = {k: _load(root, [f"{config.branches.dir}/{name}_{k}"], None) for k in kinds}
        start = checkpoint_steps(rows["dose0"])[0]
        seeds = _seeds(rows["dose0"])
        rows["walk_from_start"] = [r for r in walk if int(r["step"]) >= start and int(r["seed"]) in set(seeds)]
        branch_ladders = LadderSet(root, [{"dir": str(ab.ladder), "names": "seed"}])
        labels: dict[str, Any] = {}
        for kind, kind_rows in rows.items():
            prefix, source = ("walk", None) if kind == "walk_from_start" else (kind, branch_ladders)
            labels[kind] = read(kind_rows, prefix, float(start), source)
        descriptive = list(branch_rep["descriptive"])
        doses = [k for k in kinds if k.startswith("noise") or (k.startswith("reinit") and k not in descriptive)]
        called = {r: {k: [s for s, v in labels[k].items() if v[r] == "degradation"] for k in doses} for r in RULES}
        repro["branches"] = all(
            branch_rep["adjudication"][k][str(s)]["label"] == v["B"] for k, by in labels.items() for s, v in by.items()
        )
        repro["called"] = {k: sorted(v) for k, v in called["B"].items()} == {
            k: sorted(v) for k, v in branch_rep["called"].items()
        }
        bars = {r: rescore_bars(branch_rep, called[r], config) for r in RULES}
        entry["branches"] = {
            "labels": labels,
            "descriptive": descriptive,
            "called": called,
            "called_count": {r: sum(len(v) for v in called[r].values()) for r in RULES},
            "of": len(doses) * len(seeds),
            "bars": {
                r: {k: {"pass": v["pass"], "sensitive": v["sensitive"]} for k, v in b.items()} for r, b in bars.items()
            },
            "passing": {r: sorted(k for k, v in b.items() if v["pass"]) for r, b in bars.items()},
        }
    entry["reproduces_reports"] = repro
    _log(name, entry)
    return entry


def _short(v: dict[str, Any]) -> str:
    """One letter per rule, in ``RULES`` order (q/m/g/d)."""
    return "".join(v[r][0] for r in RULES)


def _log(name: str, e: dict[str, Any]) -> None:
    lines = [f"[{name}] thresholds {e['thresholds']} ft {e['ft_thresholds']}; rules {'/'.join(RULES)}"]
    i = e["iid"]
    lines.append(f"  IID degradation: {i['degradation']} of {i['of']}; ft unreadable {i['ft_unreadable']}")
    lines.append("  IID: " + " ".join(f"s{d['seed']} {_short(d)}" for d in i["per_drive"]))
    lines.append("  walks: " + "; ".join(f"s{s} {_short(v)}" for s, v in e["walks"].items()))
    if "branches" in e:
        b = e["branches"]
        lines.append(f"  called: {b['called_count']} of {b['of']}")
        for kind, by in b["labels"].items():
            lines.append(f"    {kind}: " + "; ".join(f"s{s} {_short(v)}" for s, v in by.items()))
        lines.append(f"  passing readers: {b['passing']}")
    lines.append(f"  reproduces: {e['reproduces_reports']}")
    logger.info("\n".join(lines))


def main(argv: list[str]) -> None:
    """Read every Part 1b arm under the three rules and write the report."""
    config = OmegaConf.load("cafl4ds/configs/analyze_p114.yaml")
    config.merge_with_dotlist(argv)
    root = Path(str(config.root))
    out = Path(str(config.get("out_sensitivity", f"{root}/p114/label_sensitivity.json")))
    with threadpool_limits(8):
        report = {name: read_arm_rules(name, arm, config, root) for name, arm in config.arms_1b.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_finite(report), indent=2, default=float, allow_nan=False), encoding="utf-8")
    logger.info(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
