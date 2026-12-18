"""P7.1.1 runner: 11-point constant-w baseline grid + TorchRL SAC vs. tuned PPO at base_lr=1e-3.

Key upgrades over P7.1.0:
- Adds dimensionless phase-observability features (``loss_to_init``, ``grad_to_init``) to
  the strictly holdout-free online observation window (6 features/step x H=8 = 48D).
- Sweeps all static baselines ``w in linspace(0, 1, 11)`` plus ``uniform`` on a **seeded**
  eval suite (fixed PyTorch masking/augment RNG + ``eval_holdout_size=512``) so every
  baseline, SAC checkpoint, and PPO checkpoint is compared with zero mask-RNG jitter.
- Trains both off-policy Asymmetric TorchRL **SAC** and tuned on-policy **PPO** on the
  exact same environment and ``base_lr=1e-3``.

Example (Colab L4/T4):
    python -u scripts/rl_phase2_compare.py \
        --cache-dir /content/bdd100k_15k_cache \
        --checkpoint /content/mae_tiny_400e.pth.tar \
        --base-lr 1e-3 --algo both --episodes 180 --eval-every 30 \
        --amp-dtype fp16 --output-dir /content/p711_out

Example (fast local CPU smoke test):
    python scripts/rl_phase2_compare.py --synthetic --max-steps 4 \
        --episodes 6 --eval-every 3 --eval-seeds 9001 --algo both \
        --baseline-points 3 --output-dir .tmp/p711_smoke
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type
from torchrl.envs.utils import step_mdp
from torchrl.modules import ProbabilisticActor

from cafl4ds.rl.cache import load_bdd_cache, load_cifar100_cache, make_synthetic_bdd_cache
from cafl4ds.rl.checkpoint import load_vit_tiny_mae
from cafl4ds.rl.env import ContinualMAEEnv, EpisodeSummary
from cafl4ds.rl.ppo import build_asymmetric_ppo, ppo_update_batch, save_ppo_checkpoint
from cafl4ds.rl.sac import (
    SACBundle,
    build_asymmetric_sac,
    load_sac_checkpoint,
    sac_update_steps,
    save_sac_checkpoint,
)
from cafl4ds.rl.step import ScalingMode
from cafl4ds.rl.streams import ALL_REGIMES, StreamRegime, TargetAttr


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_regime: dict[str, dict[str, float]] = {}
    for regime in ALL_REGIMES:
        sub = [r for r in runs if r["regime"] == regime]
        if sub:
            by_regime[regime] = {
                "mean_reward": float(np.mean([r["total_reward"] for r in sub])),
                "mean_norm_delta_loss": float(np.mean([r["norm_delta_loss"] for r in sub])),
                "mean_final_acc": float(np.mean([r["final_probe_acc"] for r in sub])),
                "mean_min_rankme": float(np.mean([r["min_rankme"] for r in sub])),
                "mean_action": float(np.mean([r["mean_action"] for r in sub])),
            }
    return {
        "mean_reward": float(np.mean([r["total_reward"] for r in runs])),
        "mean_norm_delta_loss": float(np.mean([r["norm_delta_loss"] for r in runs])),
        "mean_final_acc": float(np.mean([r["final_probe_acc"] for r in runs])),
        "mean_min_rankme": float(np.mean([r["min_rankme"] for r in runs])),
        "mean_action": float(np.mean([r["mean_action"] for r in runs])),
        "mean_skip_fraction": float(np.mean([r["skip_fraction"] for r in runs])),
        "by_regime": by_regime,
        "runs": runs,
    }


def _summary_to_row(summary: EpisodeSummary, seed: int) -> dict[str, Any]:
    row = asdict(summary)
    row["seed"] = seed
    row["norm_delta_loss"] = (summary.init_probe_loss - summary.final_probe_loss) / max(summary.init_probe_loss, 1e-6)
    return row


def collect_episode(
    env: ContinualMAEEnv,
    actor: ProbabilisticActor,
    regime: StreamRegime | None = None,
    seed: int | None = None,
    torch_seed: int | None = None,
    holdout_size: int | None = None,
    deterministic: bool = False,
) -> tuple[TensorDict, EpisodeSummary]:
    """Roll out one episode under ``actor`` and return ``(stacked_td, summary)``."""
    env.configure_next_episode(regime=regime, seed=seed, torch_seed=torch_seed, holdout_size=holdout_size)
    td = env.reset()
    transitions: list[TensorDict] = []

    mode = InteractionType.DETERMINISTIC if deterministic else InteractionType.RANDOM
    with set_interaction_type(mode):
        while True:
            with torch.no_grad():
                td = actor(td)
            step_out = env.step(td)
            transitions.append(step_out.clone())
            if bool(step_out["next", "done"].item()):
                break
            td = step_mdp(step_out)

    assert env.last_episode_summary is not None  # noqa: S101
    return TensorDict.stack(transitions, dim=0), env.last_episode_summary


def run_constant_or_uniform_baseline(
    env: ContinualMAEEnv,
    mode: str,
    const_w: float | None,
    regime: StreamRegime,
    seed: int,
    eval_holdout_size: int,
) -> EpisodeSummary:
    """Run one seeded baseline episode (constant ``w`` or ``uniform``)."""
    env.configure_next_episode(regime=regime, seed=seed, torch_seed=seed, holdout_size=eval_holdout_size)
    td = env.reset()

    if mode == "constant" and const_w is not None and const_w < env.skip_threshold:
        assert env._split is not None and env._init_metrics is not None  # noqa: SLF001, S101
        im = env._init_metrics  # noqa: SLF001
        return EpisodeSummary(
            regime=env._split.regime,  # noqa: SLF001
            target_name=env._split.target_name,  # noqa: SLF001
            base_lr=env._current_lr,  # noqa: SLF001
            steps=len(env._batch_slices),  # noqa: SLF001
            init_probe_loss=im.probe_loss,
            final_probe_loss=im.probe_loss,
            min_probe_loss=im.probe_loss,
            init_probe_acc=im.probe_acc,
            final_probe_acc=im.probe_acc,
            init_rankme=im.rankme,
            final_rankme=im.rankme,
            min_rankme=im.rankme,
            total_reward=0.0,
            mean_action=float(const_w),
            skip_fraction=1.0,
        )

    rng = np.random.default_rng(seed + 10_000)
    while True:
        w = float(rng.uniform(0.0, 1.0)) if mode == "uniform" else float(const_w or 0.0)
        td["action"] = torch.tensor([w], dtype=torch.float32, device=env.device)
        step_out = env.step(td)
        if bool(step_out["next", "done"].item()):
            break
        td = step_mdp(step_out)

    assert env.last_episode_summary is not None  # noqa: S101
    return env.last_episode_summary


PolicyFn = Callable[[int, int, np.ndarray], float]


def _make_cosine_policy(w_max: float, w_min: float = 0.05) -> PolicyFn:
    def _policy(step_idx: int, total_steps: int, _obs: np.ndarray) -> float:
        denom = max(1, total_steps - 1)
        prog = min(1.0, max(0.0, step_idx / denom))
        return float(w_min + 0.5 * (w_max - w_min) * (1.0 + math.cos(math.pi * prog)))

    return _policy


def _make_heuristic_v1_policy() -> PolicyFn:
    def _policy(_step_idx: int, _total_steps: int, obs: np.ndarray) -> float:
        z_rm, z_loss, _z_grad, _loss_to_init, grad_to_init, _prev_w = obs[-6:]
        w_phase = 0.10 + 0.55 * float(np.clip(grad_to_init, 0.0, 1.2))
        div_mult = float(np.clip(1.0 + 0.15 * float(z_rm), 0.5, 1.4))
        loss_mult = 0.5 if float(z_loss) > 2.0 else 1.0
        return float(np.clip(w_phase * div_mult * loss_mult, 0.0, 1.0))

    return _policy


def _extra_baseline_policies() -> list[tuple[str, PolicyFn]]:
    return [
        ("cosine_0.4", _make_cosine_policy(0.4, 0.05)),
        ("cosine_0.6", _make_cosine_policy(0.6, 0.05)),
        ("cosine_0.8", _make_cosine_policy(0.8, 0.05)),
        ("cosine_1.0", _make_cosine_policy(1.0, 0.05)),
        ("heuristic_v1", _make_heuristic_v1_policy()),
    ]


def run_policy_baseline(
    env: ContinualMAEEnv,
    policy_fn: PolicyFn,
    regime: StreamRegime,
    seed: int,
    eval_holdout_size: int,
) -> EpisodeSummary:
    """Run one seeded deterministic episode under an open-loop or heuristic ``policy_fn``."""
    env.configure_next_episode(regime=regime, seed=seed, torch_seed=seed, holdout_size=eval_holdout_size)
    td = env.reset()
    assert env._split is not None  # noqa: S101, SLF001
    est_steps = max(1, math.ceil(len(env._split.train_indices) / env.mae_batch_size))  # noqa: SLF001
    if env.max_steps is not None:
        est_steps = min(est_steps, env.max_steps)

    step_idx = 0
    while True:
        obs_np = td["observation"].detach().cpu().numpy()
        w = float(policy_fn(step_idx, est_steps, obs_np))
        td["action"] = torch.tensor([w], dtype=torch.float32, device=env.device)
        step_out = env.step(td)
        if bool(step_out["next", "done"].item()):
            break
        td = step_mdp(step_out)
        step_idx += 1

    assert env.last_episode_summary is not None  # noqa: S101
    return env.last_episode_summary


def evaluate_baseline_grid(
    env: ContinualMAEEnv,
    eval_seeds: list[int],
    eval_holdout_size: int,
    num_points: int,
    save_path: Path,
    include_extra: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Evaluate ``w in linspace(0, 1, num_points)``, ``uniform``, and optional cosine/heuristic baselines."""
    grid: dict[str, Any] = json.loads(save_path.read_text(encoding="utf-8")) if (resume and save_path.is_file()) else {}
    specs: list[tuple[str, str, float | None]] = [
        (f"w={w:.1f}", "constant", float(w)) for w in np.linspace(0.0, 1.0, num_points)
    ]
    specs.append(("uniform", "uniform", None))

    for label, mode, const_w in specs:
        if label in grid:
            logger.info(f"  baseline[{label:12s}] (cached) R={grid[label]['mean_reward']:+.3f}")
            continue
        t0 = time.perf_counter()
        runs: list[dict[str, Any]] = []
        for regime in ALL_REGIMES:
            for s in eval_seeds:
                summary = run_constant_or_uniform_baseline(
                    env, mode=mode, const_w=const_w, regime=regime, seed=s, eval_holdout_size=eval_holdout_size
                )
                runs.append(_summary_to_row(summary, s))
        stats = _summarize_runs(runs)
        grid[label] = stats
        _save_json(save_path, grid)
        logger.info(
            f"  baseline[{label:12s}] R={stats['mean_reward']:+.3f} "
            f"norm_dL={stats['mean_norm_delta_loss']:+.3f} acc={stats['mean_final_acc']:.3f} "
            f"min_RM={stats['mean_min_rankme']:.1f} ({time.perf_counter() - t0:.1f}s)"
        )

    if include_extra:
        for label, policy_fn in _extra_baseline_policies():
            if label in grid:
                logger.info(f"  baseline[{label:12s}] (cached) R={grid[label]['mean_reward']:+.3f}")
                continue
            t0 = time.perf_counter()
            runs = []
            for regime in ALL_REGIMES:
                for s in eval_seeds:
                    summary = run_policy_baseline(
                        env, policy_fn=policy_fn, regime=regime, seed=s, eval_holdout_size=eval_holdout_size
                    )
                    runs.append(_summary_to_row(summary, s))
            stats = _summarize_runs(runs)
            grid[label] = stats
            _save_json(save_path, grid)
            logger.info(
                f"  baseline[{label:12s}] R={stats['mean_reward']:+.3f} "
                f"norm_dL={stats['mean_norm_delta_loss']:+.3f} acc={stats['mean_final_acc']:.3f} "
                f"min_RM={stats['mean_min_rankme']:.1f} ({time.perf_counter() - t0:.1f}s)"
            )
    return grid


def evaluate_actor(
    env: ContinualMAEEnv,
    actor: ProbabilisticActor,
    eval_seeds: list[int],
    eval_holdout_size: int,
) -> dict[str, Any]:
    """Evaluate a frozen deterministic actor on the exact seeded eval suite."""
    runs: list[dict[str, Any]] = []
    for regime in ALL_REGIMES:
        for s in eval_seeds:
            _, summary = collect_episode(
                env,
                actor,
                regime=regime,
                seed=s,
                torch_seed=s,
                holdout_size=eval_holdout_size,
                deterministic=True,
            )
            runs.append(_summary_to_row(summary, s))
    return _summarize_runs(runs)


def train_sac(
    env: ContinualMAEEnv,
    args: argparse.Namespace,
    config: dict[str, Any],
    best_baseline_r: float,
    results: dict[str, Any],
    results_path: Path,
) -> SACBundle:
    """Train Asymmetric TorchRL SAC with ``min_alpha`` floor, resume support, and periodic evals."""
    bundle = build_asymmetric_sac(
        obs_dim=env.obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        tau=args.sac_tau,
        alpha_init=args.sac_alpha_init,
        min_alpha=args.sac_min_alpha,
        target_entropy=args.sac_target_entropy,
        lr=args.sac_lr,
        buffer_size=args.sac_buffer_size,
        batch_size=args.sac_batch_size,
        device=env.device,
    )
    latest_ckpt = args.output_dir / "sac_latest.pt"
    best_ckpt = args.output_dir / "sac_best.pt"
    replay_ckpt = args.output_dir / "sac_replay.pt"
    periodic_seeds = args.periodic_eval_seeds if args.periodic_eval_seeds else args.eval_seeds

    start_ep = 0
    if args.resume and latest_ckpt.is_file() and "sac" in results:
        start_ep = load_sac_checkpoint(latest_ckpt, bundle, replay_path=replay_ckpt)
        sac_log = results["sac"]
        best_r = max((e["mean_reward"] for e in sac_log.get("evals", [])), default=-1e9)
        logger.info(
            f"[SAC] Resumed from ep={start_ep} (replay={len(bundle.replay_buffer)} transitions, best_R={best_r:+.3f})"
        )
    else:
        sac_log = {"episodes": [], "evals": []}
        results["sac"] = sac_log
        ev0 = evaluate_actor(env, bundle.actor, periodic_seeds, args.eval_holdout_size)
        ev0["episode"] = 0
        sac_log["evals"].append(ev0)
        best_r = ev0["mean_reward"]
        logger.info(
            f"[SAC eval ep=  0] R={ev0['mean_reward']:+.3f} (best_base={best_baseline_r:+.3f}) "
            f"acc={ev0['mean_final_acc']:.3f} min_RM={ev0['mean_min_rankme']:.1f} w={ev0['mean_action']:.3f}"
        )
        _save_json(results_path, results)

    t0 = time.perf_counter()
    for ep in range(start_ep + 1, args.episodes + 1):
        t_ep = time.perf_counter()
        regime = ALL_REGIMES[(ep - 1) % len(ALL_REGIMES)]
        ep_td, summary = collect_episode(env, bundle.actor, regime=regime, deterministic=False)
        buf_td = ep_td.select("observation", "critic_obs", "action", "next")
        bundle.replay_buffer.extend(buf_td)

        sac_stats = sac_update_steps(
            bundle,
            num_updates=args.sac_updates_per_ep,
            min_buffer_size=args.sac_warmup_steps,
        )
        norm_dl = (summary.init_probe_loss - summary.final_probe_loss) / max(summary.init_probe_loss, 1e-6)
        ep_row = {
            "episode": ep,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "ep_sec": round(time.perf_counter() - t_ep, 2),
            "regime": summary.regime,
            "steps": summary.steps,
            "diverged": summary.diverged,
            "reward": summary.total_reward,
            "norm_delta_loss": norm_dl,
            "final_acc": summary.final_probe_acc,
            "min_rankme": summary.min_rankme,
            "mean_action": summary.mean_action,
            "skip_fraction": summary.skip_fraction,
            **sac_stats,
        }
        sac_log["episodes"].append(ep_row)

        if ep % 6 == 0 or ep == args.episodes:
            recent = sac_log["episodes"][-6:]
            n_div = sum(1 for x in recent if x.get("diverged"))
            logger.info(
                f"[SAC ep={ep:3d}/{args.episodes}] R6={np.mean([x['reward'] for x in recent]):+.3f} "
                f"w6={np.mean([x['mean_action'] for x in recent]):.3f} "
                f"minRM6={np.mean([x['min_rankme'] for x in recent]):.1f} div={n_div} "
                f"q_loss={sac_stats['loss_qvalue']:.4f} alpha={sac_stats['alpha']:.3f} ({ep_row['ep_sec']:.1f}s/ep)"
            )
            save_sac_checkpoint(latest_ckpt, bundle, ep, config, replay_path=replay_ckpt)
            _save_json(results_path, results)

        if ep % args.eval_every == 0 or ep == args.episodes:
            seeds_now = args.eval_seeds if ep == args.episodes else periodic_seeds
            ev = evaluate_actor(env, bundle.actor, seeds_now, args.eval_holdout_size)
            ev["episode"] = ep
            ev["eval_seeds"] = seeds_now
            sac_log["evals"].append(ev)
            logger.info(
                f"  >>> [SAC EVAL ep={ep:3d} seeds={seeds_now}] R={ev['mean_reward']:+.3f} "
                f"(best_base={best_baseline_r:+.3f}) norm_dL={ev['mean_norm_delta_loss']:+.3f} "
                f"acc={ev['mean_final_acc']:.3f} min_RM={ev['mean_min_rankme']:.1f} "
                f"w={ev['mean_action']:.3f} skip={ev['mean_skip_fraction']:.2f}"
            )
            if ev["mean_reward"] >= best_r:
                best_r = ev["mean_reward"]
                save_sac_checkpoint(best_ckpt, bundle, ep, config)
            _save_json(results_path, results)

    # Full multi-seed final evaluation of best SAC checkpoint so comparison to baselines is exact.
    if best_ckpt.is_file():
        load_sac_checkpoint(best_ckpt, bundle)
    ev_best_full = evaluate_actor(env, bundle.actor, args.eval_seeds, args.eval_holdout_size)
    ev_best_full["eval_seeds"] = args.eval_seeds
    sac_log["best_full_eval"] = ev_best_full
    logger.info(
        f"  *** [SAC BEST FULL EVAL seeds={args.eval_seeds}] R={ev_best_full['mean_reward']:+.3f} "
        f"(best_base={best_baseline_r:+.3f}) acc={ev_best_full['mean_final_acc']:.3f} "
        f"min_RM={ev_best_full['mean_min_rankme']:.1f} w={ev_best_full['mean_action']:.3f}"
    )
    _save_json(results_path, results)
    return bundle


def train_ppo(
    env: ContinualMAEEnv,
    args: argparse.Namespace,
    config: dict[str, Any],
    best_baseline_r: float,
    results: dict[str, Any],
    results_path: Path,
) -> None:
    """Train tuned Asymmetric TorchRL Beta-PPO and log periodic seeded evaluations."""
    actor, critic, adv, loss_mod, opt = build_asymmetric_ppo(
        obs_dim=env.obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        entropy_coeff=args.ppo_entropy_coeff,
        lr=args.ppo_lr,
        device=env.device,
    )
    ppo_log: dict[str, Any] = {"updates": [], "evals": []}
    results["ppo"] = ppo_log

    ev0 = evaluate_actor(env, actor, args.eval_seeds, args.eval_holdout_size)
    ev0["episode"] = 0
    ppo_log["evals"].append(ev0)
    best_r = ev0["mean_reward"]
    logger.info(
        f"[PPO eval ep=  0] R={ev0['mean_reward']:+.3f} (best_base={best_baseline_r:+.3f}) "
        f"acc={ev0['mean_final_acc']:.3f} min_RM={ev0['mean_min_rankme']:.1f} w={ev0['mean_action']:.3f}"
    )
    _save_json(results_path, results)

    total_ep = 0
    upd_idx = 0
    t0 = time.perf_counter()
    while total_ep < args.episodes:
        batch_tds: list[TensorDict] = []
        batch_sums: list[EpisodeSummary] = []
        t_b = time.perf_counter()
        for _ in range(args.ppo_episodes_per_update):
            if total_ep >= args.episodes:
                break
            regime = ALL_REGIMES[total_ep % len(ALL_REGIMES)]
            ep_td, summary = collect_episode(env, actor, regime=regime, deterministic=False)
            batch_tds.append(ep_td)
            batch_sums.append(summary)
            total_ep += 1

        ppo_stats = ppo_update_batch(
            batch_tds,
            advantage_module=adv,
            loss_module=loss_mod,
            optimizer=opt,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.ppo_minibatch_size,
        )
        upd_idx += 1
        sec_per_ep = (time.perf_counter() - t_b) / max(len(batch_sums), 1)
        row = {
            "update": upd_idx,
            "episode": total_ep,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "sec_per_ep": round(sec_per_ep, 2),
            "mean_reward": float(np.mean([s.total_reward for s in batch_sums])),
            "mean_final_acc": float(np.mean([s.final_probe_acc for s in batch_sums])),
            "mean_min_rankme": float(np.mean([s.min_rankme for s in batch_sums])),
            "mean_action": float(np.mean([s.mean_action for s in batch_sums])),
            "mean_skip_fraction": float(np.mean([s.skip_fraction for s in batch_sums])),
            **ppo_stats,
        }
        ppo_log["updates"].append(row)
        logger.info(
            f"[PPO upd={upd_idx:2d} ep={total_ep:3d}/{args.episodes}] R={row['mean_reward']:+.3f} "
            f"w={row['mean_action']:.3f} skip={row['mean_skip_fraction']:.2f} "
            f"minRM={row['mean_min_rankme']:.1f} kl={row['kl_approx']:.4f} ({sec_per_ep:.1f}s/ep)"
        )
        save_ppo_checkpoint(args.output_dir / "p711_ppo_latest.pt", actor, critic, opt, total_ep, config)

        if total_ep % args.eval_every == 0 or total_ep >= args.episodes:
            ev = evaluate_actor(env, actor, args.eval_seeds, args.eval_holdout_size)
            ev["episode"] = total_ep
            ppo_log["evals"].append(ev)
            logger.info(
                f"  >>> [PPO EVAL ep={total_ep:3d}] R={ev['mean_reward']:+.3f} "
                f"(best_base={best_baseline_r:+.3f}) norm_dL={ev['mean_norm_delta_loss']:+.3f} "
                f"acc={ev['mean_final_acc']:.3f} min_RM={ev['mean_min_rankme']:.1f} "
                f"w={ev['mean_action']:.3f} skip={ev['mean_skip_fraction']:.2f}"
            )
            if ev["mean_reward"] >= best_r:
                best_r = ev["mean_reward"]
                save_ppo_checkpoint(args.output_dir / "p711_ppo_best.pt", actor, critic, opt, total_ep, config)
        _save_json(results_path, results)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="P7.1.1: 11-point baseline grid + SAC vs. PPO.")
    parser.add_argument("--dataset", choices=("bdd100k", "cifar100"), default="bdd100k")
    parser.add_argument("--cifar-root", type=Path, default=Path("/content/cifar100_data"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--val-cache-dir", type=Path, default=None, help="Optional untouched val cache for final eval.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--include-extra-baselines", action="store_true", help="Also eval cosine_0.4..1.0 + heuristic.")
    parser.add_argument("--max-images", type=int, default=None, help="Cap train images (None = full cache).")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--holdout-size", type=int, default=256)
    parser.add_argument("--eval-holdout-size", type=int, default=512)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--base-lr", type=float, default=5e-3)
    parser.add_argument(
        "--scaling-mode", choices=("update_scale", "loss_scale", "sgd_loss_scale"), default="update_scale"
    )
    parser.add_argument("--skip-threshold", type=float, default=0.01)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--probe-type", choices=("ridge", "logistic"), default="ridge")
    parser.add_argument("--probe-reg", type=float, default=0.5)
    parser.add_argument("--probe-reward-scale", type=float, default=10.0)
    parser.add_argument("--rankme-floor", type=float, default=11.0)
    parser.add_argument("--rankme-reward-scale", type=float, default=2.0)
    parser.add_argument("--algo", choices=("baselines", "sac", "ppo", "both"), default="sac")
    parser.add_argument("--baseline-points", type=int, default=11)
    parser.add_argument("--load-baselines", type=Path, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume SAC + baselines from output-dir.")
    parser.add_argument("--episodes", type=int, default=180)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[9001, 9002])
    parser.add_argument("--periodic-eval-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.998)
    # SAC hyperparameters
    parser.add_argument("--sac-lr", type=float, default=3e-4)
    parser.add_argument("--sac-tau", type=float, default=0.005)
    parser.add_argument("--sac-alpha-init", type=float, default=0.2)
    parser.add_argument("--sac-min-alpha", type=float, default=0.05)
    parser.add_argument("--sac-target-entropy", type=float, default=-1.0)
    parser.add_argument("--sac-buffer-size", type=int, default=60000)
    parser.add_argument("--sac-batch-size", type=int, default=128)
    parser.add_argument("--sac-updates-per-ep", type=int, default=120)
    parser.add_argument("--sac-warmup-steps", type=int, default=512)
    # Tuned PPO hyperparameters
    parser.add_argument("--ppo-lr", type=float, default=1e-3)
    parser.add_argument("--ppo-epochs", type=int, default=8)
    parser.add_argument("--ppo-episodes-per-update", type=int, default=6)
    parser.add_argument("--ppo-minibatch-size", type=int, default=64)
    parser.add_argument("--ppo-entropy-coeff", type=float, default=0.005)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--amp-dtype", choices=("none", "bf16", "fp16"), default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/p711"))
    return parser.parse_args()


def _run_val_eval(
    env: ContinualMAEEnv,
    args: argparse.Namespace,
    batch_size: int,
    scaling_mode: ScalingMode,
    model_device: torch.device,
    rl_device: torch.device,
    holdout_target_override: TargetAttr | None,
    sac_bundle: SACBundle | None,
) -> dict[str, Any]:
    """Evaluate baselines (and optionally ``sac_best``) on the untouched val/test split."""
    if args.dataset == "cifar100":
        logger.info(f"Running untouched CIFAR-100 test-set eval from {args.cifar_root}...")
        val_cache = load_cifar100_cache(args.cifar_root, split="test", download=True)
    else:
        assert args.val_cache_dir is not None  # noqa: S101
        logger.info(f"Running untouched validation-set eval on {args.val_cache_dir}...")
        val_cache = load_bdd_cache(args.val_cache_dir)
    env.restore_base_weights()
    val_env = ContinualMAEEnv(
        mae=env.mae,
        cache=val_cache,
        base_lr=args.base_lr,
        batch_size=batch_size,
        holdout_size=args.eval_holdout_size,
        window_size=args.window_size,
        scaling_mode=scaling_mode,
        skip_threshold=args.skip_threshold,
        ridge_alpha=args.ridge_alpha,
        probe_type=args.probe_type,
        probe_reg=args.probe_reg,
        probe_reward_scale=args.probe_reward_scale,
        rankme_floor=args.rankme_floor,
        rankme_reward_scale=args.rankme_reward_scale,
        max_steps=args.max_steps,
        model_device=model_device,
        rl_device=rl_device,
        amp_dtype=args.amp_dtype,
        holdout_target_override=holdout_target_override,
        seed=args.seed,
    )
    val_eval: dict[str, Any] = {}
    if sac_bundle is not None:
        val_eval["sac_best"] = evaluate_actor(val_env, sac_bundle.actor, args.eval_seeds, args.eval_holdout_size)
        logger.info(
            f"  [VAL sac_best] R={val_eval['sac_best']['mean_reward']:+.3f} "
            f"acc={val_eval['sac_best']['mean_final_acc']:.3f} "
            f"min_RM={val_eval['sac_best']['mean_min_rankme']:.1f} w={val_eval['sac_best']['mean_action']:.3f}"
        )
    for label, mode, cw in [
        ("w=0.0", "constant", 0.0),
        ("w=0.1", "constant", 0.1),
        ("w=0.2", "constant", 0.2),
        ("w=0.4", "constant", 0.4),
        ("w=0.6", "constant", 0.6),
        ("w=0.8", "constant", 0.8),
        ("w=1.0", "constant", 1.0),
        ("uniform", "uniform", None),
    ]:
        v_runs = [
            _summary_to_row(
                run_constant_or_uniform_baseline(
                    val_env, mode=mode, const_w=cw, regime=reg, seed=s, eval_holdout_size=args.eval_holdout_size
                ),
                s,
            )
            for reg in ALL_REGIMES
            for s in args.eval_seeds
        ]
        val_eval[label] = _summarize_runs(v_runs)
        logger.info(
            f"  [VAL {label:12s}] R={val_eval[label]['mean_reward']:+.3f} "
            f"acc={val_eval[label]['mean_final_acc']:.3f} min_RM={val_eval[label]['mean_min_rankme']:.1f}"
        )
    if args.include_extra_baselines:
        for label, policy_fn in _extra_baseline_policies():
            v_runs = [
                _summary_to_row(
                    run_policy_baseline(
                        val_env,
                        policy_fn=policy_fn,
                        regime=reg,
                        seed=s,
                        eval_holdout_size=args.eval_holdout_size,
                    ),
                    s,
                )
                for reg in ALL_REGIMES
                for s in args.eval_seeds
            ]
            val_eval[label] = _summarize_runs(v_runs)
            logger.info(
                f"  [VAL {label:12s}] R={val_eval[label]['mean_reward']:+.3f} "
                f"acc={val_eval[label]['mean_final_acc']:.3f} min_RM={val_eval[label]['mean_min_rankme']:.1f}"
            )
    return val_eval


def main() -> None:
    """Run P7.1.1 baseline sweep and SAC / PPO training."""
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rl_device = torch.device("cpu")
    logger.info(
        f"P7.1.1 starting: algo={args.algo} base_lr={args.base_lr:.1e} "
        f"model_device={model_device} amp_dtype={args.amp_dtype}"
    )

    holdout_target_override: TargetAttr | None = "scene" if args.dataset == "cifar100" else None
    if args.synthetic:
        cache = make_synthetic_bdd_cache(num_images=384, img_size=32, seed=args.seed)
        batch_size = min(args.batch_size, 32)
        holdout_size = min(args.holdout_size, 64)
        args.eval_holdout_size = min(args.eval_holdout_size, 64)
        args.sac_warmup_steps = min(args.sac_warmup_steps, 8)
        args.sac_batch_size = min(args.sac_batch_size, 8)
        args.sac_updates_per_ep = min(args.sac_updates_per_ep, 2)
        mae, _ = load_vit_tiny_mae(
            checkpoint_path=None,
            img_size=32,
            patch_size=8,
            embed_dim=64,
            depth=2,
            num_heads=4,
            decoder_dim=32,
            decoder_depth=1,
            decoder_heads=4,
        )
    elif args.dataset == "cifar100":
        cache = load_cifar100_cache(args.cifar_root, split="train", max_images=args.max_images, download=True)
        batch_size = args.batch_size
        holdout_size = args.holdout_size
        mae, _ = load_vit_tiny_mae(checkpoint_path=args.checkpoint, img_size=args.img_size)
    else:
        if args.cache_dir is None:
            raise ValueError("Pass --cache-dir (or --synthetic / --dataset cifar100).")
        cache = load_bdd_cache(args.cache_dir, max_images=args.max_images)
        batch_size = args.batch_size
        holdout_size = args.holdout_size
        mae, _ = load_vit_tiny_mae(checkpoint_path=args.checkpoint, img_size=args.img_size)

    scaling_mode: ScalingMode = args.scaling_mode
    env = ContinualMAEEnv(
        mae=mae,
        cache=cache,
        base_lr=args.base_lr,
        batch_size=batch_size,
        holdout_size=holdout_size,
        window_size=args.window_size,
        scaling_mode=scaling_mode,
        skip_threshold=args.skip_threshold,
        ridge_alpha=args.ridge_alpha,
        probe_type=args.probe_type,
        probe_reg=args.probe_reg,
        probe_reward_scale=args.probe_reward_scale,
        rankme_floor=args.rankme_floor,
        rankme_reward_scale=args.rankme_reward_scale,
        max_steps=args.max_steps,
        model_device=model_device,
        rl_device=rl_device,
        amp_dtype=args.amp_dtype,
        holdout_target_override=holdout_target_override,
        seed=args.seed,
    )

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    results_path = args.output_dir / "results.json"
    baselines_path = args.output_dir / "baselines.json"
    if args.resume and results_path.is_file():
        results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
        results["config"] = config
    else:
        results = {"config": config, "baselines": {}}

    if args.load_baselines is not None and args.load_baselines.is_file():
        baselines = json.loads(args.load_baselines.read_text(encoding="utf-8"))
        logger.info(f"Loaded cached baselines from {args.load_baselines}")
    else:
        logger.info(f"Running {args.baseline_points}-point constant-w grid + uniform on seeded eval suite...")
        baselines = evaluate_baseline_grid(
            env,
            eval_seeds=args.eval_seeds,
            eval_holdout_size=args.eval_holdout_size,
            num_points=args.baseline_points,
            save_path=baselines_path,
            include_extra=args.include_extra_baselines,
            resume=args.resume,
        )

    results["baselines"] = baselines
    best_base_label, best_base_stats = max(baselines.items(), key=lambda kv: kv[1]["mean_reward"])
    best_baseline_r = float(best_base_stats["mean_reward"])
    logger.info(f"Best static/uniform baseline: {best_base_label} (R={best_baseline_r:+.3f})")
    _save_json(results_path, results)

    sac_bundle: SACBundle | None = None
    if args.algo in ("sac", "both"):
        torch.manual_seed(args.seed + 101)
        sac_bundle = train_sac(env, args, config, best_baseline_r, results, results_path)

    if args.algo in ("ppo", "both"):
        torch.manual_seed(args.seed + 202)
        train_ppo(env, args, config, best_baseline_r, results, results_path)

    # Optional final evaluation on untouched val/test split (zero overlap with train cache).
    run_val_eval = (not args.synthetic) and (
        (args.val_cache_dir is not None and (sac_bundle is not None or args.algo == "baselines"))
        or args.dataset == "cifar100"
    )
    if run_val_eval:
        results["val_eval"] = _run_val_eval(
            env=env,
            args=args,
            batch_size=batch_size,
            scaling_mode=scaling_mode,
            model_device=model_device,
            rl_device=rl_device,
            holdout_target_override=holdout_target_override,
            sac_bundle=sac_bundle,
        )
        _save_json(results_path, results)

    logger.info(f"Run complete! Results saved to {results_path}")


if __name__ == "__main__":
    main()
