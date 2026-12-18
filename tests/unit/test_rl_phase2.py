"""Unit tests for Phase 2 TorchRL environment and asymmetric Beta-PPO modules."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type
from torchrl.envs.utils import check_env_specs, step_mdp

from cafl4ds.rl.cache import load_cifar100_cache, make_synthetic_bdd_cache
from cafl4ds.rl.checkpoint import load_vit_tiny_mae
from cafl4ds.rl.env import ContinualMAEEnv, rankme_collapse_potential
from cafl4ds.rl.ppo import SafeBeta, build_asymmetric_ppo, ppo_update_batch, save_ppo_checkpoint
from cafl4ds.rl.probes import logistic_probe_loss
from cafl4ds.rl.sac import build_asymmetric_sac, load_sac_checkpoint, sac_update_steps, save_sac_checkpoint


def _make_tiny_env(max_steps: int = 4, seed: int = 0) -> ContinualMAEEnv:
    cache = make_synthetic_bdd_cache(num_images=256, img_size=32, seed=seed)
    mae, _ = load_vit_tiny_mae(
        checkpoint_path=None,
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=1,
        num_heads=4,
        decoder_dim=16,
        decoder_depth=1,
        decoder_heads=4,
    )
    return ContinualMAEEnv(
        mae=mae,
        cache=cache,
        base_lr=3e-4,
        batch_size=32,
        holdout_size=64,
        window_size=4,
        max_steps=max_steps,
        seed=seed,
    )


def test_rankme_collapse_potential_delta_behavior() -> None:
    """Capped RankMe potential rewards recovery below floor and stays flat above floor."""
    r_min = 11.0
    # Healthy adaptation above floor: zero delta.
    assert rankme_collapse_potential(17.0, r_min) - rankme_collapse_potential(20.0, r_min) == 0.0
    # Falling below floor: negative delta.
    drop = rankme_collapse_potential(8.0, r_min) - rankme_collapse_potential(12.0, r_min)
    assert drop == pytest.approx(-3.0 / 11.0)
    # Recovering from 8 -> 9: positive delta.
    recover = rankme_collapse_potential(9.0, r_min) - rankme_collapse_potential(8.0, r_min)
    assert recover == pytest.approx(1.0 / 11.0)
    # Full oscillation 11 -> 8 -> 11 telescopes to exactly 0.
    total = (rankme_collapse_potential(8.0, r_min) - rankme_collapse_potential(11.0, r_min)) + (
        rankme_collapse_potential(11.0, r_min) - rankme_collapse_potential(8.0, r_min)
    )
    assert total == pytest.approx(0.0)


def test_continual_mae_env_torchrl_specs_and_rollout() -> None:
    """ContinualMAEEnv satisfies TorchRL check_env_specs and produces asymmetric observations."""
    env = _make_tiny_env(max_steps=3, seed=7)
    check_env_specs(env)

    env.configure_next_episode(regime="weather_blocked", seed=99, torch_seed=99)
    td = env.reset()
    assert td["observation"].shape == (24,)  # H=4 x 6 online features (z-scores + init ratios + prev_w)
    assert td["critic_obs"].shape == (27,)  # 24 online + 3 privileged holdout scalars

    done = False
    steps = 0
    while not done:
        td["action"] = torch.tensor([0.5], dtype=torch.float32)
        out = env.step(td)
        assert torch.isfinite(out["next", "reward"]).all()
        done = bool(out["next", "done"].item())
        td = out["next"].exclude("reward", "done", "terminated")
        steps += 1

    assert steps == 3
    assert env.last_episode_summary is not None
    assert env.last_episode_summary.regime == "weather_blocked"
    assert env.last_episode_summary.target_name == "timeofday"


def test_safe_beta_boundary_and_deterministic_sample() -> None:
    """SafeBeta avoids NaN/inf at exact 0/1 endpoints and uses mean for deterministic mode."""
    dist = SafeBeta(torch.tensor([2.0]), torch.tensor([3.0]))
    assert torch.isfinite(dist.log_prob(torch.tensor([0.0]))).all()
    assert torch.isfinite(dist.log_prob(torch.tensor([1.0]))).all()
    assert dist.deterministic_sample.item() == pytest.approx(0.4)


def test_asymmetric_ppo_rollout_update_and_holdout_free_deployment(tmp_path: Path) -> None:
    """PPO updates both actor and critic from rollouts, and the actor deploys without critic_obs."""
    env = _make_tiny_env(max_steps=4, seed=11)
    actor, critic, adv, loss_mod, opt = build_asymmetric_ppo(
        obs_dim=env.obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        hidden_dim=32,
        gamma=0.998,
    )

    rollouts: list[TensorDict] = []
    for _ in range(2):
        td = env.reset()
        ep_steps = []
        with torch.no_grad(), set_interaction_type(InteractionType.RANDOM):
            while True:
                td = actor(td)
                out = env.step(td)
                ep_steps.append(out.clone())
                if bool(out["next", "done"].item()):
                    break
                td = step_mdp(out)
        rollouts.append(TensorDict.stack(ep_steps, dim=0))

    actor_w_before = next(actor.parameters()).detach().clone()
    stats = ppo_update_batch(rollouts, adv, loss_mod, opt, ppo_epochs=2, minibatch_size=4)
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    assert not torch.equal(actor_w_before, next(actor.parameters()).detach())

    # Verify deployable actor runs cleanly on observation-only TensorDict (no critic_obs / holdout).
    deploy_td = TensorDict({"observation": torch.zeros(env.obs_dim)}, batch_size=torch.Size([]))
    with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
        out_deploy = actor(deploy_td)
    action_val = float(out_deploy["action"].item())
    assert 0.0 <= action_val <= 1.0

    ckpt_path = tmp_path / "ppo_ckpt.pt"
    save_ppo_checkpoint(ckpt_path, actor, critic, opt, episode=2, config={"base_lr": 3e-4})
    assert ckpt_path.is_file()


def test_asymmetric_sac_rollout_update_and_holdout_free_deployment(tmp_path: Path) -> None:
    """SAC updates actor, twin Q-critics, and alpha from replay buffer and deploys holdout-free."""
    env = _make_tiny_env(max_steps=4, seed=19)
    bundle = build_asymmetric_sac(
        obs_dim=env.obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        hidden_dim=32,
        gamma=0.998,
        batch_size=4,
    )

    for _ in range(2):
        td = env.reset()
        ep_steps = []
        with set_interaction_type(InteractionType.RANDOM):
            while True:
                with torch.no_grad():
                    td = bundle.actor(td)
                out = env.step(td)
                ep_steps.append(out.clone())
                if bool(out["next", "done"].item()):
                    break
                td = step_mdp(out)
        ep_td = TensorDict.stack(ep_steps, dim=0)
        bundle.replay_buffer.extend(ep_td.select("observation", "critic_obs", "action", "next"))

    actor_w_before = next(bundle.actor.parameters()).detach().clone()
    stats = sac_update_steps(bundle, num_updates=3, min_buffer_size=4)
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    assert not torch.equal(actor_w_before, next(bundle.actor.parameters()).detach())

    # Deployable SAC actor needs only online observation (no critic_obs / holdout).
    deploy_td = TensorDict({"observation": torch.zeros(env.obs_dim)}, batch_size=torch.Size([]))
    with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
        out_deploy = bundle.actor(deploy_td)
    action_val = float(out_deploy["action"].item())
    assert 0.0 <= action_val <= 1.0

    ckpt_path = tmp_path / "sac_ckpt.pt"
    replay_path = tmp_path / "sac_replay.pt"
    save_sac_checkpoint(ckpt_path, bundle, episode=2, config={"base_lr": 5e-3}, replay_path=replay_path)
    assert ckpt_path.is_file()
    assert replay_path.is_file()

    # Verify min_alpha floor and full checkpoint + replay-buffer resume.
    bundle_resumed = build_asymmetric_sac(
        obs_dim=env.obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        hidden_dim=32,
        gamma=0.998,
        alpha_init=0.06,
        min_alpha=0.05,
        batch_size=4,
    )
    ep_loaded = load_sac_checkpoint(ckpt_path, bundle_resumed, replay_path=replay_path)
    assert ep_loaded == 2
    assert len(bundle_resumed.replay_buffer) == len(bundle.replay_buffer)
    stats_floor = sac_update_steps(bundle_resumed, num_updates=5, min_buffer_size=4)
    assert stats_floor["alpha"] >= 0.05 - 1e-6


def test_divergence_guard_terminates_cleanly_with_finite_reward() -> None:
    """Extreme base LR triggers divergence guard cleanly with finite rewards instead of NaN crash."""
    cache = make_synthetic_bdd_cache(num_images=256, img_size=32, seed=3)
    mae, _ = load_vit_tiny_mae(
        checkpoint_path=None,
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=1,
        num_heads=4,
        decoder_dim=16,
        decoder_depth=1,
        decoder_heads=4,
    )
    env = ContinualMAEEnv(
        mae=mae,
        cache=cache,
        base_lr=1e4,  # intentionally huge to force weight/loss blow-up
        batch_size=32,
        holdout_size=64,
        window_size=4,
        divergence_loss_cap=2.0,
        max_steps=4,
        seed=3,
    )
    td = env.reset()
    td["action"] = torch.tensor([1.0], dtype=torch.float32)
    out = env.step(td)
    assert torch.isfinite(out["next", "reward"]).all()
    assert torch.isfinite(out["next", "observation"]).all()
    assert torch.isfinite(out["next", "critic_obs"]).all()


def test_restore_base_weights_resets_mutated_mae() -> None:
    """restore_base_weights returns the wrapped MAE to its exact pre-adaptation snapshot."""
    cache = make_synthetic_bdd_cache(num_images=256, img_size=32, seed=4)
    mae, _ = load_vit_tiny_mae(
        checkpoint_path=None,
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=1,
        num_heads=4,
        decoder_dim=16,
        decoder_depth=1,
        decoder_heads=4,
    )
    init_params = {k: v.detach().clone() for k, v in mae.state_dict().items()}
    env = ContinualMAEEnv(
        mae=mae,
        cache=cache,
        base_lr=1e-2,
        batch_size=32,
        holdout_size=64,
        window_size=4,
        max_steps=3,
        seed=4,
    )
    td = env.reset()
    td["action"] = torch.tensor([1.0], dtype=torch.float32)
    env.step(td)
    assert any(not torch.equal(init_params[k], v) for k, v in mae.state_dict().items())
    env.restore_base_weights()
    for k, v in mae.state_dict().items():
        assert torch.equal(init_params[k], v)


def test_env_upsampling_and_holdout_target_override() -> None:
    """ContinualMAEEnv upsamples smaller cached images to MAE img_size and honors holdout_target_override."""
    cache = make_synthetic_bdd_cache(num_images=256, img_size=16, seed=9)
    mae, _ = load_vit_tiny_mae(
        checkpoint_path=None,
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=1,
        num_heads=4,
        decoder_dim=16,
        decoder_depth=1,
        decoder_heads=4,
    )
    env = ContinualMAEEnv(
        mae=mae,
        cache=cache,
        base_lr=1e-3,
        batch_size=32,
        holdout_size=64,
        window_size=4,
        max_steps=3,
        holdout_target_override="scene",
        seed=9,
    )
    env.configure_next_episode(regime="timeofday_blocked", seed=123, torch_seed=123)
    td = env.reset()
    for _ in range(3):
        td["action"] = torch.tensor([0.5], dtype=torch.float32)
        out = env.step(td)
        if bool(out["next", "done"].item()):
            break
        td = out["next"]
    assert env.last_episode_summary is not None
    assert env.last_episode_summary.target_name == "scene"
    assert env.last_episode_summary.steps == 3
    assert math.isfinite(env.last_episode_summary.total_reward)
    assert env.last_episode_summary.final_rankme > 0.0


def test_load_cifar100_cache_rejects_invalid_split(tmp_path: Path) -> None:
    """load_cifar100_cache validates the split name before touching disk."""
    with pytest.raises(ValueError, match="Unsupported CIFAR-100 split"):
        load_cifar100_cache(tmp_path, split="invalid", download=False)


def test_logistic_probe_separates_signal_and_penalizes_collapse() -> None:
    """L2-regularized logistic probe scores structured features strictly below collapsed features."""
    gen = torch.Generator().manual_seed(0)
    n, d, c = 200, 32, 10
    labels = torch.arange(n) % c
    protos = torch.randn((c, d), generator=gen) * 0.8
    structured = protos[labels] + torch.randn((n, d), generator=gen) * 0.5
    collapsed = torch.ones((n, d)) + torch.randn((n, d), generator=gen) * 1e-4

    ce_good, acc_good = logistic_probe_loss(structured, labels, num_classes=c, reg=0.5)
    ce_bad, acc_bad = logistic_probe_loss(collapsed, labels, num_classes=c, reg=0.5)
    assert ce_good < math.log(c) - 0.5
    assert ce_bad >= math.log(c) - 0.05
    assert ce_good < ce_bad
    assert acc_good > acc_bad + 0.4
