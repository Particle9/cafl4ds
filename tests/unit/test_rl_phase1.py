"""Unit tests for Phase 1 RL continual-adaptation modules under ``cafl4ds.rl``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cafl4ds.rl.cache import build_bdd_cache, load_bdd_cache, make_synthetic_bdd_cache
from cafl4ds.rl.checkpoint import load_vit_tiny_mae, warmup_mae_decoder
from cafl4ds.rl.online_stats import OnlineZScoreTracker
from cafl4ds.rl.probes import evaluate_holdout, ridge_probe_loss
from cafl4ds.rl.step import apply_scaled_step, grad_l2_norm
from cafl4ds.rl.streams import sample_episode_split


def _make_fake_bdd_root(tmp_path: Path, n_images: int = 18) -> Path:
    """Create a tiny legacy-format BDD100k directory on disk for cache-builder testing."""
    img_dir = tmp_path / "images" / "100k" / "train"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    weathers = ["clear", "rainy", "overcast"]
    tods = ["daytime", "night", "dawn/dusk"]
    scenes = ["city street", "highway", "residential"]

    records = []
    for i in range(n_images):
        fname = f"img_{i:04d}.jpg"
        arr = np.full((32, 48, 3), fill_value=(i * 13) % 255, dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / fname, format="JPEG")
        records.append(
            {
                "name": fname,
                "attributes": {
                    "weather": weathers[i % len(weathers)],
                    "timeofday": tods[(i // 3) % len(tods)],
                    "scene": scenes[(i // 2) % len(scenes)],
                },
            }
        )
    # Add an undefined record that should be skipped.
    records.append(
        {
            "name": "img_0000.jpg",
            "attributes": {"weather": "undefined", "timeofday": "daytime", "scene": "highway"},
        }
    )
    (lbl_dir / "bdd100k_labels_images_train.json").write_text(json.dumps(records), encoding="utf-8")
    return tmp_path


def test_build_and_load_bdd_cache_tar_and_npy(tmp_path: Path) -> None:
    """Cache builder writes tar and npy formats that round-trip cleanly."""
    bdd_root = _make_fake_bdd_root(tmp_path / "raw", n_images=12)
    cache_tar_dir = build_bdd_cache(
        bdd_root=bdd_root,
        output_dir=tmp_path / "cache_tar",
        split="train",
        img_size=32,
        write_tar=True,
        write_npy=False,
        num_workers=2,
    )
    loaded_tar = load_bdd_cache(cache_tar_dir)
    assert len(loaded_tar) == 12
    assert loaded_tar.images.shape == (12, 3, 32, 32)
    assert loaded_tar.images.dtype == torch.uint8
    assert set(loaded_tar.weather_names.values()) == {"clear", "overcast", "rainy"}

    cache_npy_dir = build_bdd_cache(
        bdd_root=bdd_root,
        output_dir=tmp_path / "cache_npy",
        split="train",
        img_size=32,
        write_tar=False,
        write_npy=True,
        num_workers=2,
    )
    loaded_npy = load_bdd_cache(cache_npy_dir, max_images=8)
    assert len(loaded_npy) == 8
    assert loaded_npy.images.shape == (8, 3, 32, 32)


def test_blended_streams_and_orthogonal_holdout() -> None:
    """Blocked streams use contiguous domain blocks with orthogonal stratified holdout targets."""
    cache = make_synthetic_bdd_cache(num_images=300, img_size=16, seed=7)
    rng = np.random.default_rng(123)

    # Weather-blocked -> timeofday target, contiguous weather blocks in train stream.
    split_w = sample_episode_split(cache, regime="weather_blocked", holdout_size=60, rng=rng)
    assert split_w.target_name == "timeofday"
    assert len(np.intersect1d(split_w.train_indices, split_w.holdout_indices)) == 0
    w_seq = cache.weather.numpy()[split_w.train_indices]
    transitions = int(np.sum(w_seq[1:] != w_seq[:-1]))
    assert transitions == len(np.unique(w_seq)) - 1

    # Time-of-day-blocked -> weather target, contiguous timeofday blocks in train stream.
    split_t = sample_episode_split(cache, regime="timeofday_blocked", holdout_size=60, rng=rng)
    assert split_t.target_name == "weather"
    t_seq = cache.timeofday.numpy()[split_t.train_indices]
    assert int(np.sum(t_seq[1:] != t_seq[:-1])) == len(np.unique(t_seq)) - 1

    # Stratified 50/50 holdout halves both contain every active class.
    mid = len(split_w.holdout_labels) // 2
    assert set(split_w.holdout_labels[:mid].tolist()) == set(range(split_w.num_classes))
    assert set(split_w.holdout_labels[mid:].tolist()) == set(range(split_w.num_classes))


def test_ridge_probe_separates_structured_features() -> None:
    """Closed-form Ridge probe achieves high accuracy and low MSE on well-separated clusters."""
    gen = torch.Generator().manual_seed(0)
    n_per_class = 40
    num_classes = 3
    dim = 16
    centers = torch.eye(num_classes, dim) * 4.0
    fit_z, fit_y, eval_z, eval_y = [], [], [], []
    for c in range(num_classes):
        z_c = centers[c] + 0.3 * torch.randn((n_per_class, dim), generator=gen)
        fit_z.append(z_c[: n_per_class // 2])
        eval_z.append(z_c[n_per_class // 2 :])
        fit_y.append(torch.full((n_per_class // 2,), c, dtype=torch.long))
        eval_y.append(torch.full((n_per_class // 2,), c, dtype=torch.long))

    z = torch.cat(fit_z + eval_z, dim=0)
    y = torch.cat(fit_y + eval_y, dim=0)
    loss, acc = ridge_probe_loss(z, y, num_classes=num_classes, alpha=1.0)
    assert acc > 0.95
    assert loss < 0.15


def test_online_zscore_tracker_bounds_and_clipped_sd() -> None:
    """Online z-score tracker stays finite under zero variance, tracks init ratios, and clips spikes."""
    tracker = OnlineZScoreTracker(
        window_size=4,
        ema_beta=0.9,
        fast_ema_beta=0.8,
        min_std_rankme=0.5,
        min_std_loss=0.05,
        min_std_grad=0.1,
        clip_z=5.0,
        include_init_ratios=True,
    )
    assert tracker.step_dim == 6
    assert tracker.obs_dim == 24

    # Constant stream should stay finite, zero z-scores, and 1.0 init ratios.
    for _ in range(5):
        obs = tracker.observe(batch_rankme=20.0, batch_loss=0.5, unscaled_grad_norm=1.0)
        assert obs.shape == (24,)
        assert np.all(np.isfinite(obs))
        assert obs[-6 + 3] == pytest.approx(1.0)
        assert obs[-6 + 4] == pytest.approx(1.0)
        tracker.record_action(0.75)

    # Massive spike should be symmetrically clipped at +5.0; grad drop lowers grad_to_init < 1.0.
    obs_spike = tracker.observe(batch_rankme=20.0, batch_loss=100.0, unscaled_grad_norm=0.1)
    assert obs_spike[-6 + 1] == pytest.approx(5.0)
    assert obs_spike[-6 + 4] < 1.0
    assert obs_spike[-1] == pytest.approx(0.75)


def test_load_vit_tiny_mae_encoder_only_and_with_decoder(tmp_path: Path) -> None:
    """ViT-Tiny loader handles both encoder+decoder and encoder-only MAE-Lite checkpoints."""
    mae_fresh, has_dec = load_vit_tiny_mae(
        checkpoint_path=None,
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=2,
        num_heads=4,
        decoder_dim=16,
        decoder_depth=1,
        decoder_heads=4,
    )
    assert not has_dec

    # Simulate an MAE-Lite style checkpoint with both encoder and decoder keys + patch_embed.proj remap.
    mae_lite_sd: dict[str, torch.Tensor] = {}
    for k, v in mae_fresh.encoder.state_dict().items():
        if k in ("_mean", "_std"):
            continue
        mae_lite_sd[k.replace("patch_embed.", "patch_embed.proj.")] = v.clone()
    for k, v in mae_fresh.decoder.state_dict().items():
        mapped = (
            k.replace("blocks.", "decoder_blocks.").replace("norm.", "decoder_norm.").replace("pred.", "decoder_pred.")
        )
        mae_lite_sd[mapped] = v.clone()

    full_ckpt = tmp_path / "mae_lite_full.pth.tar"
    torch.save({"model": mae_lite_sd}, full_ckpt)
    mae_loaded, has_dec_full = load_vit_tiny_mae(
        checkpoint_path=full_ckpt,
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=2,
        num_heads=4,
        decoder_heads=4,
    )
    assert has_dec_full
    assert mae_loaded.decoder.decoder_embed.out_features == 16

    # Simulate an encoder-only checkpoint and verify warmup_mae_decoder freezes the encoder.
    enc_only_sd = {k: v for k, v in mae_lite_sd.items() if not k.startswith(("decoder_", "mask_token"))}
    enc_ckpt = tmp_path / "mae_lite_enc_only.pth.tar"
    torch.save({"model": enc_only_sd}, enc_ckpt)
    mae_enc_only, has_dec_enc = load_vit_tiny_mae(
        checkpoint_path=enc_ckpt,
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=2,
        num_heads=4,
        decoder_dim=16,
        decoder_depth=1,
        decoder_heads=4,
    )
    assert not has_dec_enc

    enc_before = mae_enc_only.encoder.cls_token.detach().clone()
    cache = make_synthetic_bdd_cache(num_images=32, img_size=32, seed=1)
    ep0_path = tmp_path / "episode0.pt"
    losses = warmup_mae_decoder(mae_enc_only, cache.images, steps=2, batch_size=16, save_path=ep0_path)
    assert len(losses) == 2
    assert torch.equal(enc_before, mae_enc_only.encoder.cls_token.detach())
    assert ep0_path.is_file()

    # Reload saved episode-0 checkpoint and confirm both encoder + decoder load cleanly.
    _, has_dec_ep0 = load_vit_tiny_mae(
        checkpoint_path=ep0_path,
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=2,
        num_heads=4,
        decoder_heads=4,
    )
    assert has_dec_ep0


def test_apply_scaled_step_skip_and_update_scale() -> None:
    """Option 2 update scaling skips below threshold without touching AdamW state and restores base_lr."""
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
    opt = torch.optim.AdamW(mae.parameters(), lr=1e-2)
    imgs = torch.rand(8, 3, 32, 32)

    # Below skip_threshold: weights and AdamW state must not change.
    w_before = mae.encoder.cls_token.detach().clone()
    loss = mae.training_step(imgs)
    loss.backward()
    assert grad_l2_norm(mae.parameters()) > 0.0
    stepped = apply_scaled_step(
        opt, mae.parameters(), w_t=0.01, base_lr=1e-2, scaling_mode="update_scale", skip_threshold=0.05
    )
    assert not stepped
    assert torch.equal(w_before, mae.encoder.cls_token.detach())
    assert len(opt.state) == 0

    # Above skip_threshold: optimizer steps and base_lr is restored afterward.
    loss = mae.training_step(imgs)
    loss.backward()
    stepped = apply_scaled_step(
        opt, mae.parameters(), w_t=0.5, base_lr=1e-2, scaling_mode="update_scale", skip_threshold=0.05
    )
    assert stepped
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-2)

    # Verify evaluate_holdout runs end-to-end.
    cache = make_synthetic_bdd_cache(num_images=32, img_size=32, seed=2)
    split = sample_episode_split(cache, regime="iid", holdout_size=16, rng=np.random.default_rng(0))
    hm = evaluate_holdout(
        mae,
        cache.images[split.holdout_indices],
        split.holdout_labels,
        num_classes=split.num_classes,
        device=torch.device("cpu"),
    )
    assert hm.probe_loss >= 0.0
    assert 0.0 <= hm.probe_acc <= 1.0
    assert hm.rankme >= 1.0
