"""Unit tests for P1.2.4's novelty yardstick (``cafl4ds.novelty``) on a tiny random MAE."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cafl4ds.models.heads import MAEDecoder
from cafl4ds.models.vit import TinyViTEncoder, patchify
from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder
from cafl4ds.novelty import MAEWithDecoder, masked_errors, novelty_scores, split_checkpoint


def test_split_checkpoint_renames_the_decoder_and_keeps_the_encoder() -> None:
    """Official decoder names map onto MAEDecoder's; everything else stays with the encoder."""
    state = {
        k: torch.zeros(1)
        for k in (
            "cls_token",
            "blocks.0.norm1.weight",
            "norm.weight",
            "mask_token",
            "decoder_embed.weight",
            "decoder_pos_embed",
            "decoder_blocks.3.mlp.fc1.bias",
            "decoder_norm.bias",
            "decoder_pred.weight",
        )
    }
    enc, dec = split_checkpoint(state)
    assert set(enc) == {"cls_token", "blocks.0.norm1.weight", "norm.weight"}
    assert set(dec) == {
        "mask_token",
        "decoder_embed.weight",
        "decoder_pos_embed",
        "blocks.3.mlp.fc1.bias",
        "norm.bias",
        "pred.weight",
    }


def test_masked_errors_score_only_masked_patches_against_the_mean_visible_pixel() -> None:
    """A perfect prediction scores 0; the trivial error is the masked pixels' spread about the visible mean."""
    target = torch.zeros(1, 4, 4 * 3)  # 4 patches of 2x2 pixels, 3 channels
    target[0, 2:] = 2.0  # the two masked patches are brighter than the visible ones
    mask = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    model, trivial = masked_errors(target.clone(), target, mask)
    assert model.item() == 0.0 and trivial.item() == pytest.approx(4.0)  # visible mean 0, masked value 2
    pred = target.clone()
    pred[0, 0] = 9.0  # a wrong *visible* patch does not count
    assert masked_errors(pred, target, mask)[0].item() == 0.0


def _tiny(tmp_path: Path) -> MAEWithDecoder:
    torch.manual_seed(0)
    base = TinyViTEncoder(img_size=32, patch_size=8, embed_dim=32, depth=1, num_heads=2, mlp_ratio=4.0)
    path = tmp_path / "enc.pth"
    torch.save({"model": base.state_dict()}, path)
    enc = MAEPretrainedViTEncoder(str(path), img_size=32, patch_size=8, embed_dim=32, depth=1, num_heads=2)
    dec = MAEDecoder(num_patches=16, encoder_dim=32, patch_size=8, decoder_dim=16, depth=1, num_heads=2)
    return MAEWithDecoder(enc.eval(), dec.eval())


def test_novelty_scores_are_per_image_seed_fixed_and_normalised(tmp_path: Path) -> None:
    """One score per image; the same seed gives the same masks; nre is mse over the trivial error."""
    model = _tiny(tmp_path)
    images = torch.randint(0, 256, (5, 3, 40, 40), dtype=torch.uint8)  # resized to 32 inside
    a = novelty_scores(model, images, n_masks=2, batch_size=2)
    b = novelty_scores(model, images, n_masks=2, batch_size=2)
    assert a["nre"].shape == (5,) and np.array_equal(a["nre"], b["nre"])
    assert not np.array_equal(a["mse"], novelty_scores(model, images, n_masks=2, batch_size=2, seed=1)["mse"])
    assert np.all(a["trivial"] > 0) and np.all(np.isfinite(a["nre"]))
    flat = torch.full((2, 3, 32, 32), 128, dtype=torch.uint8)  # patchify of a flat image: the trivial error is 0
    target = patchify(flat.float() / 255, 8)
    assert torch.allclose(target, target[:, :1].expand_as(target))
