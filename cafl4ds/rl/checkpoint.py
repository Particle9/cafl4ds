"""ViT-Tiny MAE checkpoint loading (MAE-Lite & cafl4ds formats) and one-time decoder warmup."""

from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from loguru import logger

from cafl4ds.models.heads import MAEDecoder
from cafl4ds.models.vit import TinyViTEncoder
from cafl4ds.ssl.mae import MAE

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_ENCODER_PREFIXES = ("patch_embed.", "cls_token", "pos_embed", "blocks.", "norm.")
_MAE_LITE_DECODER_PREFIXES = (
    "decoder_embed.",
    "mask_token",
    "decoder_pos_embed",
    "decoder_blocks.",
    "decoder_norm.",
    "decoder_pred.",
)


class NormalizedViTEncoder(TinyViTEncoder):
    """``TinyViTEncoder`` with internal resize and ImageNet normalization matching MAE pretraining."""

    _mean: torch.Tensor
    _std: torch.Tensor

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        imagenet_norm: bool = True,
    ) -> None:
        """Build the normalized ViT encoder."""
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        self._input_size = img_size
        self._imagenet_norm = imagenet_norm
        self.register_buffer("_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def _embed_patches(self, imgs: torch.Tensor) -> torch.Tensor:
        imgs = imgs.to(self._mean.device)
        if imgs.shape[-1] != self._input_size or imgs.shape[-2] != self._input_size:
            imgs = F.interpolate(imgs, size=self._input_size, mode="bilinear", align_corners=False)
        if self._imagenet_norm:
            imgs = (imgs - self._mean) / self._std
        return super()._embed_patches(imgs)


def _extract_raw_state_dict(ckpt: object) -> dict[str, torch.Tensor]:
    """Unwrap common PyTorch / MAE-Lite checkpoint wrappers and strip ``module.`` prefixes."""
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt)!r}")

    raw: dict[object, object] = ckpt
    for key in ("model", "state_dict", "mae_state_dict"):
        if key in ckpt and isinstance(ckpt[key], dict):
            raw = ckpt[key]
            break

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, torch.Tensor):
            cleaned[k.removeprefix("module.").removeprefix("model.")] = v
    return cleaned


def _split_encoder_decoder_state(
    state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Separate encoder and decoder tensors from either cafl4ds or MAE-Lite state dicts."""
    enc_state: dict[str, torch.Tensor] = {}
    dec_state: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith("encoder."):
            sub = k.removeprefix("encoder.").replace("patch_embed.proj.", "patch_embed.")
            if sub not in ("_mean", "_std"):
                enc_state[sub] = v
        elif k.startswith("decoder."):
            dec_state[k.removeprefix("decoder.")] = v
        elif k.startswith(_ENCODER_PREFIXES):
            enc_state[k.replace("patch_embed.proj.", "patch_embed.")] = v
        elif k.startswith(_MAE_LITE_DECODER_PREFIXES):
            mapped = (
                k.replace("decoder_blocks.", "blocks.")
                .replace("decoder_norm.", "norm.")
                .replace("decoder_pred.", "pred.")
            )
            dec_state[mapped] = v
    return enc_state, dec_state


def _infer_decoder_shape(dec_state: dict[str, torch.Tensor], default_heads: int = 16) -> tuple[int, int, int, float]:
    """Infer ``(decoder_dim, depth, num_heads, mlp_ratio)`` from a decoder state dict."""
    decoder_dim = int(dec_state["decoder_embed.weight"].shape[0])
    block_ids = {int(m.group(1)) for k in dec_state if (m := re.match(r"^blocks\.(\d+)\.", k)) is not None}
    depth = max(block_ids) + 1 if block_ids else 1
    mlp_key = "blocks.0.mlp.fc1.weight"
    mlp_ratio = float(dec_state[mlp_key].shape[0] / decoder_dim) if mlp_key in dec_state else 4.0
    # Pick a head count that divides decoder_dim cleanly (standard MAE-Lite uses 16 for dim=512 or 3 for dim=192).
    num_heads = default_heads
    if decoder_dim % num_heads != 0:
        for candidate in (16, 8, 6, 4, 3, 2, 1):
            if decoder_dim % candidate == 0:
                num_heads = candidate
                break
    return decoder_dim, depth, num_heads, mlp_ratio


def load_vit_tiny_mae(
    checkpoint_path: str | Path | None = None,
    img_size: int = 224,
    patch_size: int = 16,
    embed_dim: int = 192,
    depth: int = 12,
    num_heads: int = 3,
    mlp_ratio: float = 4.0,
    decoder_dim: int = 192,
    decoder_depth: int = 4,
    decoder_heads: int = 3,
    decoder_mlp_ratio: float = 4.0,
    mask_ratio: float = 0.75,
    norm_pix_loss: bool = True,
    imagenet_norm: bool = True,
) -> tuple[MAE, bool]:
    """Build a ViT-Tiny MAE and optionally load pretrained ``MAE-Lite`` or ``cafl4ds`` weights.

    Automatically detects whether the checkpoint contains pretrained decoder weights alongside
    the encoder weights.

    Returns:
        ``(mae_model, has_pretrained_decoder)``.
    """
    encoder = NormalizedViTEncoder(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        imagenet_norm=imagenet_norm,
    )

    if checkpoint_path is None:
        decoder = MAEDecoder(
            num_patches=encoder.num_patches,
            encoder_dim=encoder.embed_dim,
            patch_size=encoder.patch_size,
            in_chans=encoder.in_chans,
            decoder_dim=decoder_dim,
            depth=decoder_depth,
            num_heads=decoder_heads,
            mlp_ratio=decoder_mlp_ratio,
        )
        return MAE(encoder, decoder, mask_ratio=mask_ratio, norm_pix_loss=norm_pix_loss), False

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"ViT-Tiny MAE checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    enc_state, dec_state = _split_encoder_decoder_state(_extract_raw_state_dict(ckpt))

    missing_enc, unexpected_enc = encoder.load_state_dict(enc_state, strict=False)
    # _mean and _std are registered buffers not stored in external MAE checkpoints.
    missing_enc = [m for m in missing_enc if m not in ("_mean", "_std")]
    if missing_enc or unexpected_enc:
        raise ValueError(f"ViT-Tiny encoder load mismatch: missing={missing_enc} unexpected={unexpected_enc}")

    has_decoder = "decoder_embed.weight" in dec_state
    if has_decoder:
        d_dim, d_depth, d_heads, d_mlp = _infer_decoder_shape(dec_state, default_heads=decoder_heads)
        decoder = MAEDecoder(
            num_patches=encoder.num_patches,
            encoder_dim=encoder.embed_dim,
            patch_size=encoder.patch_size,
            in_chans=encoder.in_chans,
            decoder_dim=d_dim,
            depth=d_depth,
            num_heads=d_heads,
            mlp_ratio=d_mlp,
        )
        missing_dec, unexpected_dec = decoder.load_state_dict(dec_state, strict=False)
        if missing_dec or unexpected_dec:
            raise ValueError(f"ViT-Tiny decoder load mismatch: missing={missing_dec} unexpected={unexpected_dec}")
        logger.info(f"Loaded ViT-Tiny MAE (encoder + pretrained decoder dim={d_dim} depth={d_depth}) from {path}")
    else:
        decoder = MAEDecoder(
            num_patches=encoder.num_patches,
            encoder_dim=encoder.embed_dim,
            patch_size=encoder.patch_size,
            in_chans=encoder.in_chans,
            decoder_dim=decoder_dim,
            depth=decoder_depth,
            num_heads=decoder_heads,
            mlp_ratio=decoder_mlp_ratio,
        )
        logger.warning(
            f"Loaded ViT-Tiny encoder from {path}, but NO pretrained decoder weights were found. "
            "Run warmup_mae_decoder() once to create a fixed episode-0 checkpoint."
        )

    return MAE(encoder, decoder, mask_ratio=mask_ratio, norm_pix_loss=norm_pix_loss), has_decoder


def warmup_mae_decoder(
    mae: MAE,
    images_u8: torch.Tensor,
    steps: int = 200,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: torch.device | None = None,
    use_bf16: bool = False,
    save_path: str | Path | None = None,
) -> list[float]:
    """One-time decoder warmup with a frozen encoder so continual episodes start cleanly."""
    dev = device if device is not None else torch.device("cpu")
    mae.to(dev)
    mae.train()
    for p in mae.encoder.parameters():
        p.requires_grad_(False)
    for p in mae.decoder.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(mae.decoder.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    n = images_u8.shape[0]
    losses: list[float] = []
    autocast_ctx = (
        torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if use_bf16 and dev.type == "cuda"
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )

    try:
        for step in range(steps):
            idx = torch.randint(0, n, (min(batch_size, n),))
            batch = images_u8[idx].to(dev, non_blocking=True).float().div_(255.0)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx:
                loss = mae.training_step(batch)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            if (step + 1) % 50 == 0 or step + 1 == steps:
                logger.info(f"decoder warmup step {step + 1}/{steps}: loss={losses[-1]:.4f}")
    finally:
        for p in mae.encoder.parameters():
            p.requires_grad_(True)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mae_state_dict": mae.state_dict()}, out)
        logger.info(f"Saved combined episode-0 ViT-Tiny MAE checkpoint to {out}")

    return losses
