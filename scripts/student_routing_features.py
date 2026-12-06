"""Read detached patch features from the current student's shared transformer trunk."""

import torch


@torch.no_grad()
def extract_student_patch_features(  # noqa: C901 - validate and preserve one read-only feature pass atomically.
    model: torch.nn.Module,
    images: torch.Tensor,
    *,
    stop_before_block: int,
    microbatch_size: int = 16,
) -> torch.Tensor:
    """Read unmasked row-major patches before routing, preserving parameters, modes and RNG state.

    ``model`` may be an MAE student or its encoder. Only the dense shared blocks before
    ``stop_before_block`` execute; no expert output or reconstruction target feeds back
    into the routing features. The encoder's own patch embedding normalizes inputs.
    """
    encoder = getattr(model, "encoder", model)
    if isinstance(stop_before_block, bool) or not isinstance(stop_before_block, int):
        raise ValueError("stop_before_block must be an integer.")
    if not 0 <= stop_before_block < len(encoder.blocks):
        raise ValueError("stop_before_block must identify a block within the encoder.")
    if isinstance(microbatch_size, bool) or not isinstance(microbatch_size, int) or microbatch_size < 1:
        raise ValueError("microbatch_size must be a positive integer.")
    if images.ndim != 4 or len(images) < 1:
        raise ValueError("Student features require a nonempty batch of RGB images.")
    for block in encoder.blocks[:stop_before_block]:
        if hasattr(block.mlp, "experts"):
            raise ValueError("Student routing features must stop before every MoE block.")
    modes = [(module, module.training) for module in encoder.modules()]
    target_device = encoder.pos_embed.device
    cuda_devices = [target_device.index or 0] if target_device.type == "cuda" else []
    pieces = []
    try:
        encoder.eval()
        with torch.random.fork_rng(devices=cuda_devices):
            for batch in images.split(microbatch_size):
                tokens = encoder._embed_patches(batch.detach().to(target_device))
                cls = (encoder.cls_token + encoder.pos_embed[:, :1]).expand(len(batch), -1, -1)
                tokens = torch.cat([cls, tokens], dim=1)
                for block in encoder.blocks[:stop_before_block]:
                    tokens = block.forward_with_aux(tokens, deterministic=True).features
                pieces.append(tokens[:, 1:].detach().float())
        features = torch.cat(pieces)
        expected = (len(images), encoder.num_patches, encoder.embed_dim)
        if tuple(features.shape) != expected or not torch.isfinite(features).all():
            raise ValueError("Invalid or nonfinite student patch features.")
        return features
    finally:
        for module, was_training in modes:
            module.training = was_training
