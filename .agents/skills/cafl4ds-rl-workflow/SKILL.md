______________________________________________________________________

## name: cafl4ds-rl-workflow description: >- Project-specific paths, Drive locations, checkpoint formats, Colab execution patterns, and offline tooling for cafl4ds Phase 7 RL continual-adaptation experiments (BDD100k & CIFAR-100). Use when building caches, running tests/checks, or launching Phase 7 RL jobs in cafl4ds.

# cafl4ds RL Workflow Reference

## Local Paths & Offline Tooling

- **Raw BDD100k dataset:** `/Users/williammin/cafl4ds_datasets/BDD` (per-image JSON layout under
    `labels/100k/{train,val}/` and `images/100k/{train,val}/`).
- **Pre-resized 224×224 BDD100k caches:**
    - Train (61,591 images, 854 MB): `outputs/bdd100k_224_cache/`
    - Val (8,801 images, 122 MB): `outputs/bdd100k_224_val_cache/`
- **CIFAR-100:** Loaded at native `32×32` `uint8` (~154 MB train / ~31 MB test) via
    `cafl4ds.rl.cache.load_cifar100_cache` and bilinear-upsampled on GPU to `224×224`. Always use
    `--probe-type logistic --probe-reg 0.5` on 20-superclass CIFAR-100 (unconstrained Ridge MSE collapses on 20
    classes).
- **Sandbox offline checks:** `uv run` tries to rebuild `cafl4ds` online inside the sandbox. Run `.venv/bin/python`,
    `.venv/bin/pytest --no-cov <test_file>`, `.venv/bin/ruff check <files>`, `.venv/bin/pre-commit run --files <files>`,
    and `.venv/bin/deptry .` directly.

## Google Drive (`cafl4ds_rl`)

- Root folder `cafl4ds_rl`: `1CoWMY6XkCuNrfdHv2NwzRi4w_KV-RqcQ`
- `bdd100k_224_cache/`: `1Qau9IQhnMvOM-kcj9UXeEt4gIdJ84lYB`
- `bdd100k_224_val_cache/`: `1qq6zApjEH8M4z4675eEM_oVG97YXAAEA`
- `mae_tiny_400e.pth.tar`: `1Pbh0fHA66xWuZ3m_KJlAHjIf0la_x0i9`

## Checkpoint, Colab & Experiment Conventions

- `outputs/mae_tiny_400e.pth.tar` (`MAE-Lite` ViT-Tiny) stores tensors under `module.model.*` and includes **both**
    pretrained encoder and pretrained decoder (`decoder_dim=96`, `depth=1`) — no decoder warmup needed.
- **Colab GPU runs:** Prefer `L4 → T4 → A100`. Launch long jobs **detached** (`start_new_session=True`) on the VM and
    poll logs in short 60–90s `colab exec` calls (avoids ~60-min websocket drops), pass `--resume`, and always download
    artifacts + run `colab stop -s <session>` in a `finally:` block.
- **Deployable actor invariant:** Keep the actor strictly holdout-free (no holdout metrics, no `t/T`).
- Experiment logs live under `docs/experiments/phase7/P7.<study>.<substudy>.md` with artifacts in
    `docs/experiments/phase7/artifacts/` and Drive backups in `cafl4ds_rl`.
