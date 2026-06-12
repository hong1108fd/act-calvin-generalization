"""Train LeRobot ACT on CALVIN splits with SwanLab logging.

Two course experiments share this script and the exact same architecture and
hyperparameters; only the training scenes differ:

  # 1) base policy, scene A only
  python src/train.py --scenes A --run-name act_A

  # 2) joint multi-environment policy, scenes A+B+C
  python src/train.py --scenes A B C --run-name act_ABC

During training we periodically evaluate the action L1 loss on
  - a held-out validation set from the *training* scenes (in-domain), and
  - a held-out subset of scene D (zero-shot, never trained on),
so the generalization gap is visible directly in the SwanLab curves.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_utils import (
    ACTION_KEY,
    IMAGE_KEYS,
    STATE_KEY,
    build_adapted_dataset,
    make_policy_stats,
    train_val_episode_split,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/aqi/yishihong/hw3"))
    ap.add_argument("--scenes", nargs="+", default=["A"], choices=["A", "B", "C"])
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    # --- optimization (kept identical between the A and ABC runs) ---
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    # --- ACT architecture (LeRobot defaults unless noted) ---
    ap.add_argument("--chunk-size", type=int, default=20,
                    help="action chunk length; CALVIN runs at 10 fps and episodes are "
                         "~60 frames, so 20 steps = 2 s (the LeRobot default of 100 was "
                         "tuned for 50 Hz ALOHA and would exceed episode length)")
    ap.add_argument("--dim-model", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--dim-feedforward", type=int, default=3200)
    ap.add_argument("--n-encoder-layers", type=int, default=4)
    ap.add_argument("--n-decoder-layers", type=int, default=1)
    ap.add_argument("--n-vae-encoder-layers", type=int, default=4)
    ap.add_argument("--latent-dim", type=int, default=32)
    ap.add_argument("--kl-weight", type=float, default=10.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--vision-backbone", type=str, default="resnet18")
    ap.add_argument("--image-size", type=int, default=224)
    # --- data / eval / logging ---
    ap.add_argument("--n-val-episodes", type=int, default=200, help="held-out episodes per scene")
    ap.add_argument("--limit-episodes", type=int, default=0,
                    help="debug: cap the number of train/val episodes per scene (0 = no cap)")
    ap.add_argument("--val-freq", type=int, default=2500)
    ap.add_argument("--val-batches", type=int, default=40)
    ap.add_argument("--save-freq", type=int, default=10_000)
    ap.add_argument("--log-freq", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--swanlab", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--swanlab-project", type=str, default="act-calvin-generalization")
    ap.add_argument("--resume", type=Path, default=None, help="checkpoint dir to resume from")
    return ap.parse_args()


def build_policy(args, stats):
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    input_features = {
        new: PolicyFeature(type=FeatureType.VISUAL, shape=(3, args.image_size, args.image_size))
        for new in IMAGE_KEYS.values()
    }
    input_features[STATE_KEY[1]] = PolicyFeature(type=FeatureType.STATE, shape=(15,))
    output_features = {ACTION_KEY[1]: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}

    cfg = ACTConfig(
        n_obs_steps=1,
        chunk_size=args.chunk_size,
        n_action_steps=args.chunk_size,
        input_features=input_features,
        output_features=output_features,
        normalization_mapping={
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        },
        vision_backbone=args.vision_backbone,
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1",
        dim_model=args.dim_model,
        n_heads=args.n_heads,
        dim_feedforward=args.dim_feedforward,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        use_vae=True,
        latent_dim=args.latent_dim,
        n_vae_encoder_layers=args.n_vae_encoder_layers,
        dropout=args.dropout,
        kl_weight=args.kl_weight,
        optimizer_lr=args.lr,
        optimizer_weight_decay=args.weight_decay,
        optimizer_lr_backbone=args.lr_backbone,
        device=args.device,
    )
    return ACTPolicy(cfg, dataset_stats=stats)


def to_device(batch, device, non_blocking=True):
    return {k: (v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@torch.no_grad()
def run_validation(policy, loader, device, max_batches, amp_dtype):
    # ACT's VAE encoder only runs in train mode, so the full training objective
    # (L1 + KL) is only computable with the module in train mode. Keep train
    # mode but disable the stochastic/stateful parts for a deterministic
    # validation loss (the ResNet BatchNorms are frozen in lerobot's ACT anyway).
    policy.train()
    for m in policy.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.modules.batchnorm._BatchNorm)):
            m.eval()
    sums, n = {}, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = to_device(batch, device)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, loss_dict = policy.forward(batch)
        loss_dict = dict(loss_dict)
        loss_dict["loss"] = loss.item()
        bs = batch[ACTION_KEY[1]].shape[0]
        for k, v in loss_dict.items():
            v = v.item() if isinstance(v, torch.Tensor) else float(v)
            sums[k] = sums.get(k, 0.0) + v * bs
        n += bs
    policy.train()
    return {k: v / n for k, v in sums.items()}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device
    amp_dtype = torch.bfloat16 if (args.amp and device == "cuda") else None

    out_dir = args.out_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({k: str(v) for k, v in vars(args).items()}, open(out_dir / "args.json", "w"), indent=2)

    # ---------------- datasets ----------------
    train_roots = [args.data_root / f"split{s}" for s in args.scenes]
    splits = [train_val_episode_split(r, args.n_val_episodes) for r in train_roots]
    train_eps = [tr for tr, _ in splits]
    val_eps = [va for _, va in splits]
    if args.limit_episodes:
        train_eps = [e[: args.limit_episodes] for e in train_eps]
        val_eps = [e[: args.limit_episodes] for e in val_eps]

    print(f"[data] train scenes={args.scenes} episodes={sum(len(e) for e in train_eps)}")
    stats = make_policy_stats(train_roots, train_eps)

    train_ds = build_adapted_dataset(train_roots, train_eps, args.chunk_size, args.image_size)
    val_ds = build_adapted_dataset(train_roots, val_eps, args.chunk_size, args.image_size)
    d_root = args.data_root / "splitD"
    _, d_val_eps = train_val_episode_split(d_root, args.n_val_episodes)
    valD_ds = build_adapted_dataset([d_root], [d_val_eps], args.chunk_size, args.image_size)
    print(f"[data] train={len(train_ds)} val_in_domain={len(val_ds)} val_D={len(valD_ds)} frames")

    dl_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **dl_kwargs)
    val_kwargs = {**dl_kwargs, "num_workers": min(4, args.num_workers)}
    val_loader = DataLoader(val_ds, shuffle=True, **val_kwargs)
    valD_loader = DataLoader(valD_ds, shuffle=True, **val_kwargs)

    # ---------------- policy & optimizer ----------------
    policy = build_policy(args, stats)
    policy.to(device)
    policy.train()
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"[model] ACT params={n_params/1e6:.1f}M device={device} amp={amp_dtype}")

    backbone_params = [p for n, p in policy.named_parameters() if "backbone" in n and p.requires_grad]
    other_params = [p for n, p in policy.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.lr_backbone},
        ],
        weight_decay=args.weight_decay,
    )

    start_step = 0
    if args.resume is not None:
        state = torch.load(args.resume / "training_state.pt", map_location=device, weights_only=True)
        from safetensors.torch import load_model
        load_model(policy, str(args.resume / "model.safetensors"), device=device)
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        print(f"[resume] from {args.resume} at step {start_step}")

    # ---------------- logging (SwanLab + local jsonl mirror) ----------------
    swanlab = None
    if args.swanlab:
        import swanlab as _swanlab

        swanlab = _swanlab
        swanlab.init(
            project=args.swanlab_project,
            experiment_name=args.run_name,
            config={**{k: str(v) for k, v in vars(args).items()}, "n_params": n_params},
        )

    metrics_f = open(out_dir / "metrics.jsonl", "a")

    def log_metrics(log, step):
        if swanlab:
            swanlab.log(log, step=step)
        metrics_f.write(json.dumps({"step": step, **log}) + "\n")
        metrics_f.flush()

    def save_checkpoint(tag, step):
        ckpt = out_dir / tag
        if ckpt.exists():
            shutil.rmtree(ckpt)
        policy.save_pretrained(ckpt)
        torch.save({"step": step, "optimizer": optimizer.state_dict()}, ckpt / "training_state.pt")
        print(f"[ckpt] saved {ckpt}")

    # ---------------- train loop ----------------
    best_val_l1 = float("inf")
    step = start_step
    t0 = time.time()
    window = {"loss": 0.0, "l1_loss": 0.0, "kld_loss": 0.0, "n": 0}
    data_iter = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)
        batch = to_device(batch, device)

        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, loss_dict = policy.forward(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
        optimizer.step()
        step += 1

        window["loss"] += loss.item()
        for k in ("l1_loss", "kld_loss"):
            if k in loss_dict:
                v = loss_dict[k]
                window[k] += v.item() if isinstance(v, torch.Tensor) else float(v)
        window["n"] += 1

        if step % args.log_freq == 0:
            n = window["n"]
            sps = n * args.batch_size / (time.time() - t0)
            log = {
                "train/loss": window["loss"] / n,
                "train/l1_loss": window["l1_loss"] / n,
                "train/kld_loss": window["kld_loss"] / n,
                "train/grad_norm": float(grad_norm),
                "train/samples_per_sec": sps,
                "train/lr": optimizer.param_groups[0]["lr"],
            }
            print(f"[{step}/{args.steps}] " + " ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in log.items()))
            log_metrics(log, step)
            window = {"loss": 0.0, "l1_loss": 0.0, "kld_loss": 0.0, "n": 0}
            t0 = time.time()

        if step % args.val_freq == 0 or step == args.steps:
            val_in = run_validation(policy, val_loader, device, args.val_batches, amp_dtype)
            val_d = run_validation(policy, valD_loader, device, args.val_batches, amp_dtype)
            log = {f"val_in_domain/{k}": v for k, v in val_in.items()}
            log.update({f"val_D_zeroshot/{k}": v for k, v in val_d.items()})
            print(f"[val @ {step}] in_domain_l1={val_in.get('l1_loss', -1):.4f} D_zeroshot_l1={val_d.get('l1_loss', -1):.4f}")
            log_metrics(log, step)
            if val_in.get("l1_loss", float("inf")) < best_val_l1:
                best_val_l1 = val_in["l1_loss"]
                save_checkpoint("best", step)
            t0 = time.time()

        if step % args.save_freq == 0 and step != args.steps:
            save_checkpoint("last", step)
            t0 = time.time()

    save_checkpoint("last", step)
    metrics_f.close()
    if swanlab:
        swanlab.finish()
    print(f"[done] best in-domain val l1={best_val_l1:.4f}; checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
