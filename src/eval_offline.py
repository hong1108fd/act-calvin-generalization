"""Zero-shot offline evaluation of a trained ACT policy on unseen CALVIN scenes.

Running the full CALVIN simulator requires a legacy PyBullet/EGL stack, so —
as allowed by the assignment ("成功率 Success Rate 或动作误差") — we evaluate
*action error* against the ground-truth demonstrations of scene D, which the
models never saw during training.

For every frame t of every evaluated episode the policy predicts a full action
chunk \hat{a}_{t:t+K}. From these we report:

1. ``l1_first_step``  – L1 between the first predicted action and the ground
   truth at t (closed-loop control proxy; this is the action that would be
   executed with n_action_steps=1).
2. ``l1_chunk``       – L1 averaged over all valid offsets of the chunk
   (the training objective, comparable to the train/val curves).
3. ``l1_per_offset``  – L1 as a function of the offset k inside the chunk,
   i.e. how quickly open-loop predictions degrade. Comparing this curve
   in-domain vs. zero-shot shows how action chunking behaves under the
   visual distribution shift.
4. ``l1_temporal_ensemble`` – L1 of the temporally ensembled action (ACT's
   inference-time mechanism: exponentially weighted average over all chunks
   that cover step t), simulated offline.
5. per-dimension L1 of the first-step action (xyz / euler / gripper), plus
   the sign-accuracy of the gripper open/close command.

Usage:
  python src/eval_offline.py --checkpoint outputs/act_A/best --scenes D --run-name act_A
  python src/eval_offline.py --checkpoint outputs/act_A/best --scenes A --in-domain-val --run-name act_A
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_utils import IMAGE_KEYS, STATE_KEY, build_lerobot_dataset, train_val_episode_split

ACTION_DIM_NAMES = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/aqi/yishihong/hw3"))
    ap.add_argument("--scenes", nargs="+", default=["D"], choices=["A", "B", "C", "D"])
    ap.add_argument("--in-domain-val", action="store_true",
                    help="evaluate only the held-out validation episodes of the scene "
                         "(use for scenes the model was trained on)")
    ap.add_argument("--n-episodes", type=int, default=500, help="episodes per scene (0 = all)")
    ap.add_argument("--n-val-episodes", type=int, default=200, help="must match training")
    ap.add_argument("--ensemble-coeff", type=float, default=0.01, help="ACT temporal ensembling coeff")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-frames", type=int, default=64)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=1000)
    return ap.parse_args()


def resize(img: torch.Tensor, size: int) -> torch.Tensor:
    if img.shape[-1] == size and img.shape[-2] == size:
        return img
    return torch.nn.functional.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)


@torch.no_grad()
def predict_episode_chunks(policy, ds, episode_index, args) -> tuple[np.ndarray, np.ndarray]:
    """Predict an action chunk at *every* frame of one episode.

    `episode_index` is the original episode index (the rebuilt
    episode_data_index from data_utils is addressed by original index).
    Returns (pred_chunks: (T, K, 7), gt_actions: (T, 7))."""
    from_idx = ds.episode_data_index["from"][episode_index].item()
    to_idx = ds.episode_data_index["to"][episode_index].item()
    frames = [ds[i] for i in range(from_idx, to_idx)]
    gt = torch.stack([f["actions"][0] for f in frames]).numpy()  # first delta == a_t

    preds = []
    for s in range(0, len(frames), args.batch_frames):
        chunk = frames[s : s + args.batch_frames]
        batch = {
            STATE_KEY[1]: torch.stack([f["state"] for f in chunk]).to(args.device),
        }
        for old, new in IMAGE_KEYS.items():
            imgs = torch.stack([f[old] for f in chunk]).to(args.device)
            batch[new] = resize(imgs, args.image_size)
        with torch.autocast(device_type=args.device, dtype=torch.bfloat16,
                            enabled=args.amp and args.device == "cuda"):
            actions = policy.predict_action_chunk(batch)  # (B, K, 7), unnormalized
        preds.append(actions.float().cpu())
    return torch.cat(preds).numpy(), gt


def temporal_ensemble(pred_chunks: np.ndarray, coeff: float) -> np.ndarray:
    """Simulate ACT temporal ensembling offline.

    pred_chunks[t, k] is the action predicted *at* frame t *for* frame t+k.
    The ensembled action for frame t averages pred_chunks[t-k, k] over all
    valid k with weights w_i = exp(-coeff * i) where i orders predictions from
    oldest (i=0, highest weight for coeff>0) to newest, matching
    lerobot's ACTTemporalEnsembler / Algorithm 2 of the ACT paper."""
    T, K, D = pred_chunks.shape
    out = np.zeros((T, D))
    for t in range(T):
        ks = np.arange(0, min(t + 1, K))  # k: how many steps ago the chunk was predicted
        w = np.exp(-coeff * (ks.max() - ks))  # oldest (largest k) -> i=0 -> weight 1
        w /= w.sum()
        out[t] = (w[:, None] * pred_chunks[t - ks, ks]).sum(0)
    return out


def evaluate_scene(policy, root: Path, episodes: list[int], args) -> dict:
    K = policy.config.chunk_size
    ds = build_lerobot_dataset(root, episodes, chunk_size=K)

    first_l1, chunk_l1 = [], []
    per_dim_l1 = []
    per_offset_sum = np.zeros(K)
    per_offset_cnt = np.zeros(K)
    ens_l1 = []
    grip_correct, grip_total = 0, 0

    for ep in episodes:
        pred, gt = predict_episode_chunks(policy, ds, ep, args)  # (T,K,7), (T,7)
        T = gt.shape[0]
        # 1) closed-loop proxy: first action of each chunk
        err_first = np.abs(pred[:, 0] - gt)  # (T,7)
        first_l1.append(err_first.mean())
        per_dim_l1.append(err_first.mean(0))
        # gripper sign accuracy (CALVIN gripper command is ±1)
        grip_correct += (np.sign(pred[:, 0, 6]) == np.sign(gt[:, 6])).sum()
        grip_total += T
        # 2/3) open-loop drift within the chunk
        ep_chunk_err = []
        for k in range(K):
            valid = T - k
            if valid <= 0:
                break
            e = np.abs(pred[:valid, k] - gt[k:]).mean()
            per_offset_sum[k] += e * valid
            per_offset_cnt[k] += valid
            ep_chunk_err.append(e)
        chunk_l1.append(np.mean(ep_chunk_err))
        # 4) temporal ensembling
        ens = temporal_ensemble(pred, args.ensemble_coeff)
        ens_l1.append(np.abs(ens - gt).mean())

    per_dim = np.stack(per_dim_l1).mean(0)
    return {
        "n_episodes": len(episodes),
        "l1_first_step": float(np.mean(first_l1)),
        "l1_chunk": float(np.mean(chunk_l1)),
        "l1_temporal_ensemble": float(np.mean(ens_l1)),
        "l1_per_offset": (per_offset_sum / np.maximum(per_offset_cnt, 1)).tolist(),
        "l1_per_dim_first_step": {n: float(v) for n, v in zip(ACTION_DIM_NAMES, per_dim)},
        "gripper_sign_accuracy": float(grip_correct / grip_total),
    }


def main():
    args = parse_args()
    np.random.seed(args.seed)
    from lerobot.policies.act.modeling_act import ACTPolicy

    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.to(args.device)
    policy.eval()
    print(f"[model] loaded {args.checkpoint} (chunk_size={policy.config.chunk_size}) on {args.device}")

    results = {"checkpoint": str(args.checkpoint), "run_name": args.run_name, "args": {k: str(v) for k, v in vars(args).items()}}
    for scene in args.scenes:
        root = args.data_root / f"split{scene}"
        train_eps, val_eps = train_val_episode_split(root, args.n_val_episodes)
        episodes = val_eps if args.in_domain_val else (train_eps + val_eps)
        if args.n_episodes and len(episodes) > args.n_episodes:
            episodes = list(np.random.choice(episodes, args.n_episodes, replace=False))
            episodes = sorted(int(e) for e in episodes)
        print(f"[eval] scene {scene}: {len(episodes)} episodes ...")
        res = evaluate_scene(policy, root, episodes, args)
        results[f"scene_{scene}"] = res
        print(json.dumps({k: v for k, v in res.items() if k != "l1_per_offset"}, indent=2))

    args.out.mkdir(parents=True, exist_ok=True)
    tag = "val" if args.in_domain_val else "full"
    out_path = args.out / f"{args.run_name}_scenes{''.join(args.scenes)}_{tag}.json"
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
