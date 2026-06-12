"""Dataset statistics for the CALVIN splits (A/B/C/D) in LeRobot v2.1 format.

Produces a JSON summary + matplotlib figures used in the report:
  - episode count / frame count / episode-length histogram per split
  - task distribution (top tasks) per split
  - per-dimension action statistics per split (to visualize the action-space
    consistency across scenes, contrasted with the visual shift)

Runs on CPU only, no lerobot dependency (reads meta/*.jsonl directly).

Usage:
  python src/dataset_stats.py --data-root /path/to/hw3 --out assets/dataset_stats
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

SPLITS = ["A", "B", "C", "D"]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def split_summary(root: Path, split: str) -> dict:
    meta = root / f"split{split}" / "meta"
    info = json.load(open(meta / "info.json"))
    episodes = load_jsonl(meta / "episodes.jsonl")
    ep_stats = load_jsonl(meta / "episodes_stats.jsonl")

    lengths = np.array([e["length"] for e in episodes])
    # task name = the part before ':' of the first task string
    task_counter = Counter(e["tasks"][0].split(":")[0] for e in episodes)

    # aggregate per-episode action mean/std into a global mean/std.
    # NOTE: this dataset's episodes_stats.jsonl has no "count" field, so we use
    # the episode length from episodes.jsonl as the weight.
    ep_len = {e["episode_index"]: e["length"] for e in episodes}
    counts, means, stds = [], [], []
    for es in ep_stats:
        s = es["stats"]["actions"]
        counts.append([ep_len[es["episode_index"]]])
        means.append(np.array(s["mean"]))
        stds.append(np.array(s["std"]))
    counts = np.array(counts, dtype=np.float64)  # (E, 1)
    means = np.array(means)  # (E, 7)
    stds = np.array(stds)
    w = counts / counts.sum()
    g_mean = (w * means).sum(0)
    g_var = (w * (stds**2 + (means - g_mean) ** 2)).sum(0)

    return {
        "scene": info.get("scene", split),
        "episodes": info["total_episodes"],
        "frames": info["total_frames"],
        "tasks": info["total_tasks"],
        "fps": info["fps"],
        "ep_len_mean": float(lengths.mean()),
        "ep_len_std": float(lengths.std()),
        "ep_len_min": int(lengths.min()),
        "ep_len_max": int(lengths.max()),
        "task_counter": dict(task_counter),
        "action_mean": g_mean.tolist(),
        "action_std": np.sqrt(g_var).tolist(),
        "_lengths": lengths,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/aqi/yishihong/hw3"))
    ap.add_argument("--out", type=Path, default=Path("assets/dataset_stats"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summaries = {s: split_summary(args.data_root, s) for s in SPLITS}

    # ---------- JSON summary (without private arrays) ----------
    json.dump(
        {s: {k: v for k, v in d.items() if not k.startswith("_")} for s, d in summaries.items()},
        open(args.out / "summary.json", "w"),
        indent=2,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---------- episode length histogram ----------
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for s in SPLITS:
        ax.hist(summaries[s]["_lengths"], bins=30, alpha=0.5, label=f"Scene {s}")
    ax.set_xlabel("Episode length (frames)")
    ax.set_ylabel("#Episodes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "episode_length_hist.pdf")
    fig.savefig(args.out / "episode_length_hist.png", dpi=200)

    # ---------- task distribution (union of top-15 tasks of scene A) ----------
    top_tasks = [t for t, _ in Counter(summaries["A"]["task_counter"]).most_common(15)]
    x = np.arange(len(top_tasks))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, s in enumerate(SPLITS):
        cnt = [summaries[s]["task_counter"].get(t, 0) for t in top_tasks]
        ax.bar(x + (i - 1.5) * width, cnt, width, label=f"Scene {s}")
    ax.set_xticks(x)
    ax.set_xticklabels(top_tasks, rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("#Episodes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "task_distribution.pdf")
    fig.savefig(args.out / "task_distribution.png", dpi=200)

    # ---------- per-dim action mean/std across scenes ----------
    dims = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    x = np.arange(len(dims))
    for i, s in enumerate(SPLITS):
        axes[0].bar(x + (i - 1.5) * 0.2, summaries[s]["action_mean"], 0.2, label=f"Scene {s}")
        axes[1].bar(x + (i - 1.5) * 0.2, summaries[s]["action_std"], 0.2, label=f"Scene {s}")
    for ax, title in zip(axes, ["Action mean", "Action std"]):
        ax.set_xticks(x)
        ax.set_xticklabels(dims, fontsize=7)
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / "action_stats.pdf")
    fig.savefig(args.out / "action_stats.png", dpi=200)

    # ---------- print a LaTeX-ready table ----------
    print("split | scene | episodes | frames | ep_len mean±std [min,max]")
    for s in SPLITS:
        d = summaries[s]
        print(
            f"{s} | {d['scene']} | {d['episodes']} | {d['frames']} | "
            f"{d['ep_len_mean']:.1f}±{d['ep_len_std']:.1f} [{d['ep_len_min']},{d['ep_len_max']}]"
        )


if __name__ == "__main__":
    main()
