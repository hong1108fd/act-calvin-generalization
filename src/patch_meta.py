"""One-time metadata patch for the provided CALVIN splits.

The provided ``meta/episodes_stats.jsonl`` files contain ``min/max/mean/std``
for each feature but lack the ``count`` field that
``lerobot.datasets.compute_stats.aggregate_stats`` requires when constructing a
``LeRobotDataset``. This script adds ``count = [episode length]`` to every
feature's stats (idempotent; a ``.bak`` backup of the original file is kept).

Usage:
  python src/patch_meta.py --data-root /path/to/hw3
"""

import argparse
import json
import shutil
from pathlib import Path

SPLITS = ["A", "B", "C", "D"]


def patch_split(root: Path) -> None:
    meta = root / "meta"
    stats_path = meta / "episodes_stats.jsonl"
    ep_len = {}
    with open(meta / "episodes.jsonl") as f:
        for line in f:
            e = json.loads(line)
            ep_len[e["episode_index"]] = e["length"]

    lines, patched = [], 0
    with open(stats_path) as f:
        for line in f:
            rec = json.loads(line)
            length = ep_len[rec["episode_index"]]
            for feat_stats in rec["stats"].values():
                if "count" not in feat_stats:
                    feat_stats["count"] = [length]
                    patched += 1
            lines.append(json.dumps(rec))

    if patched:
        backup = stats_path.with_suffix(".jsonl.bak")
        if not backup.exists():
            shutil.copy2(stats_path, backup)
        with open(stats_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    print(f"{root.name}: {'patched ' + str(patched) + ' feature stats' if patched else 'already patched, nothing to do'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/aqi/yishihong/hw3"))
    args = ap.parse_args()
    for s in SPLITS:
        patch_split(args.data_root / f"split{s}")


if __name__ == "__main__":
    main()
