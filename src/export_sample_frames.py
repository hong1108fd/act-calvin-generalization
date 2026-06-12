"""Export sample camera frames from each CALVIN scene (A/B/C/D) to illustrate
the visual distribution shift across environments in the report.

Usage:
  python src/export_sample_frames.py --data-root /path/to/hw3 --out assets/dataset_stats
"""

import argparse
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SPLITS = ["A", "B", "C", "D"]


def first_frame(root: Path, split: str, key: str, episode: int = 0) -> Image.Image:
    pf = pq.ParquetFile(root / f"split{split}" / "data" / "chunk-000" / f"episode_{episode:06d}.parquet")
    col = pf.read_row_group(0, columns=[key])[key]
    return Image.open(io.BytesIO(col[0]["bytes"].as_py()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/aqi/yishihong/hw3"))
    ap.add_argument("--out", type=Path, default=Path("assets/dataset_stats"))
    ap.add_argument("--episode", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.2))
    for j, s in enumerate(SPLITS):
        for i, key in enumerate(["image", "wrist_image"]):
            img = first_frame(args.data_root, s, key, args.episode)
            axes[i, j].imshow(np.asarray(img))
            axes[i, j].set_axis_off()
            if i == 0:
                axes[i, j].set_title(f"Scene {s}", fontsize=11)
        img.save(args.out / f"scene{s}_{args.episode}_wrist.png")
    axes[0, 0].set_ylabel("static")
    fig.tight_layout()
    fig.savefig(args.out / "scene_samples.pdf")
    fig.savefig(args.out / "scene_samples.png", dpi=200)
    print("saved", args.out / "scene_samples.png")


if __name__ == "__main__":
    main()
