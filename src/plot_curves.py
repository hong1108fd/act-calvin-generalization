"""Plot training/validation curves from the local metrics mirror
(outputs/<run>/metrics.jsonl, written alongside SwanLab logging).

Usage:
  python src/plot_curves.py --runs outputs/act_A outputs/act_ABC --out assets/curves
"""

import argparse
import json
from pathlib import Path


def load_metric(run_dir: Path, key: str):
    steps, vals = [], []
    with open(run_dir / "metrics.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            if key in rec:
                steps.append(rec["step"])
                vals.append(rec[key])
    return steps, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("assets/curves"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("train/l1_loss", "Training action L1", "train_l1"),
        ("train/kld_loss", "Training KL", "train_kld"),
        ("val_in_domain/l1_loss", "Validation L1 (in-domain)", "val_l1_in_domain"),
        ("val_D_zeroshot/l1_loss", "Validation L1 (zero-shot scene D)", "val_l1_D"),
    ]
    for key, title, fname in panels:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for run_dir in args.runs:
            steps, vals = load_metric(run_dir, key)
            if not steps:
                continue
            ax.plot(steps, vals, label=run_dir.name, linewidth=1.2)
        ax.set_xlabel("Training step")
        ax.set_ylabel(title)
        if key.startswith("train/"):
            ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out / f"{fname}.pdf")
        fig.savefig(args.out / f"{fname}.png", dpi=200)
        print("saved", args.out / f"{fname}.png")

    # combined in-domain vs zero-shot panel
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for run_dir in args.runs:
        for key, ls in [("val_in_domain/l1_loss", "--"), ("val_D_zeroshot/l1_loss", "-")]:
            steps, vals = load_metric(run_dir, key)
            if not steps:
                continue
            tag = "in-domain" if "in_domain" in key else "zero-shot D"
            ax.plot(steps, vals, ls, label=f"{run_dir.name} ({tag})", linewidth=1.2)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation action L1")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / "val_l1_combined.pdf")
    fig.savefig(args.out / "val_l1_combined.png", dpi=200)
    print("saved", args.out / "val_l1_combined.png")


if __name__ == "__main__":
    main()
