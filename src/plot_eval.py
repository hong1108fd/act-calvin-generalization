"""Plot the offline evaluation results produced by eval_offline.py.

Generates the report figures:
  - open-loop L1 vs. chunk offset, comparing {act_A, act_ABC} x {in-domain A, zero-shot D}
  - per-dimension first-step L1 bars
  - a LaTeX-ready summary table printed to stdout

Usage:
  python src/plot_eval.py --eval-dir outputs/eval --out assets/eval
"""

import argparse
import json
from pathlib import Path

import numpy as np

RUNS = ["act_A", "act_ABC"]
RUN_LABELS = {"act_A": "ACT (A only)", "act_ABC": "ACT (A+B+C)"}


def load(eval_dir: Path, run: str, scene: str, tag: str):
    path = eval_dir / f"{run}_scenes{scene}_{tag}.json"
    if not path.exists():
        return None
    return json.load(open(path))[f"scene_{scene}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--out", type=Path, default=Path("assets/eval"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {}
    for run in RUNS:
        results[(run, "D")] = load(args.eval_dir, run, "D", "full")
        results[(run, "A")] = load(args.eval_dir, run, "A", "val")

    # ---------- open-loop drift curves ----------
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    styles = {("act_A", "A"): ("C0", "--"), ("act_A", "D"): ("C0", "-"),
              ("act_ABC", "A"): ("C1", "--"), ("act_ABC", "D"): ("C1", "-")}
    for (run, scene), res in results.items():
        if res is None:
            continue
        c, ls = styles[(run, scene)]
        label = f"{RUN_LABELS[run]} on {'D (zero-shot)' if scene == 'D' else 'A (in-domain)'}"
        ax.plot(res["l1_per_offset"], color=c, linestyle=ls, label=label)
    ax.set_xlabel("Chunk offset $k$ (steps ahead)")
    ax.set_ylabel("Action L1 error")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / "openloop_drift.pdf")
    fig.savefig(args.out / "openloop_drift.png", dpi=200)

    # ---------- per-dimension bars (zero-shot D) ----------
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    dims = None
    for i, run in enumerate(RUNS):
        res = results[(run, "D")]
        if res is None:
            continue
        dims = list(res["l1_per_dim_first_step"].keys())
        vals = list(res["l1_per_dim_first_step"].values())
        x = np.arange(len(dims))
        ax.bar(x + (i - 0.5) * 0.35, vals, 0.35, label=RUN_LABELS[run])
    if dims:
        ax.set_xticks(np.arange(len(dims)))
        ax.set_xticklabels(dims, fontsize=8)
    ax.set_ylabel("First-step L1 on scene D")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "per_dim_l1_D.pdf")
    fig.savefig(args.out / "per_dim_l1_D.png", dpi=200)

    # ---------- LaTeX summary table ----------
    print("\n% ---- paste into the report ----")
    print(r"\begin{tabular}{llcccc}")
    print(r"\toprule")
    print(r"Model & Eval scene & First-step L1 $\downarrow$ & Chunk L1 $\downarrow$ & Ensemble L1 $\downarrow$ & Gripper acc.\ $\uparrow$ \\")
    print(r"\midrule")
    for run in RUNS:
        for scene, name in [("A", "A (in-domain val)"), ("D", "D (zero-shot)")]:
            res = results[(run, scene)]
            if res is None:
                print(f"% missing: {run} scene {scene}")
                continue
            print(
                f"{RUN_LABELS[run]} & {name} & "
                f"{res['l1_first_step']:.4f} & {res['l1_chunk']:.4f} & "
                f"{res['l1_temporal_ensemble']:.4f} & {res['gripper_sign_accuracy']:.3f} \\\\"
            )
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()
