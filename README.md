# Cross-Environment Generalization of ACT on CALVIN

Course project: training the **ACT** (Action Chunking with Transformers) policy
from [LeRobot](https://huggingface.co/docs/lerobot/act) on the **CALVIN**
benchmark, and studying its **zero-shot cross-environment generalization**.

Three experiments:

| # | Experiment | Train scenes | Eval scenes |
|---|------------|--------------|-------------|
| 1 | Base policy | A | A (held-out val) |
| 2 | Joint multi-env policy (same architecture & hyperparameters) | A + B + C | A/B/C (held-out val) |
| 3 | Zero-shot transfer of both policies | — | **D (never seen)** |

- 📄 Report (PDF): [`report/report.pdf`](report/report.pdf)
- ⚖️ Model weights: see the cloud-storage link in the report (front page)
- 📈 Training curves: logged with [SwanLab](https://swanlab.cn), exported into the report

## 1. Environment setup

```bash
conda create -n lerobot_act python=3.10 -y
conda activate lerobot_act
pip install -r requirements.txt
```

or simply `bash scripts/setup_env.sh`.

> `lerobot==0.3.3` is pinned on purpose: it is the last release that reads the
> LeRobotDataset **v2.1** format used by the provided CALVIN splits
> (lerobot ≥ 0.4 switched to the v3.0 file layout).

## 2. Data preparation

The four CALVIN splits (LeRobot v2.1 format, one directory per scene) are
expected under a single root:

```
$DATA_ROOT/
├── splitA/   # scene A  (6089 episodes, 366k frames)
├── splitB/   # scene B  (6115 episodes, 367k frames)
├── splitC/   # scene C  (5666 episodes, 338k frames)
└── splitD/   # scene D  (5124 episodes, 309k frames)  – never used for training
```

Each split provides a 200×200 static camera, an 84×84 wrist camera, a 15-D
proprioceptive state and 7-D relative end-effector actions at 10 fps. No
parquet conversion is needed — the training code adapts the feature names and
camera resolutions on the fly (see `src/data_utils.py`).

One small one-time metadata patch is required (the provided
`episodes_stats.jsonl` files lack the `count` field that lerobot's stats
aggregation expects; a `.bak` backup is kept):

```bash
python src/patch_meta.py --data-root $DATA_ROOT
```

Optional dataset analysis (figures used in the report):

```bash
python src/dataset_stats.py        --data-root $DATA_ROOT --out assets/dataset_stats
python src/export_sample_frames.py --data-root $DATA_ROOT --out assets/dataset_stats
```

## 3. Train

```bash
export SWANLAB_API_KEY=...       # your SwanLab key

# Experiment 1: scene A only
bash scripts/train_A.sh $DATA_ROOT

# Experiment 2: scenes A+B+C, identical architecture & hyperparameters
bash scripts/train_ABC.sh $DATA_ROOT
```

Both runs train for 100k steps at batch size 64 on a single GPU (~80 GB not
required; an H100/A100 finishes in a few hours). Checkpoints are written to
`outputs/<run-name>/{best,last}` (best = lowest in-domain validation L1).
Training logs (`train/loss`, `train/l1_loss`, `train/kld_loss`,
`val_in_domain/*`, `val_D_zeroshot/*`) stream to SwanLab.

To resume an interrupted run:

```bash
python src/train.py --scenes A --run-name act_A --resume outputs/act_A/last
```

## 4. Test (zero-shot on scene D)

```bash
bash scripts/eval_D.sh $DATA_ROOT
```

This evaluates both checkpoints on 500 episodes of the unseen scene D plus an
in-domain reference on held-out scene-A episodes, writes JSON results to
`outputs/eval/`, renders the report figures into `assets/eval/`, and prints a
LaTeX summary table. Reported metrics (the CALVIN simulator stack is not
required):

- **first-step action L1** — closed-loop control proxy;
- **chunk L1** — the training objective on ground-truth episodes;
- **open-loop L1 vs. chunk offset** — how predictions degrade within a chunk,
  the core evidence for the action-chunking robustness analysis;
- **temporally-ensembled L1** — ACT's inference-time temporal ensembling,
  simulated offline;
- **per-dimension L1** and **gripper open/close sign accuracy**.

## 5. Repository layout

```
src/
├── data_utils.py           # v2.1 dataset adapter, A+B+C mixing, normalization stats
├── train.py                # ACT training loop + SwanLab logging
├── eval_offline.py         # zero-shot offline evaluation on unseen scenes
├── plot_eval.py            # evaluation figures + LaTeX table
├── dataset_stats.py        # dataset statistics figures
└── export_sample_frames.py # scene A/B/C/D sample-frame figure
scripts/
├── setup_env.sh  ├── train_A.sh  ├── train_ABC.sh  └── eval_D.sh
report/                     # LaTeX source of the report
assets/                     # generated figures
```

## 6. Key hyperparameters

| Item | Value |
|------|-------|
| Backbone | ResNet-18 (ImageNet pretrained), shared across the 2 cameras |
| Transformer | 4 enc / 1 dec layers, d_model 512, 8 heads, FFN 3200 |
| VAE | 4 encoder layers, latent dim 32, KL weight 10 |
| Chunk size | 20 (= 2 s at 10 fps; LeRobot's default 100 was tuned for 50 Hz ALOHA) |
| Image input | both cameras resized to 224×224, ImageNet normalization |
| State/action norm. | mean/std from the *training* scenes only |
| Optimizer | AdamW, lr 1e-5 (backbone 1e-5), weight decay 1e-4, grad clip 10 |
| Batch / steps | 64 / 100k, bf16 autocast |
| Loss | L1 (reconstruction) + 10 × KL |
