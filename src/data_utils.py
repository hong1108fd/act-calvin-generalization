"""Dataset utilities for training LeRobot ACT on the CALVIN A/B/C/D splits.

The provided datasets are in LeRobot v2.1 format but use GR00T-style feature
names (``image``, ``wrist_image``, ``state``, ``actions``) instead of the
LeRobot policy convention (``observation.images.*``, ``observation.state``,
``action``). Instead of rewriting ~70 GB of parquet files, we wrap
``LeRobotDataset`` with a thin adapter that renames keys and resizes the two
camera streams to a common resolution on the fly.

The provided ``meta/episodes_stats.jsonl`` files only contain ``min/max/mean/std``
for ``state``/``actions`` (no ``count`` field, no image stats), so we aggregate
normalization statistics ourselves, weighting per-episode stats by episode
length, and use ImageNet statistics for the camera streams (consistent with the
ImageNet-pretrained ResNet18 backbone, and identical across all environments).
"""

import json
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, Dataset

# CALVIN cameras: static 200x200 and wrist (gripper) 84x84. ACT concatenates
# per-camera ResNet feature maps along width, which requires equal feature
# heights, so both streams are resized to a common square resolution.
IMAGE_KEYS = {"image": "observation.images.image", "wrist_image": "observation.images.wrist_image"}
STATE_KEY = ("state", "observation.state")
ACTION_KEY = ("actions", "action")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def make_delta_timestamps(chunk_size: int, fps: int) -> dict:
    """Ask LeRobotDataset to return, at every frame t, the action sequence
    a_t .. a_{t+chunk_size-1} (padded past the episode end, with a *_is_pad mask)."""
    return {"actions": [i / fps for i in range(chunk_size)]}


def train_val_episode_split(root: Path, n_val: int) -> tuple[list[int], list[int]]:
    """Hold out the last `n_val` episodes of a split for validation."""
    info = json.load(open(Path(root) / "meta" / "info.json"))
    n = info["total_episodes"]
    assert 0 < n_val < n
    return list(range(n - n_val)), list(range(n - n_val, n))


def aggregate_state_action_stats(roots: list[Path], episode_lists: list[list[int] | None]) -> dict:
    """Aggregate per-episode mean/std/min/max (weighted by episode length) over
    one or more splits, for the `state` and `actions` features."""
    import numpy as np

    out = {}
    for feat in ["state", "actions"]:
        tot, mean_acc, m2_acc, mn, mx = 0.0, None, None, None, None
        for root, episodes in zip(roots, episode_lists):
            root = Path(root)
            ep_len = {e["episode_index"]: e["length"] for e in load_jsonl(root / "meta" / "episodes.jsonl")}
            keep = set(episodes) if episodes is not None else set(ep_len)
            for es in load_jsonl(root / "meta" / "episodes_stats.jsonl"):
                if es["episode_index"] not in keep:
                    continue
                s = es["stats"][feat]
                w = float(ep_len[es["episode_index"]])
                mean = np.asarray(s["mean"], dtype=np.float64)
                var = np.asarray(s["std"], dtype=np.float64) ** 2
                if mean_acc is None:
                    mean_acc = np.zeros_like(mean)
                    m2_acc = np.zeros_like(mean)
                    mn = np.asarray(s["min"], dtype=np.float64).copy()
                    mx = np.asarray(s["max"], dtype=np.float64).copy()
                # parallel (Chan) variance aggregation
                delta = mean - (mean_acc / tot if tot > 0 else mean)
                new_tot = tot + w
                m2_acc += w * var + (tot * w / new_tot) * delta**2 if tot > 0 else w * var
                mean_acc += w * mean
                tot = new_tot
                mn = np.minimum(mn, s["min"])
                mx = np.maximum(mx, s["max"])
        g_mean = mean_acc / tot
        g_std = np.sqrt(m2_acc / tot)
        out[feat] = {
            "mean": torch.tensor(g_mean, dtype=torch.float32),
            "std": torch.tensor(g_std, dtype=torch.float32),
            "min": torch.tensor(mn, dtype=torch.float32),
            "max": torch.tensor(mx, dtype=torch.float32),
        }
    return out


def make_policy_stats(roots: list[Path], episode_lists: list[list[int] | None]) -> dict:
    """Normalization stats keyed by *policy* feature names."""
    raw = aggregate_state_action_stats(roots, episode_lists)
    stats = {
        STATE_KEY[1]: raw["state"],
        ACTION_KEY[1]: raw["actions"],
    }
    img = {
        "mean": torch.tensor(IMAGENET_MEAN, dtype=torch.float32).reshape(3, 1, 1),
        "std": torch.tensor(IMAGENET_STD, dtype=torch.float32).reshape(3, 1, 1),
        "min": torch.zeros(3, 1, 1),
        "max": torch.ones(3, 1, 1),
    }
    for new_key in IMAGE_KEYS.values():
        stats[new_key] = img
    return stats


class CalvinACTAdapter(Dataset):
    """Renames features to LeRobot policy conventions and resizes both camera
    streams to a common square resolution."""

    def __init__(self, dataset, image_size: int = 224):
        self.dataset = dataset
        self.image_size = image_size

    def __len__(self):
        return len(self.dataset)

    def _resize(self, img: torch.Tensor) -> torch.Tensor:
        # img: (C, H, W) float32 in [0, 1]
        if img.shape[-1] == self.image_size and img.shape[-2] == self.image_size:
            return img
        return torch.nn.functional.interpolate(
            img.unsqueeze(0), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        ).squeeze(0)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        out = {}
        for old, new in IMAGE_KEYS.items():
            out[new] = self._resize(item[old])
        out[STATE_KEY[1]] = item[STATE_KEY[0]]
        out[ACTION_KEY[1]] = item[ACTION_KEY[0]]
        if f"{ACTION_KEY[0]}_is_pad" in item:
            out[f"{ACTION_KEY[1]}_is_pad"] = item[f"{ACTION_KEY[0]}_is_pad"]
        for k in ["episode_index", "frame_index", "task_index", "timestamp", "index"]:
            if k in item:
                out[k] = item[k]
        return out


def build_lerobot_dataset(root: Path, episodes: list[int] | None, chunk_size: int, fps: int = 10):
    import datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import hf_transform_to_torch

    root = Path(root)
    ds = LeRobotDataset(
        repo_id=f"calvin/{root.name}",
        root=root,
        episodes=episodes,
        delta_timestamps=make_delta_timestamps(chunk_size, fps),
    )
    # The provided parquet files lack the huggingface features metadata, so the
    # camera columns load as raw {bytes, path} structs. Cast them to Image()
    # (a metadata-only change, the arrow storage type is identical) and
    # re-attach lerobot's torch transform.
    hf = ds.hf_dataset.with_format(None)
    features = hf.features.copy()
    for key in IMAGE_KEYS:
        features[key] = datasets.Image()
    hf = hf.cast(features)
    hf.set_transform(hf_transform_to_torch)
    ds.hf_dataset = hf

    # lerobot 0.3.x bug workaround: with an `episodes` subset, __getitem__ looks
    # up `episode_data_index` with the *original* episode index stored in the
    # data, while the index is built positionally over the subset. Rebuild it so
    # it is addressable by original episode index (entries for unselected
    # episodes are zero and must never be accessed).
    if episodes is not None:
        pos_from, pos_to = ds.episode_data_index["from"], ds.episode_data_index["to"]
        size = max(episodes) + 1
        full_from = torch.zeros(size, dtype=torch.long)
        full_to = torch.zeros(size, dtype=torch.long)
        for pos, orig in enumerate(episodes):
            full_from[orig] = pos_from[pos]
            full_to[orig] = pos_to[pos]
        ds.episode_data_index = {"from": full_from, "to": full_to}
    return ds


def build_adapted_dataset(
    roots: list[Path],
    episode_lists: list[list[int] | None],
    chunk_size: int,
    image_size: int = 224,
    fps: int = 10,
) -> Dataset:
    parts = [
        CalvinACTAdapter(build_lerobot_dataset(r, eps, chunk_size, fps), image_size)
        for r, eps in zip(roots, episode_lists)
    ]
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)
