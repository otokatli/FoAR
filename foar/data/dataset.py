"""Training dataset over the preprocessed cache (see ``foar.data.preprocess``)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms.v2 import functional as TF

from foar import constants as C
from foar.geometry import mat_to_pose9, random_rigid_transform


@dataclass
class DataConfig:
    cache_path: str = "data/cache/wipe"
    split: str = "train"
    num_obs_force: int = 200
    num_action: int = 20
    num_action_force: int = 300
    demo_force_threshold: float = 8.0
    demo_torque_threshold: float = 8.0
    voxel_size: float = 0.005
    val_fraction: float = 0.1
    """Fraction of episodes held out for validation (every k-th episode)."""
    aug: bool = True
    aug_trans_min: tuple[float, float, float] = (-0.2, -0.2, -0.2)
    aug_trans_max: tuple[float, float, float] = (0.2, 0.2, 0.2)
    aug_rot_min: tuple[float, float, float] = (-30.0, -30.0, -30.0)
    aug_rot_max: tuple[float, float, float] = (30.0, 30.0, 30.0)
    aug_jitter: bool = True
    aug_jitter_params: tuple[float, float, float, float] = (0.4, 0.4, 0.2, 0.1)
    aug_jitter_prob: float = 0.2
    cam_ids: tuple[str, ...] = field(default_factory=lambda: (C.DEFAULT_CAM_ID,))


def split_episodes(episodes: list[str], val_fraction: float, subset: str) -> list[str]:
    """Deterministic split: every k-th episode (sorted) goes to validation."""
    if val_fraction <= 0 or len(episodes) < 2:
        return episodes if subset == "train" else []
    k = max(2, int(round(1.0 / val_fraction)))
    val = [e for i, e in enumerate(episodes) if i % k == k - 1]
    return val if subset == "val" else [e for e in episodes if e not in set(val)]


class _Episode:
    """Lazily memory-maps one cached episode (opened inside each worker)."""

    FILES = ("points", "colors", "offsets", "images", "tcp_cam", "gripper", "frame_ids", "hf_timestamp", "force_cam", "ft_mag")

    def __init__(self, path: str):
        self.path = path
        self._arrays: dict[str, np.ndarray] | None = None

    def __getattr__(self, name: str) -> np.ndarray:
        if name in _Episode.FILES:
            if self._arrays is None:
                self._arrays = {f: np.load(os.path.join(self.path, f"{f}.npy"), mmap_mode="r") for f in _Episode.FILES}
            return self._arrays[name]
        raise AttributeError(name)

    def __getstate__(self):  # do not pickle open memmaps into workers
        return {"path": self.path, "_arrays": None}

    def __setstate__(self, state):
        self.__dict__.update(state)


class FoARDataset(Dataset):
    """Samples = (episode, current frame). Returns numpy / torch CPU data; collate batches it."""

    def __init__(self, cfg: DataConfig, subset: str = "train", train: bool | None = None):
        self.cfg = cfg
        self.train = (subset == "train") if train is None else train
        root = os.path.join(cfg.cache_path, cfg.split)
        dirs = sorted(
            d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "meta.json")) and d.split("__")[-1] in cfg.cam_ids
        )
        dirs = split_episodes(dirs, cfg.val_fraction, subset)
        self.episodes: list[_Episode] = []
        index = []
        for d in dirs:
            path = os.path.join(root, d)
            with open(os.path.join(path, "meta.json")) as f:
                meta = json.load(f)
            if abs(meta["voxel_size"] - cfg.voxel_size) > 1e-9:
                raise ValueError(f"{path} was cached with voxel_size={meta['voxel_size']}, config has {cfg.voxel_size}")
            frame_ids = np.load(os.path.join(path, "frame_ids.npy"))
            hf_ts = np.load(os.path.join(path, "hf_timestamp.npy"))
            # nearest high-frequency sample to each frame (vectorised argmin over |hf_ts - t|)
            pos = np.clip(np.searchsorted(hf_ts, frame_ids), 1, len(hf_ts) - 1)
            nearest = np.where(np.abs(hf_ts[pos - 1] - frame_ids) <= np.abs(hf_ts[pos] - frame_ids), pos - 1, pos)
            ep = len(self.episodes)
            self.episodes.append(_Episode(path))
            for cur in range(len(frame_ids) - 1):
                index.append((ep, cur, int(nearest[cur]), len(frame_ids), len(hf_ts)))
        self.index = np.array(index, dtype=np.int64).reshape(-1, 5)
        self.rng = np.random.default_rng()
        self.jitter = ColorJitter(*cfg.aug_jitter_params)

    def __len__(self) -> int:
        return len(self.index)

    def _color_jitter(self, image: torch.Tensor, colors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Same random jitter for the 224px image (3,H,W) and the cloud colours (3,N,1), floats in [0,1]."""
        j = self.jitter
        order, b, c, s, h = ColorJitter.get_params(j.brightness, j.contrast, j.saturation, j.hue)
        for fn in order.tolist():
            if fn == 0 and b is not None:
                image, colors = TF.adjust_brightness(image, b), TF.adjust_brightness(colors, b)
            elif fn == 1 and c is not None:
                image, colors = TF.adjust_contrast(image, c), TF.adjust_contrast(colors, c)
            elif fn == 2 and s is not None:
                image, colors = TF.adjust_saturation(image, s), TF.adjust_saturation(colors, s)
            elif fn == 3 and h is not None:
                image, colors = TF.adjust_hue(image, h), TF.adjust_hue(colors, h)
        return image, colors

    def __getitem__(self, i: int) -> dict:
        cfg = self.cfg
        ep_i, cur, cur_f, n_frames, n_hf = (int(x) for x in self.index[i])
        ep = self.episodes[ep_i]

        # observation: point cloud + image of the current frame
        a, b = int(ep.offsets[cur]), int(ep.offsets[cur + 1])
        points = np.array(ep.points[a:b], dtype=np.float32)
        colors = torch.from_numpy(np.array(ep.colors[a:b])).float().div_(255.0)
        image = torch.from_numpy(np.array(ep.images[cur])).permute(2, 0, 1).float().div_(255.0)

        # action: next num_action frames, padded with the last frame
        act_idx = np.minimum(np.arange(cur + 1, cur + 1 + cfg.num_action), n_frames - 1)
        tcp = np.array(ep.tcp_cam[act_idx], dtype=np.float64)  # (A, 4, 4)
        width = np.array(ep.gripper[act_idx], dtype=np.float32)

        # force window: num_obs_force samples up to and including the current one (front-padded)
        obs_idx = np.clip(np.arange(cur_f - cfg.num_obs_force + 1, cur_f + 1), 0, None)
        force = np.array(ep.force_cam[obs_idx], dtype=np.float64)  # (F, 6) camera frame
        fut_idx = np.minimum(np.arange(cur_f + 1, cur_f + 1 + cfg.num_action_force), n_hf - 1)
        mag = np.concatenate([np.array(ep.ft_mag[obs_idx]), np.array(ep.ft_mag[fut_idx])])
        contact = bool((mag[:, 0].max() > cfg.demo_force_threshold) or (mag[:, 1].max() > cfg.demo_torque_threshold))

        if self.train and cfg.aug:
            m = random_rigid_transform(
                self.rng,
                np.array(cfg.aug_trans_min),
                np.array(cfg.aug_trans_max),
                np.array(cfg.aug_rot_min),
                np.array(cfg.aug_rot_max),
            )
            points = (points @ m[:3, :3].T + m[:3, 3]).astype(np.float32)
            tcp = m @ tcp
            force = np.concatenate([force[:, :3] @ m[:3, :3].T, force[:, 3:] @ m[:3, :3].T], axis=-1)

        if self.train and cfg.aug_jitter and self.rng.random() < cfg.aug_jitter_prob:
            image, col = self._color_jitter(image, colors.T.unsqueeze(-1))
            colors = col.squeeze(-1).T

        actions = np.concatenate([mat_to_pose9(tcp), width[:, None]], axis=-1).astype(np.float32)
        actions_norm = actions.copy()
        actions_norm[:, :3] = (actions[:, :3] - C.TRANS_MIN) / (C.TRANS_MAX - C.TRANS_MIN) * 2 - 1
        actions_norm[:, -1] = actions[:, -1] / C.MAX_GRIPPER_WIDTH * 2 - 1
        force_norm = ((force - C.FORCE_MIN) / (C.FORCE_MAX - C.FORCE_MIN) * 2 - 1).astype(np.float32)

        colors_norm = (colors - torch.from_numpy(C.IMG_MEAN)) / torch.from_numpy(C.IMG_STD)
        return {
            "points": torch.from_numpy(points),
            "feats": torch.cat([torch.from_numpy(points), colors_norm], dim=-1),
            "image": image.mul_(255.0).round_().to(torch.uint8),  # normalised on the GPU
            "force": torch.from_numpy(force_norm),
            "contact": torch.tensor(contact, dtype=torch.float32),
            "action": torch.from_numpy(actions),
            "action_normalized": torch.from_numpy(actions_norm),
        }


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker its own numpy RNG stream (torch is reseeded by PyTorch)."""
    info = torch.utils.data.get_worker_info()
    if info is not None:
        info.dataset.rng = np.random.default_rng(info.seed % 2**32)


def collate(batch: list[dict], voxel_size: float) -> dict:
    """Stack dense fields; concatenate point clouds with a leading batch index in the voxel coords."""
    out = {k: torch.stack([b[k] for b in batch]) for k in ("image", "force", "contact", "action", "action_normalized")}
    coords, feats = [], []
    for i, b in enumerate(batch):
        c = torch.floor(b["points"] / voxel_size).to(torch.int32)
        coords.append(torch.cat([torch.full((c.shape[0], 1), i, dtype=torch.int32), c], dim=1))
        feats.append(b["feats"])
    out["coords"] = torch.cat(coords)
    out["feats"] = torch.cat(feats)
    return out


class Collate:
    """Picklable collate function for DataLoader workers."""

    def __init__(self, voxel_size: float):
        self.voxel_size = voxel_size

    def __call__(self, batch):
        return collate(batch, self.voxel_size)


def unnormalize_action(action: torch.Tensor) -> torch.Tensor:
    out = action.clone()
    tmin = torch.as_tensor(C.TRANS_MIN, device=action.device, dtype=action.dtype)
    tmax = torch.as_tensor(C.TRANS_MAX, device=action.device, dtype=action.dtype)
    out[..., :3] = (action[..., :3] + 1) / 2.0 * (tmax - tmin) + tmin
    out[..., -1] = (action[..., -1] + 1) / 2.0 * C.MAX_GRIPPER_WIDTH
    return out
