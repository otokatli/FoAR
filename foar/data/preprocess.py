"""One-time conversion of raw RH20T-style episodes into a compact training cache.

The original loader decoded two PNGs, built an Open3D point cloud and re-read the
whole high-frequency force file for *every* sample of every epoch. Here that work
is done once per frame (on the GPU when available) and stored as plain ``.npy``
arrays that the dataset memory-maps.

Raw layout (per task folder)::

    <raw>/calib/<timestamp>/{extrinsics,tcp[,intrinsics]}.npy
    <raw>/<split>/<episode>/metadata.json, timestamp.txt
    <raw>/<split>/<episode>/high_freq_data/force_torque_tcp_joint_timestamp.npy
    <raw>/<split>/<episode>/cam_<serial>/{color,depth}/<t>.png, {tcp,gripper_command}/<t>.npy

Cache layout::

    <cache>/<split>/<episode>__<serial>/{points,colors,offsets,images,tcp_cam,gripper,
                                          frame_ids,hf_timestamp,force_cam,ft_mag}.npy + meta.json
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from PIL import Image
from tqdm import tqdm

from foar import constants as C
from foar.data.projector import Projector

IMAGE_SIZE = 224


@dataclass
class PreprocessConfig:
    raw_path: str
    """Task folder containing ``calib/`` and the split folders."""
    cache_path: str
    """Output folder for the cache."""
    split: str = "train"
    cam_ids: tuple[str, ...] = (C.DEFAULT_CAM_ID,)
    voxel_size: float = 0.005
    """Point-cloud downsampling voxel (m). Must match training ``voxel_size``."""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    io_threads: int = 16
    overwrite: bool = False


def rgbd_to_cloud(
    color: torch.Tensor,
    depth: torch.Tensor,
    k: np.ndarray,
    depth_scale: float,
    voxel_size: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Back-project an RGB-D frame and voxel-downsample it (mean of points and colours).

    color: (H, W, 3) uint8, depth: (H, W) raw depth units. Returns points (N, 3) in metres
    (camera frame) and colours (N, 3) in [0, 1].
    """
    h, w = depth.shape
    dev = depth.device
    z = depth.float() / depth_scale
    valid = (z > 0) & (z < C.DEPTH_TRUNC)
    v, u = torch.nonzero(valid, as_tuple=True)
    z = z[v, u]
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    pts = torch.stack([(u.float() - cx) * z / fx, (v.float() - cy) * z / fy, z], dim=-1)
    col = color[v, u].float() / 255.0
    if pts.shape[0] == 0:
        return pts, col
    vox = torch.floor(pts / voxel_size).long()
    _, inverse, counts = torch.unique(vox, dim=0, return_inverse=True, return_counts=True)
    n = counts.shape[0]
    pts_ds = torch.zeros(n, 3, device=dev).index_add_(0, inverse, pts) / counts[:, None]
    col_ds = torch.zeros(n, 3, device=dev).index_add_(0, inverse, col) / counts[:, None]
    return pts_ds, col_ds


def _load_frame(color_path: str, depth_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    color_img = Image.open(color_path).convert("RGB")
    color = np.array(color_img)
    depth = np.asarray(Image.open(depth_path)).astype(np.int32)
    small = np.asarray(color_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR, reducing_gap=None))
    return color, depth, small


def process_episode(
    episode_path: str,
    cam_id: str,
    projector: Projector,
    out_dir: str,
    cfg: PreprocessConfig,
    pool: ThreadPoolExecutor,
) -> int:
    cam_path = os.path.join(episode_path, f"cam_{cam_id}")
    with open(os.path.join(episode_path, "metadata.json")) as f:
        meta = json.load(f)
    finish = meta.get("finish_time", float("inf"))
    frame_ids = sorted(
        int(os.path.splitext(x)[0])
        for x in os.listdir(os.path.join(cam_path, "color"))
        if int(os.path.splitext(x)[0]) <= finish
    )
    if len(frame_ids) < 2:
        return 0

    k = projector.get_intrinsics(cam_id)
    scale = C.depth_scale(cam_id)
    base_to_cam = projector.base_to_cam[cam_id]
    cam_to_base = torch.from_numpy(np.linalg.inv(base_to_cam)).float().to(cfg.device)
    ws_min = torch.from_numpy(C.WORKSPACE_BASE_MIN).float().to(cfg.device)
    ws_max = torch.from_numpy(C.WORKSPACE_BASE_MAX).float().to(cfg.device)

    jobs = [
        pool.submit(
            _load_frame,
            os.path.join(cam_path, "color", f"{t}.png"),
            os.path.join(cam_path, "depth", f"{t}.png"),
        )
        for t in frame_ids
    ]
    points, colors, offsets, images = [], [], [0], []
    for job in jobs:
        color, depth, small = job.result()
        pts, col = rgbd_to_cloud(
            torch.from_numpy(color).to(cfg.device),
            torch.from_numpy(depth).to(cfg.device),
            k,
            scale,
            cfg.voxel_size,
        )
        base = pts @ cam_to_base[:3, :3].T + cam_to_base[:3, 3]
        keep = ((base >= ws_min) & (base <= ws_max)).all(dim=-1)
        pts, col = pts[keep], col[keep]
        points.append(pts.cpu().numpy().astype(np.float32))
        colors.append(np.clip(np.rint(col.cpu().numpy() * 255.0), 0, 255).astype(np.uint8))
        offsets.append(offsets[-1] + pts.shape[0])
        images.append(small)

    tcp7 = np.stack([np.load(os.path.join(cam_path, "tcp", f"{t}.npy"))[:7] for t in frame_ids])
    gripper = np.array(
        [C.decode_gripper_width(np.load(os.path.join(cam_path, "gripper_command", f"{t}.npy"))[0]) for t in frame_ids],
        dtype=np.float32,
    )
    hf = np.load(os.path.join(episode_path, "high_freq_data", "force_torque_tcp_joint_timestamp.npy"))
    force_raw = hf[:, :6].astype(np.float64)
    force_cam = projector.force_to_camera(hf[:, 6:13], force_raw, cam_id)
    ft_mag = np.stack(
        [np.linalg.norm(force_raw[:, :3], axis=-1), np.linalg.norm(force_raw[:, 3:6], axis=-1)], axis=-1
    )

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "points.npy"), np.concatenate(points))
    np.save(os.path.join(out_dir, "colors.npy"), np.concatenate(colors))
    np.save(os.path.join(out_dir, "offsets.npy"), np.array(offsets, dtype=np.int64))
    np.save(os.path.join(out_dir, "images.npy"), np.stack(images))
    np.save(os.path.join(out_dir, "tcp_cam.npy"), projector.tcp_to_camera(tcp7, cam_id).astype(np.float32))
    np.save(os.path.join(out_dir, "gripper.npy"), gripper)
    np.save(os.path.join(out_dir, "frame_ids.npy"), np.array(frame_ids, dtype=np.int64))
    np.save(os.path.join(out_dir, "hf_timestamp.npy"), hf[:, -1].astype(np.float64))
    np.save(os.path.join(out_dir, "force_cam.npy"), force_cam.astype(np.float32))
    np.save(os.path.join(out_dir, "ft_mag.npy"), ft_mag.astype(np.float32))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(
            {
                "episode": os.path.basename(episode_path),
                "cam_id": cam_id,
                "voxel_size": cfg.voxel_size,
                "num_frames": len(frame_ids),
                "image_size": IMAGE_SIZE,
            },
            f,
            indent=2,
        )
    return len(frame_ids)


def preprocess(cfg: PreprocessConfig) -> None:
    split_path = os.path.join(cfg.raw_path, cfg.split)
    episodes = sorted(os.listdir(split_path))
    projectors: dict[str, Projector] = {}
    total = 0
    with ThreadPoolExecutor(cfg.io_threads) as pool:
        for ep in tqdm(episodes, desc=f"preprocess {cfg.split}"):
            ep_path = os.path.join(split_path, ep)
            with open(os.path.join(ep_path, "timestamp.txt")) as f:
                calib_ts = f.readline().rstrip()
            if calib_ts not in projectors:
                projectors[calib_ts] = Projector(os.path.join(cfg.raw_path, "calib", calib_ts))
            for cam_id in cfg.cam_ids:
                if not os.path.isdir(os.path.join(ep_path, f"cam_{cam_id}")):
                    continue
                out_dir = os.path.join(cfg.cache_path, cfg.split, f"{ep}__{cam_id}")
                if os.path.exists(os.path.join(out_dir, "meta.json")) and not cfg.overwrite:
                    continue
                total += process_episode(ep_path, cam_id, projectors[calib_ts], out_dir, cfg, pool)
    print(f"Cached {total} new frames into {os.path.join(cfg.cache_path, cfg.split)}")


def main() -> None:
    preprocess(tyro.cli(PreprocessConfig))


if __name__ == "__main__":
    main()
