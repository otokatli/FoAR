"""Generate a tiny synthetic dataset in the raw FoAR / RH20T layout (for tests and smoke runs)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import tyro
from PIL import Image

from foar import constants as C


@dataclass
class SyntheticConfig:
    out: str = "data/synthetic"
    episodes: int = 4
    frames: int = 12
    hf_per_frame: int = 10
    width: int = 320
    height: int = 180
    cam_id: str = C.DEFAULT_CAM_ID
    seed: int = 0


def camera_to_base() -> np.ndarray:
    """Camera 0.8 m above the table looking straight down."""
    m = np.eye(4)
    m[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=np.float64)
    m[:3, 3] = [0.5, 0.0, 0.8]
    return m


def make(cfg: SyntheticConfig) -> str:
    rng = np.random.default_rng(cfg.seed)
    calib_ts = "1000"
    calib = os.path.join(cfg.out, "calib", calib_ts)
    os.makedirs(calib, exist_ok=True)
    base_to_cam = np.linalg.inv(camera_to_base())
    # Projector: base_to_cam = M_cam @ inv(M_icam) @ INHAND_CAM_TCP @ inv(T_calib); choose M_icam = T_calib = I
    m_cam = base_to_cam @ np.linalg.inv(C.INHAND_CAM_TCP)
    np.save(os.path.join(calib, "extrinsics.npy"), {C.INHAND_CAM[0]: np.eye(4)[None], cfg.cam_id: m_cam[None]}, allow_pickle=True)
    np.save(os.path.join(calib, "tcp.npy"), np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float64))

    # scale the default intrinsics to the synthetic resolution
    k = C.INTRINSICS[cfg.cam_id].copy()
    k[0] *= cfg.width / 1280.0
    k[1] *= cfg.height / 720.0
    np.save(os.path.join(calib, "intrinsics.npy"), {cfg.cam_id: k}, allow_pickle=True)

    for e in range(cfg.episodes):
        ep = os.path.join(cfg.out, "train", f"task_0001_user_0001_scene_{e:04d}_cfg_0001")
        cam = os.path.join(ep, f"cam_{cfg.cam_id}")
        for sub in ("color", "depth", "tcp", "gripper_command"):
            os.makedirs(os.path.join(cam, sub), exist_ok=True)
        os.makedirs(os.path.join(ep, "high_freq_data"), exist_ok=True)
        frame_ts = 1000 + 100 * np.arange(cfg.frames)
        with open(os.path.join(ep, "metadata.json"), "w") as f:
            json.dump({"finish_time": int(frame_ts[-1])}, f)
        with open(os.path.join(ep, "timestamp.txt"), "w") as f:
            f.write(calib_ts + "\n")

        box = rng.uniform([60, 40], [cfg.width - 60, cfg.height - 40]).astype(int)
        for i, t in enumerate(frame_ts):
            depth = np.full((cfg.height, cfg.width), 800, dtype=np.uint16)  # table at 0.8 m
            depth[box[1] - 20 : box[1] + 20, box[0] - 30 : box[0] + 30] = 700  # 10 cm box
            depth[: cfg.height // 10] = 0  # invalid band
            color = rng.integers(0, 255, (cfg.height, cfg.width, 3), dtype=np.uint8)
            Image.fromarray(color).save(os.path.join(cam, "color", f"{t}.png"))
            Image.fromarray(depth).save(os.path.join(cam, "depth", f"{t}.png"))
            ang = 0.3 * np.sin(i / 3 + e)
            quat = np.array([np.cos(ang / 2), 0.0, 0.0, np.sin(ang / 2)])
            pos = np.array([0.45 + 0.01 * i, 0.05 * np.sin(i / 2), 0.15])
            np.save(os.path.join(cam, "tcp", f"{t}.npy"), np.concatenate([pos, quat, np.zeros(1)]))
            np.save(os.path.join(cam, "gripper_command", f"{t}.npy"), np.array([500.0 + 20 * i, 0, 0]))

        n_hf = cfg.frames * cfg.hf_per_frame
        hf_ts = 1000 + (100 / cfg.hf_per_frame) * np.arange(n_hf)
        force = rng.normal(0, 2, (n_hf, 6))
        force[n_hf // 2 :, 2] += 15.0  # contact in the second half
        tcp = np.tile(np.array([0.5, 0, 0.15, 1, 0, 0, 0]), (n_hf, 1))
        joints = np.zeros((n_hf, 7))
        np.save(os.path.join(ep, "high_freq_data", "force_torque_tcp_joint_timestamp.npy"),
                np.concatenate([force, tcp, joints, hf_ts[:, None]], axis=1))  # fmt: skip
    return cfg.out


def main() -> None:
    print(make(tyro.cli(SyntheticConfig)))


if __name__ == "__main__":
    main()
