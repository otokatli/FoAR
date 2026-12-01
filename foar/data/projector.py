"""Camera / robot-base projections from a calibration folder (vectorised)."""

from __future__ import annotations

import os

import numpy as np

from foar import constants as C
from foar.geometry import pose7_to_mat


class Projector:
    """Holds base->camera transforms for every non in-hand camera of one calibration."""

    def __init__(self, calib_path: str):
        cam_to_markers = np.load(os.path.join(calib_path, "extrinsics.npy"), allow_pickle=True).item()
        icam_to_marker = np.array(cam_to_markers[C.INHAND_CAM[0]]).squeeze()
        base_to_calib_tcp = pose7_to_mat(np.load(os.path.join(calib_path, "tcp.npy"))[:7])
        self.base_to_cam: dict[str, np.ndarray] = {}
        for cam, mat in cam_to_markers.items():
            if cam in C.INHAND_CAM:
                continue
            self.base_to_cam[cam] = (
                np.array(mat).squeeze()
                @ np.linalg.inv(icam_to_marker)
                @ C.INHAND_CAM_TCP
                @ np.linalg.inv(base_to_calib_tcp)
            )
        self.intrinsics: dict[str, np.ndarray] = {}
        path = os.path.join(calib_path, "intrinsics.npy")
        if os.path.exists(path):
            try:
                data = np.load(path, allow_pickle=True)
                data = data.item() if data.dtype == object else {}
                for cam, k in data.items():
                    self.intrinsics[cam] = np.array(k).squeeze()[:3, :3]
            except Exception:  # unknown format: fall back to constants
                self.intrinsics = {}

    def get_intrinsics(self, cam: str) -> np.ndarray:
        if cam in self.intrinsics:
            return self.intrinsics[cam]
        return C.INTRINSICS[cam][:3, :3]

    # ---- points -----------------------------------------------------------
    def camera_to_base(self, points: np.ndarray, cam: str) -> np.ndarray:
        m = np.linalg.inv(self.base_to_cam[cam])
        return points @ m[:3, :3].T + m[:3, 3]

    # ---- poses ------------------------------------------------------------
    def tcp_to_camera(self, tcp7: np.ndarray, cam: str) -> np.ndarray:
        """(..., 7) base-frame TCP poses -> (..., 4, 4) camera-frame poses."""
        return self.base_to_cam[cam] @ pose7_to_mat(tcp7)

    # ---- force ------------------------------------------------------------
    def force_to_camera(self, tcp7: np.ndarray, force_torque: np.ndarray, cam: str) -> np.ndarray:
        """Rotate raw sensor force/torque (T, 6) into the camera frame given TCP poses (T, 7).

        Equivalent to the original per-row ``project_force_to_camera_coord`` (whose
        gravity / offset compensation terms are all zero).
        """
        tcp_rot = pose7_to_mat(tcp7)[..., :3, :3]  # (T, 3, 3) sensor-independent TCP rotation in base
        sensor_to_base = tcp_rot @ C.TCP_TO_SENSOR.T  # inv of a rotation = transpose
        rot = self.base_to_cam[cam][:3, :3] @ sensor_to_base  # (T, 3, 3)
        f = np.einsum("tij,tj->ti", rot, force_torque[:, :3])
        tq = np.einsum("tij,tj->ti", rot, force_torque[:, 3:6])
        return np.concatenate([f, tq], axis=-1)
