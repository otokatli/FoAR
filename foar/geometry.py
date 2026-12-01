"""Rotation and rigid-transform helpers (pure torch / numpy, no pytorch3d).

Conventions match the original code base (pytorch3d):
  * quaternions are (w, x, y, z)
  * rotation_6d is the first two ROWS of the rotation matrix, flattened
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------- torch


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(q, -1)
    two_s = 2.0 / (q * q).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(q.shape[:-1] + (3, 3))


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    ret = torch.zeros_like(x)
    pos = x > 0
    ret[pos] = torch.sqrt(x[pos])
    return ret


def matrix_to_quaternion(m: torch.Tensor) -> torch.Tensor:
    batch = m.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(m.reshape(batch + (9,)), -1)
    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            -1,
        )
    )
    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], -1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], -1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], -1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], -1),
        ],
        -2,
    )
    floor = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(floor))
    out = quat_candidates[F.one_hot(q_abs.argmax(-1), 4) > 0.5, :].reshape(batch + (4,))
    # standardise: non-negative real part
    return torch.where(out[..., 0:1] < 0, -out, out)


def matrix_to_rotation_6d(m: torch.Tensor) -> torch.Tensor:
    return m[..., :2, :].clone().reshape(m.shape[:-2] + (6,))


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def geodesic_angle(r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
    """Angle (radians) between two batches of rotation matrices."""
    rel = r1 @ r2.transpose(-1, -2)
    cos = (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0
    return torch.acos(cos.clamp(-1.0, 1.0))


# --------------------------------------------------------------------- numpy


def pose7_to_mat(pose: np.ndarray) -> np.ndarray:
    """(..., 7) xyz + quaternion(wxyz) -> (..., 4, 4)."""
    pose = np.asarray(pose, dtype=np.float64)
    out = np.zeros(pose.shape[:-1] + (4, 4), dtype=np.float64)
    out[..., :3, :3] = quaternion_to_matrix(torch.from_numpy(pose[..., 3:7])).numpy()
    out[..., :3, 3] = pose[..., :3]
    out[..., 3, 3] = 1.0
    return out


def mat_to_pose9(mat: np.ndarray) -> np.ndarray:
    """(..., 4, 4) -> (..., 9) xyz + rotation_6d."""
    mat = np.asarray(mat)
    rot6 = matrix_to_rotation_6d(torch.from_numpy(np.ascontiguousarray(mat[..., :3, :3]))).numpy()
    return np.concatenate([mat[..., :3, 3], rot6], axis=-1)


def euler_xyz_matrix(angles: np.ndarray) -> np.ndarray:
    """Rz @ Ry @ Rx, same as the original ``rot_mat`` (note its Ry sign convention)."""
    cx, sx = np.cos(angles[0]), np.sin(angles[0])
    cy, sy = np.cos(angles[1]), np.sin(angles[1])
    cz, sz = np.cos(angles[2]), np.sin(angles[2])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def random_rigid_transform(
    rng: np.random.Generator,
    trans_min: np.ndarray,
    trans_max: np.ndarray,
    rot_min_deg: np.ndarray,
    rot_max_deg: np.ndarray,
) -> np.ndarray:
    t = rng.uniform(trans_min, trans_max)
    a = np.deg2rad(rng.uniform(rot_min_deg, rot_max_deg))
    m = np.eye(4)
    m[:3, :3] = euler_xyz_matrix(a)
    m[:3, 3] = t
    return m
