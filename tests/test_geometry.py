import numpy as np
import torch

from foar import constants as C
from foar.data.projector import Projector
from foar.geometry import (
    matrix_to_quaternion,
    matrix_to_rotation_6d,
    pose7_to_mat,
    quaternion_to_matrix,
    rotation_6d_to_matrix,
)


def random_rotations(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g, dtype=torch.float64)
    return quaternion_to_matrix(q / q.norm(dim=-1, keepdim=True))


def test_rotation_roundtrips():
    r = random_rotations(256)
    assert torch.allclose(r @ r.transpose(-1, -2), torch.eye(3, dtype=r.dtype).expand_as(r), atol=1e-10)
    assert torch.allclose(rotation_6d_to_matrix(matrix_to_rotation_6d(r)), r, atol=1e-10)
    assert torch.allclose(quaternion_to_matrix(matrix_to_quaternion(r)), r, atol=1e-8)


def test_rotation_6d_is_first_two_rows():
    r = random_rotations(4)
    assert torch.equal(matrix_to_rotation_6d(r)[:, :3], r[:, 0])
    assert torch.equal(matrix_to_rotation_6d(r)[:, 3:], r[:, 1])


def test_force_projection_matches_reference(tmp_path):
    """Vectorised force projection == the original per-row 4x4 formulation."""
    rng = np.random.default_rng(0)
    cam = C.DEFAULT_CAM_ID
    m_cam = np.eye(4)
    m_cam[:3, :3] = random_rotations(1, seed=3)[0].numpy()
    m_cam[:3, 3] = [0.1, 0.2, 0.3]
    np.save(tmp_path / "extrinsics.npy", {C.INHAND_CAM[0]: np.eye(4)[None], cam: m_cam[None]}, allow_pickle=True)
    np.save(tmp_path / "tcp.npy", np.array([0.3, 0.1, 0.2, 1, 0, 0, 0.0]))
    proj = Projector(str(tmp_path))

    q = rng.normal(size=(5, 4))
    tcp = np.concatenate([rng.normal(size=(5, 3)), q / np.linalg.norm(q, axis=1, keepdims=True)], axis=1)
    ft = rng.normal(size=(5, 6))
    got = proj.force_to_camera(tcp, ft, cam)

    tcp2sensor = np.eye(4)
    tcp2sensor[:3, :3] = C.TCP_TO_SENSOR
    for i in range(5):
        sensor_base = pose7_to_mat(tcp[i]) @ np.linalg.inv(tcp2sensor)
        f = sensor_base @ np.r_[ft[i, :3], 0]
        t = sensor_base @ np.r_[ft[i, 3:], 0]
        ref = np.r_[(proj.base_to_cam[cam] @ f)[:3], (proj.base_to_cam[cam] @ t)[:3]]
        np.testing.assert_allclose(got[i], ref, atol=1e-10)
