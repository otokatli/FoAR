#!/usr/bin/env python3
"""
Create a FoAR calibration directory from a hand-eye calibration YAML
(easy_handeye format) or a manually provided 4x4 matrix.

Convention note
---------------
easy_handeye (eye_on_hand=false) gives t_base_cam: the camera pose expressed
in the robot base frame, i.e.  p_base = t_base_cam @ p_cam.

FoAR's Projector internally stores a matrix it calls 'cam_to_base' that
actually maps FROM base TO camera (p_cam = cam_to_base @ p_base).

This script automatically computes inv(t_base_cam) so FoAR gets the right
transform regardless of which input method you use.

Usage
-----
# From easy_handeye YAML (recommended):
python script/create_calib.py \\
    --from-yaml data/myData/calibration/calibration_metadata_20260604_134830.yaml \\
    --cam-id    realsense \\
    --out-dir   data/myData/calib

# From a .npy or .json file containing t_base_cam (4x4):
python script/create_calib.py \\
    --cam-to-base cam_to_base.npy \\
    --cam-id      realsense \\
    --out-dir     data/myData/calib

# Inline 4x4 (row-major, 16 floats):
python script/create_calib.py \\
    --matrix "R00 R01 R02 tx  R10 R11 R12 ty  R20 R21 R22 tz  0 0 0 1" \\
    --cam-id realsense \\
    --out-dir data/myData/calib

Output
------
<out-dir>/<timestamp>/
    extrinsics.npy    dict {cam_id: (1,4,4), inhand_cam_id: (1,4,4)}
    tcp.npy           (7,)  identity pose -- cancels out in Projector math
    intrinsics.npy    scalar placeholder
    devices.npy       [cam_id, inhand_cam_id]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

# sys.path must be extended before importing from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dataset.constants import INHAND_CAM, INHAND_CAM_TCP  # noqa: E402


# ---------------------------------------------------------------------------
# YAML parsing
# ---------------------------------------------------------------------------

def parse_calibration_yaml(yaml_path):
    """Parse an easy_handeye calibration YAML and return (t_base_cam, intrinsics)."""
    with open(yaml_path, encoding='utf-8') as f:
        data = yaml.safe_load(f)

    raw = data['hand_eye_calibration']['extrinsic_matrix']
    t_base_cam = np.array(raw, dtype=np.float64)
    if t_base_cam.shape != (4, 4):
        sys.exit(f'extrinsic_matrix must be 4x4, got {t_base_cam.shape}')

    k_flat = data['camera']['intrinsics']['K']   # 9-element row-major 3x3
    intrinsics = {
        'fx': float(k_flat[0]),
        'fy': float(k_flat[4]),
        'cx': float(k_flat[2]),
        'cy': float(k_flat[5]),
    }

    return t_base_cam, intrinsics


# ---------------------------------------------------------------------------
# constants.py auto-update
# ---------------------------------------------------------------------------

def update_constants_intrinsics(cam_id, fx, fy, cx, cy):
    """Insert camera intrinsics into dataset/constants.py if not already present."""
    constants_path = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset', 'constants.py')
    )

    with open(constants_path, encoding='utf-8') as f:
        src = f.read()

    if f'"{cam_id}"' in src:
        print(f'  dataset/constants.py already contains "{cam_id}" — skipping.')
        return False

    entry = (
        f'    "{cam_id}": np.array([[{fx:.8f}, 0, {cx:.8f}, 0],\n'
        f'                           [0, {fy:.8f}, {cy:.8f}, 0],\n'
        f'                           [0,           0,              1,          0]])'
    )

    idx = src.rfind('\n}')
    if idx == -1:
        print('  Warning: could not locate INTRINSICS closing brace — edit constants.py manually.')
        return False

    new_src = src[:idx] + ',\n' + entry + '\n}' + src[idx + len('\n}'):]
    with open(constants_path, 'w', encoding='utf-8') as f:
        f.write(new_src)

    print(f'  Added "{cam_id}" to dataset/constants.py')
    return True


# ---------------------------------------------------------------------------
# Calibration directory writer
# ---------------------------------------------------------------------------

def create_calib(cam_id, t_base_cam, out_dir, timestamp=None):
    """
    Write FoAR calibration files for a single camera.

    FoAR's Projector computes:
        self.cam_to_base[cam] = extrinsics[cam] @ inv(extrinsics[inhand_cam])
                                @ INHAND_CAM_TCP @ inv(calib_tcp_mat)

    Setting extrinsics[inhand_cam]=INHAND_CAM_TCP and calib_tcp=identity
    collapses the formula to self.cam_to_base[cam] = extrinsics[cam].

    FoAR's cam_to_base maps base->camera (p_cam = cam_to_base @ p_base),
    so we store inv(t_base_cam) as the extrinsics entry.

    Args:
        cam_id:     Camera ID matching the key in dataset/constants.py INTRINSICS.
        t_base_cam: 4x4 easy_handeye result (p_base = t_base_cam @ p_cam).
        out_dir:    Root calibration directory (e.g. data/myData/calib).
        timestamp:  Sub-directory name; defaults to current Unix time in ms.

    Returns:
        Path to the created calibration sub-directory.
    """
    if timestamp is None:
        timestamp = str(int(time.time() * 1000))

    calib_dir = os.path.join(out_dir, timestamp)
    os.makedirs(calib_dir, exist_ok=True)

    t_cam_base = np.linalg.inv(t_base_cam)   # FoAR's cam_to_base = base->camera

    inhand_cam_id = INHAND_CAM[0]
    extrinsics = {
        cam_id:        t_cam_base[np.newaxis],       # (1,4,4)
        inhand_cam_id: INHAND_CAM_TCP[np.newaxis],   # (1,4,4) sentinel
    }
    np.save(os.path.join(calib_dir, 'extrinsics.npy'), extrinsics)

    tcp_identity = np.array([0., 0., 0., 1., 0., 0., 0.], dtype=np.float64)
    np.save(os.path.join(calib_dir, 'tcp.npy'), tcp_identity)
    np.save(os.path.join(calib_dir, 'intrinsics.npy'), np.array(None, dtype=object))
    np.save(os.path.join(calib_dir, 'devices.npy'), np.array([cam_id, inhand_cam_id]))

    print(f'Calibration directory: {calib_dir}')
    print(f'  cam_id:    {cam_id}')
    print(f'  timestamp: {timestamp}')
    print(f'  t_base_cam (from YAML):\n{t_base_cam}')
    print(f'  t_cam_base (stored, FoAR convention):\n{t_cam_base}')

    return calib_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    """Entry point: parse arguments and create the calibration directory."""
    parser = argparse.ArgumentParser(
        description='Create FoAR calibration directory from hand-eye calibration data.')
    parser.add_argument('--cam-id', required=True,
                        help='Camera ID matching a key in dataset/constants.py INTRINSICS')
    parser.add_argument('--out-dir', required=True,
                        help='Calibration root directory (e.g. data/myData/calib)')
    parser.add_argument('--timestamp', default=None,
                        help='Sub-directory name (default: current Unix time in ms)')

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--from-yaml',
                     help='Path to easy_handeye calibration YAML file (recommended)')
    src.add_argument('--cam-to-base',
                     help='Path to .npy or .json file with 4x4 t_base_cam matrix')
    src.add_argument('--matrix',
                     help='t_base_cam as 16 space-separated floats (row-major)')

    args = parser.parse_args()

    intrinsics = None

    if args.from_yaml:
        t_base_cam, intrinsics = parse_calibration_yaml(args.from_yaml)

    elif args.cam_to_base:
        path = args.cam_to_base
        if path.endswith('.npy'):
            t_base_cam = np.load(path).reshape(4, 4).astype(np.float64)
        elif path.endswith('.json'):
            with open(path, encoding='utf-8') as f:
                t_base_cam = np.array(json.load(f), dtype=np.float64).reshape(4, 4)
        else:
            sys.exit('--cam-to-base must be a .npy or .json file')

    else:
        vals = list(map(float, args.matrix.split()))
        if len(vals) != 16:
            sys.exit('--matrix must have exactly 16 values')
        t_base_cam = np.array(vals, dtype=np.float64).reshape(4, 4)

    if not np.allclose(t_base_cam[3], [0, 0, 0, 1], atol=1e-3):
        print(f'Warning: bottom row is {t_base_cam[3]}, expected [0, 0, 0, 1]')

    if intrinsics is not None:
        update_constants_intrinsics(
            cam_id=args.cam_id,
            fx=intrinsics['fx'], fy=intrinsics['fy'],
            cx=intrinsics['cx'], cy=intrinsics['cy'],
        )
    else:
        print(f'No intrinsics in input — make sure "{args.cam_id}" is in dataset/constants.py.')

    calib_dir = create_calib(
        cam_id=args.cam_id,
        t_base_cam=t_base_cam,
        out_dir=args.out_dir,
        timestamp=args.timestamp,
    )

    ts = os.path.basename(calib_dir)
    print('\nUse this in your conversion commands:')
    print(f'  --cam-id {args.cam_id} --calib-timestamp {ts}')


if __name__ == '__main__':
    main()
