"""Dataset / rig constants.

These describe the camera rig and normalisation ranges of the *published* FoAR
data (peel / wipe). When you record a new dataset, edit this file (or pass the
equivalent command-line overrides) before running preprocessing.
"""

import numpy as np

# Default camera used for training (third-person RealSense in the published data).
DEFAULT_CAM_ID = "750612070851"

# Camera intrinsics (3x4), used when a calibration folder has no usable intrinsics.npy.
INTRINSICS = {
    "043322070878": np.array([[909.72656250, 0, 645.75042725, 0], [0, 909.66497803, 349.66162109, 0], [0, 0, 1, 0]]),
    "750612070851": np.array([[922.37457275, 0, 637.55419922, 0], [0, 922.46069336, 368.37557983, 0], [0, 0, 1, 0]]),
    "035622060973": np.array([[918.10614014, 0, 638.70654297, 0], [0, 916.94476318, 369.33404541, 0], [0, 0, 1, 0]]),
}

# In-hand camera serial and its fixed transform to the TCP (used by calibration).
INHAND_CAM = ["043322070878"]
INHAND_CAM_TCP = np.array([[0, -1, 0, 0], [1, 0, 0, 0.077], [0, 0, 1, 0.2665], [0, 0, 0, 1]], dtype=np.float64)

# Rotation from TCP frame to force sensor frame.
TCP_TO_SENSOR = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

# ImageNet statistics for colour normalisation.
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# TCP translation (camera frame) and gripper normalisation.
TRANS_MIN = np.array([-0.35, -0.35, 0.0], dtype=np.float32)
TRANS_MAX = np.array([0.35, 0.35, 0.7], dtype=np.float32)
MAX_GRIPPER_WIDTH = 0.11  # metres

# Force / torque normalisation.
FORCE_MIN = np.array([-80.0, -80.0, -80.0, -10.0, -10.0, -10.0], dtype=np.float32)
FORCE_MAX = np.array([80.0, 80.0, 80.0, 10.0, 10.0, 10.0], dtype=np.float32)

# Workspace crop in the robot base frame.
WORKSPACE_BASE_MIN = np.array([0.1, -0.35, -0.2])
WORKSPACE_BASE_MAX = np.array([1.0, 0.35, 1.0])

# Depth handling (Open3D defaults in the original code).
DEPTH_TRUNC = 3.0  # metres


def depth_scale(cam_id: str) -> float:
    """RealSense D4xx depth is in mm; the L515 ('f...' serials) uses 1/4 mm units."""
    return 4000.0 if "f" in cam_id else 1000.0


def decode_gripper_width(command: float) -> float:
    return command / 1000.0 * 0.095
