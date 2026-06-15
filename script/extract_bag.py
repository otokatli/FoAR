#!/usr/bin/env python3
"""
Convert a single ROS1 bag to FoAR dataset format.

Required packages:
    pip install rosbags Pillow numpy scipy

Bag topics used:
    /camera/color/image_raw                    → color frames
    /camera/aligned_depth_to_color/image_raw   → aligned depth frames
    /joint_states                              → robot joint angles (for FK → TCP)
    /netft/raw                                 → force/torque (high-freq data)
    /inverse3/buttons                          → gripper open/close commands

Output structure (one demo):
    <output_dir>/
        cam_<cam_id>/
            color/<timestamp_ms>.png
            depth/<timestamp_ms>.png
            tcp/<timestamp_ms>.npy          shape (13,): xyz+quat(wxyz)+6 joints
            gripper_command/<ts>.npy        shape (3,):  [width_permillage, 0, ts_ms]
            gripper_info/<ts>.npy           shape (3,):  [width_permillage, 0, status]
        high_freq_data/
            force_torque_tcp_joint_timestamp.npy   shape (N, 34)
        metadata.json
        timestamp.txt

Usage:
    python script/extract_bag.py path/to/teleop.bag path/to/output/demo_001 \\
        --cam-id realsense \\
        --calib-timestamp 1728893137209 \\
        [--gripper-button 0] \\
        [--robot ur5]
"""

import argparse
import json
import os
import sys

import numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------------------
# Robot forward kinematics
# ---------------------------------------------------------------------------

# Standard DH parameters (a, d, alpha) for supported UR models.
# theta offsets are all zero for UR robots.
UR_DH = {
    'ur3': {
        'a':     [0, -0.24365, -0.21325, 0, 0, 0],
        'd':     [0.1519, 0, 0, 0.11235, 0.08535, 0.0819],
        'alpha': [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0],
    },
    'ur5': {
        'a':     [0, -0.42500, -0.39225, 0, 0, 0],
        'd':     [0.089159, 0, 0, 0.10915, 0.09465, 0.08230],
        'alpha': [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0],
    },
    'ur5e': {
        'a':     [0, -0.4250, -0.3922, 0, 0, 0],
        'd':     [0.1625, 0, 0, 0.1333, 0.0997, 0.0996],
        'alpha': [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0],
    },
    'ur10': {
        'a':     [0, -0.6120, -0.5723, 0, 0, 0],
        'd':     [0.1273, 0, 0, 0.1639, 0.1157, 0.0922],
        'alpha': [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0],
    },
}

# UR joint names in kinematic order (shoulder → wrist)
UR_JOINT_NAMES = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


def dh_matrix(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    """Standard DH transform from frame i-1 to frame i."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,       sa,       ca,      d],
        [0,        0,        0,      1],
    ], dtype=np.float64)


def ur_fk(joint_angles: np.ndarray, robot: str = 'ur5',
          tcp_offset: np.ndarray = None) -> np.ndarray:
    """
    Compute base-to-TCP transform (4x4) using standard DH forward kinematics.

    Args:
        joint_angles: 6-element array of joint angles in radians.
        robot:        One of 'ur3', 'ur5', 'ur5e', 'ur10'.
        tcp_offset:   Optional 4x4 tool transform appended after flange.
    """
    dh = UR_DH[robot]
    T = np.eye(4)
    for i in range(6):
        T = T @ dh_matrix(dh['a'][i], dh['d'][i], dh['alpha'][i], joint_angles[i])
    if tcp_offset is not None:
        T = T @ tcp_offset
    return T


def mat_to_tcp7(T: np.ndarray) -> np.ndarray:
    """
    Convert 4x4 transform to 7-vector [x, y, z, qw, qx, qy, qz].
    Quaternion is stored real-first (pytorch3d convention), consistent with
    FoAR's use of pytorch3d.transforms.quaternion_to_matrix.
    """
    xyz = T[:3, 3]
    qxyzw = Rotation.from_matrix(T[:3, :3]).as_quat()  # scipy: [qx, qy, qz, qw]
    return np.array([xyz[0], xyz[1], xyz[2],
                     qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]], dtype=np.float64)


# ---------------------------------------------------------------------------
# ROS message helpers
# ---------------------------------------------------------------------------

def get_stamp_ms(stamp) -> int:
    """Return ROS header stamp as integer milliseconds."""
    nsec = getattr(stamp, 'nanosec', getattr(stamp, 'nsec', 0))
    return int(stamp.sec * 1000 + nsec // 1_000_000)


def parse_image(msg) -> np.ndarray:
    """Convert sensor_msgs/Image to a numpy array (RGB or uint16)."""
    enc = msg.encoding
    if enc in ('rgb8', 'bgr8', '8UC3'):
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
        return arr[:, :, ::-1].copy() if enc == 'bgr8' else arr
    if enc in ('16UC1', 'mono16'):
        return np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(msg.height, msg.width).copy()
    raise ValueError(f'Unsupported image encoding: {enc}')


def extract_joint_positions(msg, joint_names: list) -> np.ndarray:
    """
    Extract joint positions in kinematic order from a JointState message.
    Returns zeros for any joint not found in the message.
    """
    name_to_pos = dict(zip(msg.name, msg.position))
    return np.array([name_to_pos.get(n, 0.0) for n in joint_names], dtype=np.float64)


def find_nearest_msg(msgs: list, target_ns: int):
    """Return the message whose timestamp is closest to target_ns."""
    if not msgs:
        return None
    ts_arr = np.array([ts for ts, _ in msgs], dtype=np.int64)
    idx = int(np.argmin(np.abs(ts_arr - target_ns)))
    return msgs[idx][1]


def gripper_state_at(joy_msgs: list, target_ns: int, button_idx: int) -> int:
    """
    Replay Joy messages up to target_ns and return gripper width permillage.
    Button pressed (1) → gripper closed (0).
    Button released (0) → gripper open (1000).
    """
    state = 1000  # default: open
    for ts_ns, msg in joy_msgs:
        if ts_ns > target_ns:
            break
        if len(msg.buttons) > button_idx:
            state = 0 if msg.buttons[button_idx] else 1000
    return state


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------

def extract_bag(
    bag_path: str,
    output_dir: str,
    cam_id: str,
    calib_timestamp: str,
    robot: str = 'ur5',
    tcp_offset: np.ndarray = None,
    gripper_button_idx: int = 0,
    color_topic: str = '/camera/color/image_raw',
    depth_topic: str = '/camera/aligned_depth_to_color/image_raw',
    joint_topic: str = '/joint_states',
    wrench_topic: str = '/netft/raw',
    joy_topic: str = '/inverse3/buttons',
) -> None:
    try:
        from rosbags.rosbag1 import Reader
        from rosbags.typesys import get_typestore, Stores
    except ImportError:
        sys.exit('rosbags is not installed. Run: pip install rosbags')

    print(f'Reading bag: {bag_path}')
    typestore = get_typestore(Stores.ROS1_NOETIC)

    # Collect messages per topic
    color_msgs, depth_msgs, joint_msgs, wrench_msgs, joy_msgs = [], [], [], [], []
    topic_buckets = {
        color_topic:  color_msgs,
        depth_topic:  depth_msgs,
        joint_topic:  joint_msgs,
        wrench_topic: wrench_msgs,
        joy_topic:    joy_msgs,
    }

    with Reader(bag_path) as reader:
        connections = [c for c in reader.connections if c.topic in topic_buckets]
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            msg = typestore.deserialize_ros1(rawdata, connection.msgtype)
            topic_buckets[connection.topic].append((timestamp, msg))

    if not color_msgs:
        sys.exit(f'No messages on {color_topic} — check topic names.')

    print(f'  color frames: {len(color_msgs)}, depth: {len(depth_msgs)}, '
          f'joint: {len(joint_msgs)}, wrench: {len(wrench_msgs)}, joy: {len(joy_msgs)}')

    # Create output directories
    cam_dir = os.path.join(output_dir, f'cam_{cam_id}')
    for sub in ('color', 'depth', 'tcp', 'gripper_command', 'gripper_info'):
        os.makedirs(os.path.join(cam_dir, sub), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'high_freq_data'), exist_ok=True)

    # --- Per-frame data (low frequency, camera rate) ---
    frame_ts_ms_list = []
    for ts_ns, color_msg in color_msgs:
        ts_ms = get_stamp_ms(color_msg.header.stamp)
        frame_ts_ms_list.append(ts_ms)

        # Color image
        color_arr = parse_image(color_msg)
        Image.fromarray(color_arr).save(
            os.path.join(cam_dir, 'color', f'{ts_ms}.png'))

        # Depth image (nearest-neighbor match by bag timestamp)
        depth_msg = find_nearest_msg(depth_msgs, ts_ns)
        if depth_msg is not None:
            depth_arr = parse_image(depth_msg)
            Image.fromarray(depth_arr).save(
                os.path.join(cam_dir, 'depth', f'{ts_ms}.png'))

        # TCP from UR forward kinematics
        joints = np.zeros(6)
        joint_msg = find_nearest_msg(joint_msgs, ts_ns)
        if joint_msg is not None:
            joints = extract_joint_positions(joint_msg, UR_JOINT_NAMES)
        T = ur_fk(joints, robot, tcp_offset)
        tcp7 = mat_to_tcp7(T)                        # [x,y,z, qw,qx,qy,qz]
        tcp13 = np.concatenate([tcp7, joints])        # (13,): pose + 6 joint angles
        np.save(os.path.join(cam_dir, 'tcp', f'{ts_ms}.npy'), tcp13.astype(np.float32))

        # Gripper command
        width = gripper_state_at(joy_msgs, ts_ns, gripper_button_idx)
        gripper_cmd = np.array([width, 0, ts_ms], dtype=np.int64)
        np.save(os.path.join(cam_dir, 'gripper_command', f'{ts_ms}.npy'), gripper_cmd)

        gripper_info = np.array([width, 0, 1], dtype=np.int64)
        np.save(os.path.join(cam_dir, 'gripper_info', f'{ts_ms}.npy'), gripper_info)

    finish_time = frame_ts_ms_list[-1]
    first_time  = frame_ts_ms_list[0]

    # --- High-frequency data (F/T sensor rate) ---
    # Shape: (N, 34) = force(6) + tcp(7) + joints_padded(20) + timestamp(1)
    hf_rows = []
    for ts_ns, w_msg in wrench_msgs:
        ts_ms = get_stamp_ms(w_msg.header.stamp)
        if ts_ms < first_time or ts_ms > finish_time:
            continue

        force  = [w_msg.wrench.force.x,  w_msg.wrench.force.y,  w_msg.wrench.force.z]
        torque = [w_msg.wrench.torque.x, w_msg.wrench.torque.y, w_msg.wrench.torque.z]

        joints = np.zeros(6)
        joint_msg = find_nearest_msg(joint_msgs, ts_ns)
        if joint_msg is not None:
            joints = extract_joint_positions(joint_msg, UR_JOINT_NAMES)

        T = ur_fk(joints, robot, tcp_offset)
        tcp7 = mat_to_tcp7(T)

        joints_padded = np.zeros(20)
        joints_padded[:6] = joints

        row = np.concatenate([force, torque, tcp7, joints_padded, [ts_ms]])
        hf_rows.append(row)

    if hf_rows:
        hf_data = np.array(hf_rows, dtype=np.float64)
    else:
        # No F/T data: create a placeholder with zeros at camera timestamps
        print('  Warning: no wrench messages found — filling high_freq_data with zeros.')
        hf_rows = []
        for ts_ns, color_msg in color_msgs:
            ts_ms = get_stamp_ms(color_msg.header.stamp)
            joints = np.zeros(6)
            joint_msg = find_nearest_msg(joint_msgs, ts_ns)
            if joint_msg is not None:
                joints = extract_joint_positions(joint_msg, UR_JOINT_NAMES)
            T = ur_fk(joints, robot, tcp_offset)
            tcp7 = mat_to_tcp7(T)
            row = np.concatenate([np.zeros(6), tcp7, np.zeros(20), [ts_ms]])
            hf_rows.append(row)
        hf_data = np.array(hf_rows, dtype=np.float64)

    np.save(
        os.path.join(output_dir, 'high_freq_data', 'force_torque_tcp_joint_timestamp.npy'),
        hf_data,
    )
    print(f'  high_freq_data shape: {hf_data.shape}')

    # --- Metadata ---
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump({'finish_time': finish_time, 'rating': 9}, f)

    with open(os.path.join(output_dir, 'timestamp.txt'), 'w') as f:
        f.write(calib_timestamp + '\n')

    print(f'  Done → {output_dir}  '
          f'({len(frame_ts_ms_list)} frames, finish_time={finish_time})')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Convert ROS1 bag to FoAR demo format.')
    parser.add_argument('bag', help='Input .bag file')
    parser.add_argument('output', help='Output demo directory')
    parser.add_argument('--cam-id', default='realsense',
                        help='Camera ID string used for directory naming (default: realsense)')
    parser.add_argument('--calib-timestamp', required=True,
                        help='Calibration timestamp directory name (e.g. 1728893137209)')
    parser.add_argument('--robot', default='ur5', choices=list(UR_DH.keys()),
                        help='UR robot model (default: ur5)')
    parser.add_argument('--tcp-offset', type=float, nargs=3, default=None,
                        metavar=('X', 'Y', 'Z'),
                        help='TCP tool offset in meters relative to flange (e.g. 0 0 0.1)')
    parser.add_argument('--gripper-button', type=int, default=0,
                        help='Joy button index that closes the gripper (default: 0)')
    parser.add_argument('--color-topic', default='/camera/color/image_raw')
    parser.add_argument('--depth-topic', default='/camera/aligned_depth_to_color/image_raw')
    parser.add_argument('--joint-topic', default='/joint_states')
    parser.add_argument('--wrench-topic', default='/netft/raw')
    parser.add_argument('--joy-topic', default='/inverse3/buttons')
    args = parser.parse_args()

    tcp_offset = None
    if args.tcp_offset is not None:
        tcp_offset = np.eye(4)
        tcp_offset[:3, 3] = args.tcp_offset

    extract_bag(
        bag_path=args.bag,
        output_dir=args.output,
        cam_id=args.cam_id,
        calib_timestamp=args.calib_timestamp,
        robot=args.robot,
        tcp_offset=tcp_offset,
        gripper_button_idx=args.gripper_button,
        color_topic=args.color_topic,
        depth_topic=args.depth_topic,
        joint_topic=args.joint_topic,
        wrench_topic=args.wrench_topic,
        joy_topic=args.joy_topic,
    )


if __name__ == '__main__':
    main()
