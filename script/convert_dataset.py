#!/usr/bin/env python3
"""
Batch-convert all ROS1 bags in a directory to FoAR dataset format.

Required packages:
    pip install rosbags Pillow numpy scipy

Usage:
    python script/convert_dataset.py \\
        --bags-dir  data/myData/bags \\
        --out-dir   data/myData \\
        --cam-id    realsense \\
        --calib-timestamp 1728893137209 \\
        [--split 0.9] \\
        [--robot ur5] \\
        [--gripper-button 0]

The script places demos under:
    <out-dir>/train/<demo_name>/  (first split% of bags, sorted by name)
    <out-dir>/val/<demo_name>/    (remaining bags)

If --split 1.0 (or omitted), all bags go to train/.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Import the single-bag extractor from the same directory
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(_SCRIPT_DIR))
from extract_bag import extract_bag, UR_DH  # noqa: E402


def convert_dataset(
    bags_dir: str,
    out_dir: str,
    cam_id: str,
    calib_timestamp: str,
    robot: str = 'ur5',
    tcp_offset: np.ndarray = None,
    gripper_button_idx: int = 0,
    split: float = 0.9,
    color_topic: str = '/camera/color/image_raw',
    depth_topic: str = '/camera/aligned_depth_to_color/image_raw',
    joint_topic: str = '/joint_states',
    wrench_topic: str = '/netft/raw',
    joy_topic: str = '/inverse3/buttons',
) -> None:
    bags = sorted(Path(bags_dir).glob('*.bag'))
    if not bags:
        sys.exit(f'No .bag files found in {bags_dir}')

    n_train = max(1, round(len(bags) * split))
    splits = {'train': bags[:n_train], 'val': bags[n_train:]}

    print(f'Found {len(bags)} bags → {n_train} train / {len(bags)-n_train} val')

    for split_name, split_bags in splits.items():
        if not split_bags:
            continue
        for bag_path in split_bags:
            demo_name = bag_path.stem  # filename without .bag
            out_demo = os.path.join(out_dir, split_name, demo_name)
            os.makedirs(out_demo, exist_ok=True)

            print(f'\n[{split_name}] {bag_path.name}')
            try:
                extract_bag(
                    bag_path=str(bag_path),
                    output_dir=out_demo,
                    cam_id=cam_id,
                    calib_timestamp=calib_timestamp,
                    robot=robot,
                    tcp_offset=tcp_offset,
                    gripper_button_idx=gripper_button_idx,
                    color_topic=color_topic,
                    depth_topic=depth_topic,
                    joint_topic=joint_topic,
                    wrench_topic=wrench_topic,
                    joy_topic=joy_topic,
                )
            except Exception as e:
                print(f'  ERROR processing {bag_path.name}: {e}')

    print(f'\nDataset written to {out_dir}/')


def main():
    parser = argparse.ArgumentParser(
        description='Batch-convert ROS1 bags to FoAR dataset format.')
    parser.add_argument('--bags-dir', required=True,
                        help='Directory containing .bag files')
    parser.add_argument('--out-dir', required=True,
                        help='Output dataset root (train/ and val/ created here)')
    parser.add_argument('--cam-id', default='realsense',
                        help='Camera ID string (default: realsense)')
    parser.add_argument('--calib-timestamp', required=True,
                        help='Calibration directory name (e.g. 1728893137209)')
    parser.add_argument('--robot', default='ur5', choices=list(UR_DH.keys()),
                        help='UR robot model (default: ur5)')
    parser.add_argument('--tcp-offset', type=float, nargs=3, default=None,
                        metavar=('X', 'Y', 'Z'),
                        help='Tool offset from flange in meters (e.g. 0 0 0.1)')
    parser.add_argument('--gripper-button', type=int, default=0,
                        help='Joy button index that closes the gripper (default: 0)')
    parser.add_argument('--split', type=float, default=0.9,
                        help='Fraction of bags for training (default: 0.9)')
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

    convert_dataset(
        bags_dir=args.bags_dir,
        out_dir=args.out_dir,
        cam_id=args.cam_id,
        calib_timestamp=args.calib_timestamp,
        robot=args.robot,
        tcp_offset=tcp_offset,
        gripper_button_idx=args.gripper_button,
        split=args.split,
        color_topic=args.color_topic,
        depth_topic=args.depth_topic,
        joint_topic=args.joint_topic,
        wrench_topic=args.wrench_topic,
        joy_topic=args.joy_topic,
    )


if __name__ == '__main__':
    main()
