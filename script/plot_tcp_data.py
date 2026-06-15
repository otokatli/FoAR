#!/usr/bin/env python3
"""
Plot TCP x, y, z from three sources in the same demo directory:

  - Camera TCP       : cam_<cam_id>/tcp/<ts>.npy  (xyz = arr[:3], ts from filename)
  - High-freq TCP    : high_freq_data/force_torque_tcp_joint_timestamp.npy
                       (xyz = cols 6:9, timestamp = col 33)
  - Robot command TCP: robot_command/tcpcommand_timestamp.npy
                       (xyz = cols 0:3, timestamp = col 7)

Three subplots are drawn on one figure, one per axis (x, y, z), all sharing
the same time axis (seconds relative to the earliest timestamp across sources).

Usage:
    python script/plot_tcp_data.py <demo_dir> [--cam-id 750612070851] [--save out.png]

Example:
    python script/plot_tcp_data.py \\
        data/wipe/train/task_0702_user_0099_scene_0001_cfg_0001
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_cam_tcp(demo_dir, cam_id):
    """
    Load per-frame TCP files from cam_<cam_id>/tcp/.

    Returns
    -------
    ts : np.ndarray  (N,)  timestamps in ms (from filenames)
    xyz: np.ndarray  (N, 3)
    """
    tcp_dir = os.path.join(demo_dir, f'cam_{cam_id}', 'tcp')
    if not os.path.isdir(tcp_dir):
        sys.exit(f'Camera TCP directory not found: {tcp_dir}')

    files = sorted(f for f in os.listdir(tcp_dir) if f.endswith('.npy'))
    if not files:
        sys.exit(f'No .npy files in {tcp_dir}')

    ts  = np.array([float(os.path.splitext(f)[0]) for f in files])
    xyz = np.stack([
        np.load(os.path.join(tcp_dir, f))[:3].astype(np.float64)
        for f in files
    ])
    return ts, xyz


def load_highfreq_tcp(demo_dir):
    """
    Load TCP from the high-frequency data array.

    Columns in force_torque_tcp_joint_timestamp.npy:
        0:6  force/torque
        6:13 tcp (xyz + quaternion)
        13:33 joints
        33   timestamp (ms)

    Returns
    -------
    ts : np.ndarray  (N,)  timestamps in ms
    xyz: np.ndarray  (N, 3)
    """
    hf_path = os.path.join(demo_dir, 'high_freq_data', 'force_torque_tcp_joint_timestamp.npy')
    if not os.path.isfile(hf_path):
        sys.exit(f'High-freq data not found: {hf_path}')

    data = np.load(hf_path)
    ts  = data[:, 33]
    xyz = data[:, 6:9]
    return ts, xyz


def load_robot_cmd_tcp(demo_dir):
    """
    Load TCP from the robot command array.

    Columns in robot_command/tcpcommand_timestamp.npy:
        0:3  xyz (m)
        3:7  quaternion
        7    timestamp (ms)

    Returns
    -------
    ts : np.ndarray  (N,)  timestamps in ms
    xyz: np.ndarray  (N, 3)
    """
    rc_path = os.path.join(demo_dir, 'robot_command', 'tcpcommand_timestamp.npy')
    if not os.path.isfile(rc_path):
        sys.exit(f'Robot command file not found: {rc_path}')

    data = np.load(rc_path)
    ts  = data[:, 7]
    xyz = data[:, 0:3]
    return ts, xyz


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_tcp(demo_dir, cam_id, save_path=None):
    """Load all three TCP sources and produce a 3-subplot figure (x, y, z)."""
    print(f'Loading camera TCP      ({cam_id}) ...')
    ts_cam, xyz_cam = load_cam_tcp(demo_dir, cam_id)

    print('Loading high-freq TCP  ...')
    ts_hf, xyz_hf = load_highfreq_tcp(demo_dir)

    print('Loading robot cmd TCP  ...')
    ts_rc, xyz_rc = load_robot_cmd_tcp(demo_dir)

    # Common time reference: earliest timestamp across all sources
    t0 = min(ts_cam[0], ts_hf[0], ts_rc[0])
    t_cam = (ts_cam - t0) / 1000.0   # ms → s
    t_hf  = (ts_hf  - t0) / 1000.0
    t_rc  = (ts_rc  - t0) / 1000.0

    print(f'  Camera TCP:     {len(ts_cam)} frames, '
          f'{t_cam[0]:.2f}–{t_cam[-1]:.2f} s')
    print(f'  High-freq TCP:  {len(ts_hf)} samples, '
          f'{t_hf[0]:.2f}–{t_hf[-1]:.2f} s')
    print(f'  Robot cmd TCP:  {len(ts_rc)} samples, '
          f'{t_rc[0]:.2f}–{t_rc[-1]:.2f} s')

    axis_labels = ['x (m)', 'y (m)', 'z (m)']

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(f'TCP comparison\n{os.path.basename(demo_dir)}', fontsize=11)

    for i, (ax, label) in enumerate(zip(axes, axis_labels)):
        ax.plot(t_cam, xyz_cam[:, i],
                label=f'Camera (cam {cam_id})',
                linewidth=1.0, color='tab:blue')
        ax.plot(t_hf,  xyz_hf[:, i],
                label='High-freq data',
                linewidth=0.8, color='tab:orange', alpha=0.8)
        ax.plot(t_rc,  xyz_rc[:, i],
                label='Robot command',
                linewidth=1.0, color='tab:green', linestyle='--')

        ax.set_ylabel(label)
        ax.grid(True, linewidth=0.5, alpha=0.5)
        ax.legend(loc='upper right', fontsize=8)

    axes[-1].set_xlabel('Time (s)')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved to {save_path}')
    else:
        plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    """Parse arguments and run the TCP comparison plot."""
    parser = argparse.ArgumentParser(
        description='Plot TCP x/y/z from camera, high-freq, and robot-command sources.')
    parser.add_argument('demo_dir',
                        help='Path to a demo directory '
                             '(e.g. data/wipe/train/task_0702_user_0099_scene_0001_cfg_0001)')
    parser.add_argument('--cam-id', default='750612070851',
                        help='Camera ID for the cam_<id>/tcp/ sub-directory '
                             '(default: 750612070851)')
    parser.add_argument('--save', default=None, metavar='FILE',
                        help='Save figure to FILE instead of displaying it '
                             '(e.g. --save tcp_plot.png)')
    args = parser.parse_args()

    if not os.path.isdir(args.demo_dir):
        sys.exit(f'Demo directory not found: {args.demo_dir}')

    plot_tcp(
        demo_dir=args.demo_dir,
        cam_id=args.cam_id,
        save_path=args.save,
    )


if __name__ == '__main__':
    main()
