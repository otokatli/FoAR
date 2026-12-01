# FoAR: Force-Aware Reactive Policy for Contact-Rich Robotic Manipulation

[[Paper]](https://arxiv.org/pdf/2411.15753) [[Project Page]](https://tonyfang.net/FoAR/)

**Authors**: [Zihao He*](https://alan-heoooh.github.io/), [Hongjie Fang*](https://tonyfang.net/), [Jingjing Chen](mailto:jjchen20@sjtu.edu), [Hao-Shu Fang](https://fang-haoshu.github.io/), [Cewu Lu](https://www.mvig.org/)

![teaser](assets/images/teaser.png)

This fork is a **training-only rewrite** of the original code for current GPUs (tested design target: RTX 5090 / Blackwell, Core Ultra 9 285K, 64 GB RAM, Ubuntu 24.04). The model is the same FoAR architecture; the stack around it is new:

| | Original | This rewrite |
| --- | --- | --- |
| Python / env | 3.8, conda | 3.12, `uv` + `pyproject.toml` |
| PyTorch | 1.13 (CUDA 11.x, no Blackwell kernels) | 2.15 (CUDA 13.x wheels, sm_120) |
| Sparse 3D conv | MinkowskiEngine (unmaintained, compiled) | pure-PyTorch sparse ResNet14 (`foar/model/sparse.py`), nothing to compile |
| Rotations | pytorch3d (source build) | vendored (`foar/geometry.py`) |
| Data loading | PNG decode + Open3D point cloud + full force file reload per sample | one-time GPU preprocessing into a memory-mapped cache |
| Training | torchrun + DDP on one GPU, FP32 | single process, bf16 autocast, SDPA attention, `torch.compile`, fused AdamW |
| Evaluation | real robot only | offline metrics on held-out episodes |

Robot drivers and the real-robot evaluation loop were removed (see the original repository if you need them).

## Installation (Ubuntu 24.04)

1. NVIDIA driver **580 or newer** (required by the CUDA 13 PyTorch wheels; Blackwell needs 570+ in any case):
   ```bash
   sudo ubuntu-drivers install nvidia:580-open   # or newer
   nvidia-smi                                    # should list the RTX 5090
   ```
   No system CUDA toolkit is needed: PyTorch wheels ship their own CUDA runtime.
2. Install [uv](https://docs.astral.sh/uv/) and the project:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv venv -p 3.12 && source .venv/bin/activate
   uv pip install -e ".[dev]"
   python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"  # expect (12, 0)
   ```

## Data

Download the published sample data (peel / wipe) from [Google Drive](https://drive.google.com/drive/folders/1Tq7wR9MdLLFr5AZTqXvypF2_2CJ-ghd5?usp=sharing) into `data/`. The raw layout is unchanged:

```
<task>/calib/<timestamp>/{extrinsics,intrinsics,tcp}.npy
<task>/train/<episode>/{metadata.json,timestamp.txt,high_freq_data/,cam_<serial>/{color,depth,tcp,gripper_command}/}
```

Rig-specific constants (camera serial and intrinsics, workspace crop, normalisation ranges) live in [`foar/constants.py`](foar/constants.py); edit them for a new dataset **before** preprocessing.

Convert the raw episodes once (uses the GPU when available):

```bash
foar-preprocess --raw-path data/wipe --cache-path data/cache/wipe
```

The cache stores, per frame, the voxel-downsampled (5 mm) and workspace-cropped point cloud, a 224×224 image, the TCP pose in the camera frame and the gripper width, plus the force/torque stream already rotated into the camera frame.

## Training

```bash
bash scripts/train.sh            # wipe task, same hyper-parameters as the paper
# or
foar-train --data.cache-path data/cache/wipe --ckpt-dir logs/wipe --batch-size 64
```

Useful flags: `--batch-size` (32 GB of VRAM allows much more than 64; scale `--lr` with it), `--num-workers` (12–16 on a 24-core CPU), `--no-compile`, `--no-bf16`, `--max-steps N` for a quick benchmark, `--resume logs/wipe/policy_last.ckpt`. Every flag: `foar-train --help`.

Checkpoints contain the model, optimizer and scheduler state plus the config. 10% of episodes are held out for validation by default (`--data.val-fraction`); validation loss is logged every `--val-epochs` epochs and plotted to `<ckpt-dir>/loss.png`.

## Offline evaluation

```bash
foar-evaluate --ckpt logs/wipe/policy_last.ckpt              # held-out episodes
```

Reports translation (mm), rotation (deg) and gripper (mm) errors of the predicted action chunk against the demonstration, and contact-classifier accuracy / precision / recall.

## Tests

```bash
foar-synthetic --out data/synthetic   # tiny fake dataset in the raw layout
pytest -q                             # sparse conv vs dense Conv3d, geometry, end-to-end train/resume/eval
```

## Differences from the original implementation

- Voxel coordinates use `floor(xyz / voxel)` (the original truncated toward zero), and voxels hit by several points average their features.
- When a cloud yields more than `max_num_token` (100) tokens, tokens are kept in a fixed spatial-hash order instead of MinkowskiEngine's internal order.
- Colour jitter is applied to the cached 224×224 image and, with the same parameters, to the point colours (the original jittered the full-resolution image before building the cloud).
- The contact classifier is trained with `BCEWithLogits` (numerically safe under bf16); the model output is unchanged.
- `--num-inference-steps` (DDIM steps) is now a real option; the original hard-coded 20.
- Checkpoints from the original code are not compatible.

## ✍️ Citation

```bibtex
@ARTICLE{10964857,
  author={He, Zihao and Fang, Hongjie and Chen, Jingjing and Fang, Hao-Shu and Lu, Cewu},
  journal={IEEE Robotics and Automation Letters}, 
  title={FoAR: Force-Aware Reactive Policy for Contact-Rich Robotic Manipulation}, 
  year={2025},
  volume={10},
  number={6},
  pages={5625-5632},
  keywords={Robots;Robot sensing systems;Force;Point cloud compression;Dynamics;Sensors;Visualization;Transformers;Noise measurement;Training;Force and tactile sensing;imitation learning;perception for grasping and manipulation},
  doi={10.1109/LRA.2025.3560871}}
```

