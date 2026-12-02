"""Offline evaluation of a trained checkpoint on held-out episodes.

Reports action errors against the demonstrations (translation in mm, rotation in
degrees, gripper width in mm, over the whole predicted horizon and the first step)
and contact-classifier accuracy / precision / recall.

Example::

    foar-evaluate --ckpt logs/wipe/policy_last.ckpt
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass

import torch
import tyro
from torch.utils.data import DataLoader
from tqdm import tqdm

from foar.data.dataset import Collate, DataConfig, FoARDataset
from foar.metrics import action_metrics
from foar.train import load_model


@dataclass
class EvalConfig:
    ckpt: str
    subset: str = "val"
    """'val' (held-out episodes) or 'train'."""
    cache_path: str | None = None
    """Override the cache path stored in the checkpoint."""
    batch_size: int = 64
    num_workers: int = 8
    num_inference_steps: int | None = None
    cls_threshold: float = 0.5
    max_batches: int | None = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    bf16: bool = True
    seed: int = 0
    out: str | None = None
    """Optional path to write the metrics JSON."""


def evaluate(cfg: EvalConfig) -> dict:
    model, ckpt = load_model(cfg.ckpt, cfg.device)
    dcfg = DataConfig(**{**ckpt["config"]["data"]})
    dcfg = dataclasses.replace(dcfg, aug=False, aug_jitter=False, cam_ids=tuple(dcfg.cam_ids),
                               **({"cache_path": cfg.cache_path} if cfg.cache_path else {}))  # fmt: skip
    ds = FoARDataset(dcfg, subset=cfg.subset, train=False)
    if len(ds) == 0:
        raise RuntimeError(f"no samples in subset '{cfg.subset}' (val_fraction={dcfg.val_fraction})")
    loader = DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, collate_fn=Collate(dcfg.voxel_size))
    metrics = action_metrics(
        model,
        tqdm(loader, desc="evaluate"),
        cfg.device,
        bf16=cfg.bf16,
        num_inference_steps=cfg.num_inference_steps,
        cls_threshold=cfg.cls_threshold,
        max_batches=cfg.max_batches,
        seed=cfg.seed,
    )
    print(json.dumps(metrics, indent=2))
    if cfg.out:
        with open(cfg.out, "w") as f:
            json.dump(metrics, f, indent=2)
    return metrics


def main() -> None:
    evaluate(tyro.cli(EvalConfig))


if __name__ == "__main__":
    main()
