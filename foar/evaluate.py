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

from foar.data.dataset import Collate, DataConfig, FoARDataset, unnormalize_action
from foar.geometry import geodesic_angle, rotation_6d_to_matrix
from foar.train import load_model, to_device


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


@torch.no_grad()
def evaluate(cfg: EvalConfig) -> dict:
    model, ckpt = load_model(cfg.ckpt, cfg.device)
    model.eval()
    dcfg = DataConfig(**{**ckpt["config"]["data"]})
    dcfg = dataclasses.replace(dcfg, aug=False, aug_jitter=False, cam_ids=tuple(dcfg.cam_ids),
                               **({"cache_path": cfg.cache_path} if cfg.cache_path else {}))  # fmt: skip
    ds = FoARDataset(dcfg, subset=cfg.subset, train=False)
    if len(ds) == 0:
        raise RuntimeError(f"no samples in subset '{cfg.subset}' (val_fraction={dcfg.val_fraction})")
    loader = DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, collate_fn=Collate(dcfg.voxel_size))
    gen = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
    use_bf16 = cfg.bf16 and cfg.device.startswith("cuda")

    sums = {"trans_mm": 0.0, "rot_deg": 0.0, "grip_mm": 0.0, "trans_mm_first": 0.0, "rot_deg_first": 0.0}
    tp = fp = fn = tn = 0
    n = 0
    for i, batch in enumerate(tqdm(loader, desc="evaluate")):
        if cfg.max_batches is not None and i >= cfg.max_batches:
            break
        b = to_device(batch, cfg.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            prob, pred = model.predict(b["coords"], b["feats"], b["force"], b["image"], cfg.num_inference_steps, gen)
        pred = unnormalize_action(pred.float())
        gt = b["action"].float()
        trans = (pred[..., :3] - gt[..., :3]).norm(dim=-1) * 1000.0
        rot = torch.rad2deg(geodesic_angle(rotation_6d_to_matrix(pred[..., 3:9]), rotation_6d_to_matrix(gt[..., 3:9])))
        grip = (pred[..., 9] - gt[..., 9]).abs() * 1000.0
        bs = gt.shape[0]
        sums["trans_mm"] += trans.mean(1).sum().item()
        sums["rot_deg"] += rot.mean(1).sum().item()
        sums["grip_mm"] += grip.mean(1).sum().item()
        sums["trans_mm_first"] += trans[:, 0].sum().item()
        sums["rot_deg_first"] += rot[:, 0].sum().item()
        p = prob >= cfg.cls_threshold
        y = b["contact"] > 0.5
        tp += int((p & y).sum())
        fp += int((p & ~y).sum())
        fn += int((~p & y).sum())
        tn += int((~p & ~y).sum())
        n += bs

    metrics = {k: v / max(n, 1) for k, v in sums.items()}
    metrics.update(
        samples=n,
        contact_accuracy=(tp + tn) / max(n, 1),
        contact_precision=tp / max(tp + fp, 1),
        contact_recall=tp / max(tp + fn, 1),
        contact_positive_rate=(tp + fn) / max(n, 1),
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
