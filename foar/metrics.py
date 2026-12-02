"""Action / contact metrics shared by offline evaluation and periodic evaluation during training."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from foar.data.dataset import unnormalize_action
from foar.geometry import geodesic_angle, rotation_6d_to_matrix


def to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def action_metrics(
    model,
    batches: Iterable[dict],
    device: str,
    *,
    bf16: bool = True,
    num_inference_steps: int | None = None,
    cls_threshold: float = 0.5,
    max_batches: int | None = None,
    seed: int = 0,
) -> dict:
    """Sample action chunks with the diffusion head and compare them with the demonstrations.

    Returns translation / rotation / gripper errors (mean over the horizon and for the first
    step) and contact-classifier accuracy, precision and recall. Leaves the model in eval mode.
    """
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    use_bf16 = bf16 and device.startswith("cuda")
    sums = {"trans_mm": 0.0, "rot_deg": 0.0, "grip_mm": 0.0, "trans_mm_first": 0.0, "rot_deg_first": 0.0}
    tp = fp = fn = tn = 0
    n = 0
    for i, batch in enumerate(batches):
        if max_batches is not None and i >= max_batches:
            break
        b = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            prob, pred = model.predict(b["coords"], b["feats"], b["force"], b["image"], num_inference_steps, gen)
        pred = unnormalize_action(pred.float())
        gt = b["action"].float()
        trans = (pred[..., :3] - gt[..., :3]).norm(dim=-1) * 1000.0
        rot = torch.rad2deg(geodesic_angle(rotation_6d_to_matrix(pred[..., 3:9]), rotation_6d_to_matrix(gt[..., 3:9])))
        grip = (pred[..., 9] - gt[..., 9]).abs() * 1000.0
        sums["trans_mm"] += trans.mean(1).sum().item()
        sums["rot_deg"] += rot.mean(1).sum().item()
        sums["grip_mm"] += grip.mean(1).sum().item()
        sums["trans_mm_first"] += trans[:, 0].sum().item()
        sums["rot_deg_first"] += rot[:, 0].sum().item()
        p = prob >= cls_threshold
        y = b["contact"] > 0.5
        tp += int((p & y).sum())
        fp += int((p & ~y).sum())
        fn += int((~p & y).sum())
        tn += int((~p & ~y).sum())
        n += gt.shape[0]

    metrics = {k: v / max(n, 1) for k, v in sums.items()}
    metrics.update(
        samples=n,
        contact_accuracy=(tp + tn) / max(n, 1),
        contact_precision=tp / max(tp + fp, 1),
        contact_recall=tp / max(tp + fn, 1),
        contact_positive_rate=(tp + fn) / max(n, 1),
    )
    return metrics
