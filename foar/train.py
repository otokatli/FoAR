"""Train FoAR on a preprocessed cache (single GPU, bf16, optional torch.compile).

Example::

    foar-train --data.cache-path data/cache/wipe --ckpt-dir logs/wipe
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import tyro
from diffusers.optimization import get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader

from foar.data.dataset import Collate, DataConfig, FoARDataset, worker_init_fn
from foar.model import FoAR, ModelConfig


@dataclass
class TrainConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ckpt_dir: str = "logs/foar"
    resume: str | None = None
    """Checkpoint (``*.ckpt``) to resume model, optimizer and scheduler state from."""
    batch_size: int = 64
    num_epochs: int = 1000
    max_steps: int | None = None
    """Stop after this many optimizer steps (for smoke tests / benchmarking)."""
    lr: float = 3e-4
    weight_decay: float = 1e-6
    warmup_steps: int = 2000
    alpha: float = 10.0
    """Weight of the contact-classification loss."""
    grad_clip: float | None = None
    num_workers: int = 12
    """DataLoader workers (12-16 suits a 24-core Core Ultra 9 285K)."""
    prefetch_factor: int = 4
    save_epochs: int = 100
    val_epochs: int = 10
    log_steps: int = 50
    seed: int = 233
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    bf16: bool = True
    """bfloat16 autocast (CUDA only)."""
    compile: bool = True
    """torch.compile the dense parts (transformers, classifier, U-Net). CUDA only."""


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_loader(cfg: TrainConfig, subset: str) -> DataLoader | None:
    ds = FoARDataset(cfg.data, subset=subset)
    if len(ds) == 0:
        return None
    workers = cfg.num_workers
    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=subset == "train",
        drop_last=subset == "train",  # fixed shapes for torch.compile
        num_workers=workers,
        collate_fn=Collate(cfg.data.voxel_size),
        pin_memory=cfg.device.startswith("cuda"),
        persistent_workers=workers > 0,
        prefetch_factor=cfg.prefetch_factor if workers > 0 else None,
        worker_init_fn=worker_init_fn,
    )


def to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def compile_dense_parts(model: FoAR) -> None:
    model.sparse_transformer = torch.compile(model.sparse_transformer)
    model.force_transformer = torch.compile(model.force_transformer)
    model.force_encoder = torch.compile(model.force_encoder)
    model.classifier = torch.compile(model.classifier)
    model.action_decoder.model = torch.compile(model.action_decoder.model)


def unwrap_state_dict(model: torch.nn.Module) -> dict:
    """State dict without torch.compile's ``_orig_mod.`` prefixes."""
    return {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()}


def load_model(ckpt_path: str, device: str = "cpu") -> tuple[FoAR, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**{**ckpt["config"]["model"], "pretrained_classifier": False})
    model = FoAR(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


@torch.no_grad()
def validate(model: FoAR, loader: DataLoader, cfg: TrainConfig, autocast) -> tuple[float, float]:
    model.eval()
    tot_a = torch.zeros((), device=cfg.device)
    tot_c = torch.zeros((), device=cfg.device)
    n = 0
    for batch in loader:
        b = to_device(batch, cfg.device)
        with autocast():
            la, lc = model(b["coords"], b["feats"], b["force"], b["image"], b["action_normalized"], b["contact"])
        tot_a += la.detach()
        tot_c += lc.detach()
        n += 1
    model.train()
    return (tot_a / max(n, 1)).item(), (tot_c / max(n, 1)).item()


def train(cfg: TrainConfig) -> str:
    # the model's horizon / force window always follow the data config
    cfg = dataclasses.replace(
        cfg, model=dataclasses.replace(cfg.model, num_action=cfg.data.num_action, num_obs_force=cfg.data.num_obs_force)
    )
    set_seed(cfg.seed)
    cuda = cfg.device.startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name()} (capability {torch.cuda.get_device_capability()})")
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    with open(os.path.join(cfg.ckpt_dir, "config.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)

    train_loader = make_loader(cfg, "train")
    if train_loader is None:
        raise RuntimeError(f"No training samples found in {cfg.data.cache_path}/{cfg.data.split}")
    val_loader = make_loader(dataclasses.replace(cfg, num_workers=min(cfg.num_workers, 4)), "val")
    print(f"train samples: {len(train_loader.dataset)}, val samples: {len(val_loader.dataset) if val_loader else 0}")

    model = FoAR(cfg.model).to(cfg.device)
    print(f"parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.95, 0.999), weight_decay=cfg.weight_decay, fused=cuda
    )
    total_steps = len(train_loader) * cfg.num_epochs
    if cfg.max_steps is not None:
        total_steps = min(total_steps, cfg.max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.warmup_steps, total_steps)

    start_epoch, step, history = 0, 0, []
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, step, history = ckpt["epoch"] + 1, ckpt["step"], ckpt.get("history", [])
        print(f"resumed from {cfg.resume} at epoch {start_epoch}")

    if cfg.compile and cuda:
        compile_dense_parts(model)

    use_bf16 = cfg.bf16 and cuda

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)

    def save(name: str, epoch: int) -> str:
        path = os.path.join(cfg.ckpt_dir, name)
        torch.save(
            {
                "model": unwrap_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "step": step,
                "history": history,
                "config": dataclasses.asdict(cfg),
            },
            path,
        )
        return path

    model.train()
    done = False
    last = None
    for epoch in range(start_epoch, cfg.num_epochs):
        sum_loss = torch.zeros((), device=cfg.device)
        sum_action = torch.zeros((), device=cfg.device)
        n, t0, samples = 0, time.perf_counter(), 0
        for batch in train_loader:
            b = to_device(batch, cfg.device)
            with autocast():
                loss_action, loss_cls = model(b["coords"], b["feats"], b["force"], b["image"], b["action_normalized"], b["contact"])
                loss = loss_action + cfg.alpha * loss_cls
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            sum_loss += loss.detach()
            sum_action += loss_action.detach()
            n += 1
            step += 1
            samples += b["force"].shape[0]
            if step % cfg.log_steps == 0:
                rate = samples / (time.perf_counter() - t0)
                print(f"epoch {epoch} step {step} loss {(sum_loss / n).item():.5f} action {(sum_action / n).item():.5f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} {rate:.0f} samples/s")  # fmt: skip
            if cfg.max_steps is not None and step >= cfg.max_steps:
                done = True
                break
        avg = (sum_loss / max(n, 1)).item()
        avg_action = (sum_action / max(n, 1)).item()
        record = {"epoch": epoch, "loss": avg, "action_loss": avg_action}
        if val_loader is not None and ((epoch + 1) % cfg.val_epochs == 0 or done or epoch + 1 == cfg.num_epochs):
            record["val_action_loss"], record["val_cls_loss"] = validate(model, val_loader, cfg, autocast)
        history.append(record)
        print(json.dumps(record))
        if (epoch + 1) % cfg.save_epochs == 0:
            save(f"policy_epoch_{epoch + 1}_seed_{cfg.seed}.ckpt", epoch)
            plot_history(history, cfg.ckpt_dir)
        last = epoch
        if done:
            break

    path = save("policy_last.ckpt", last if last is not None else start_epoch)
    plot_history(history, cfg.ckpt_dir)
    print(f"saved {path}")
    return path


def plot_history(history: list[dict], ckpt_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history:
        return
    fig, ax = plt.subplots()
    ep = [h["epoch"] for h in history]
    ax.plot(ep, [h["action_loss"] for h in history], label="train action loss")
    val = [(h["epoch"], h["val_action_loss"]) for h in history if "val_action_loss" in h]
    if val:
        ax.plot(*zip(*val), "o-", label="val action loss")
    ax.set_xlabel("epoch")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ckpt_dir, "loss.png"))
    plt.close(fig)


def main() -> None:
    train(tyro.cli(TrainConfig))


if __name__ == "__main__":
    main()
