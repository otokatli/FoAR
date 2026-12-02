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
from foar.metrics import action_metrics, to_device
from foar.model import FoAR, ModelConfig
from foar.tracking import RunLogger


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
    """Log training scalars (console, TensorBoard, metrics.jsonl) every N optimizer steps."""
    eval_epochs: int = 50
    """Every N epochs, sample actions on held-out episodes and log mm / deg errors (0 disables)."""
    eval_max_batches: int | None = 20
    """Batches used by the periodic action evaluation (None = whole validation split)."""
    tensorboard: bool = True
    """Write TensorBoard event files to ``<ckpt_dir>/tb``."""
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
def validate(model: FoAR, loader: DataLoader, cfg: TrainConfig, autocast) -> dict[str, float]:
    """Diffusion / contact losses and contact accuracy on the held-out episodes."""
    model.eval()
    tot_a = torch.zeros((), device=cfg.device)
    tot_c = torch.zeros((), device=cfg.device)
    correct = torch.zeros((), device=cfg.device)
    n_batches, n_samples = 0, 0
    for batch in loader:
        b = to_device(batch, cfg.device)
        with autocast():
            la, lc, logit = model(b["coords"], b["feats"], b["force"], b["image"], b["action_normalized"], b["contact"])
        tot_a += la.detach()
        tot_c += lc.detach()
        correct += ((logit > 0).float() == b["contact"]).sum()
        n_batches += 1
        n_samples += b["contact"].shape[0]
    model.train()
    return {
        "action_loss": (tot_a / max(n_batches, 1)).item(),
        "cls_loss": (tot_c / max(n_batches, 1)).item(),
        "cls_accuracy": (correct / max(n_samples, 1)).item(),
    }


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

    logger = RunLogger(cfg.ckpt_dir, tensorboard=cfg.tensorboard, purge_step=step if cfg.resume else None)
    logger.text("config", "```\n" + json.dumps(dataclasses.asdict(cfg), indent=2) + "\n```")
    params = [p for p in model.parameters() if p.requires_grad]
    max_norm = cfg.grad_clip if cfg.grad_clip else float("inf")  # inf = measure the norm without clipping

    model.train()
    done = False
    last = None
    for epoch in range(start_epoch, cfg.num_epochs):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        epoch_t0 = time.perf_counter()
        # running sums since the last log line (kept on the GPU: no host sync per step)
        win = {k: torch.zeros((), device=cfg.device) for k in ("loss", "action", "cls", "correct", "grad_norm")}
        win_steps = win_samples = 0
        win_t0, win_wait = time.perf_counter(), 0.0
        ep_loss = torch.zeros((), device=cfg.device)
        ep_action = torch.zeros((), device=cfg.device)
        ep_cls = torch.zeros((), device=cfg.device)
        ep_steps = 0
        it = iter(train_loader)
        while True:
            t_fetch = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            b = to_device(batch, cfg.device)
            win_wait += time.perf_counter() - t_fetch  # host time blocked on the data loader
            with autocast():
                loss_action, loss_cls, logit = model(b["coords"], b["feats"], b["force"], b["image"], b["action_normalized"], b["contact"])
                loss = loss_action + cfg.alpha * loss_cls
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
            optimizer.step()
            scheduler.step()

            bs = b["force"].shape[0]
            win["loss"] += loss.detach()
            win["action"] += loss_action.detach()
            win["cls"] += loss_cls.detach()
            win["correct"] += ((logit > 0).float() == b["contact"]).sum()
            win["grad_norm"] += grad_norm.detach()
            ep_loss += loss.detach()
            ep_action += loss_action.detach()
            ep_cls += loss_cls.detach()
            win_steps += 1
            win_samples += bs
            ep_steps += 1
            step += 1

            if step % cfg.log_steps == 0:
                if cuda:
                    torch.cuda.synchronize()  # so the window's wall time includes all queued GPU work
                elapsed = time.perf_counter() - win_t0
                scalars = {
                    "train/loss": (win["loss"] / win_steps).item(),
                    "train/action_loss": (win["action"] / win_steps).item(),
                    "train/cls_loss": (win["cls"] / win_steps).item(),
                    "train/cls_accuracy": (win["correct"] / win_samples).item(),
                    "train/grad_norm": (win["grad_norm"] / win_steps).item(),
                    "train/lr": scheduler.get_last_lr()[0],
                    "perf/samples_per_sec": win_samples / elapsed,
                    "perf/step_time_ms": 1000.0 * elapsed / win_steps,
                    "perf/data_wait_ms": 1000.0 * win_wait / win_steps,
                    "perf/data_wait_frac": win_wait / elapsed,
                }
                logger.log(scalars, step, epoch)
                print(f"epoch {epoch} step {step} loss {scalars['train/loss']:.5f} action {scalars['train/action_loss']:.5f} "
                      f"cls {scalars['train/cls_loss']:.4f} acc {scalars['train/cls_accuracy']:.3f} "
                      f"grad {scalars['train/grad_norm']:.3f} lr {scalars['train/lr']:.2e} "
                      f"{scalars['perf/samples_per_sec']:.0f} samples/s, data wait {100 * scalars['perf/data_wait_frac']:.0f}%")  # fmt: skip
                win = {k: torch.zeros_like(v) for k, v in win.items()}
                win_steps = win_samples = 0
                win_t0, win_wait = time.perf_counter(), 0.0
            if cfg.max_steps is not None and step >= cfg.max_steps:
                done = True
                break

        final_epoch = done or epoch + 1 == cfg.num_epochs
        record = {
            "epoch": epoch,
            "loss": (ep_loss / max(ep_steps, 1)).item(),
            "action_loss": (ep_action / max(ep_steps, 1)).item(),
            "cls_loss": (ep_cls / max(ep_steps, 1)).item(),
        }
        epoch_scalars = {
            "epoch/loss": record["loss"],
            "epoch/action_loss": record["action_loss"],
            "epoch/cls_loss": record["cls_loss"],
            "perf/epoch_time_s": time.perf_counter() - epoch_t0,
        }
        if cuda:
            epoch_scalars["perf/peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        if val_loader is not None and ((epoch + 1) % cfg.val_epochs == 0 or final_epoch):
            val = validate(model, val_loader, cfg, autocast)
            record["val_action_loss"], record["val_cls_loss"] = val["action_loss"], val["cls_loss"]
            epoch_scalars.update({f"val/{k}": v for k, v in val.items()})
        if val_loader is not None and cfg.eval_epochs > 0 and ((epoch + 1) % cfg.eval_epochs == 0 or final_epoch):
            m = action_metrics(model, val_loader, cfg.device, bf16=use_bf16, max_batches=cfg.eval_max_batches, seed=cfg.seed)
            model.train()
            for k in ("trans_mm", "rot_deg", "grip_mm", "trans_mm_first", "rot_deg_first",
                      "contact_accuracy", "contact_precision", "contact_recall"):  # fmt: skip
                epoch_scalars[f"eval/{k}"] = m[k]
                record[f"eval_{k}"] = m[k]
        logger.log(epoch_scalars, step, epoch)
        history.append(record)
        print(json.dumps({**record, **{k: v for k, v in epoch_scalars.items() if k.startswith("perf/")}}))
        if (epoch + 1) % cfg.save_epochs == 0:
            save(f"policy_epoch_{epoch + 1}_seed_{cfg.seed}.ckpt", epoch)
            plot_history(history, cfg.ckpt_dir)
        last = epoch
        if done:
            break

    path = save("policy_last.ckpt", last if last is not None else start_epoch)
    plot_history(history, cfg.ckpt_dir)
    logger.close()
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
