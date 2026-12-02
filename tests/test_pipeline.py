"""End to end on a synthetic raw dataset: preprocess -> dataset -> train a few steps -> evaluate."""

import dataclasses

import numpy as np
import pytest
import torch

from foar.data.dataset import Collate, DataConfig, FoARDataset, split_episodes
from foar.data.preprocess import PreprocessConfig, preprocess
from foar.data.synthetic import SyntheticConfig, make
from foar.evaluate import EvalConfig, evaluate
from foar.model import ModelConfig
from foar.tracking import read_metrics
from foar.train import TrainConfig, load_model, train


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("foar")
    raw = make(SyntheticConfig(out=str(root / "raw"), episodes=4, frames=10))
    preprocess(PreprocessConfig(raw_path=raw, cache_path=str(root / "cache"), device="cpu", io_threads=2))
    return str(root / "cache")


def small_cfg(cache, tmp_path, **kw):
    data = DataConfig(cache_path=cache, num_obs_force=20, num_action=8, num_action_force=30, val_fraction=0.25)
    model = ModelConfig(num_action=8, num_obs_force=20, hidden_dim=96, obs_feature_dim=96, nheads=4,
                        dim_feedforward=128, num_encoder_layers=1, pretrained_classifier=False, num_inference_steps=4)
    return TrainConfig(data=data, model=model, ckpt_dir=str(tmp_path / "ckpt"), batch_size=4, num_epochs=2,
                       warmup_steps=1, num_workers=0, device="cpu", compile=False, bf16=False, log_steps=1,
                       val_epochs=1, save_epochs=1, eval_epochs=1, eval_max_batches=1, **kw)


def test_split_is_deterministic_and_disjoint():
    eps = [f"e{i}" for i in range(10)]
    tr, va = split_episodes(eps, 0.2, "train"), split_episodes(eps, 0.2, "val")
    assert set(tr) | set(va) == set(eps) and not set(tr) & set(va)
    assert va == ["e4", "e9"]


def test_cache_contents(cache):
    ds = FoARDataset(DataConfig(cache_path=cache, val_fraction=0.0), subset="train", train=False)
    assert len(ds) == 4 * 9
    s = ds[0]
    assert s["image"].shape == (3, 224, 224) and s["image"].dtype == torch.uint8
    assert s["points"].shape[0] > 50 and s["feats"].shape[1] == 6
    assert s["action"].shape == (20, 10) and s["force"].shape == (200, 6)
    # table at 0.8 m below the camera survives the workspace crop
    assert np.isclose(s["points"][:, 2].max().item(), 0.8, atol=0.01)
    # contact label: synthetic force jumps to ~15 N half way through each episode
    short = FoARDataset(DataConfig(cache_path=cache, val_fraction=0.0, num_obs_force=20, num_action_force=10), "train", train=False)
    labels = [bool(short[i]["contact"]) for i in range(9)]
    assert labels[-1] and not labels[0]


def test_augmentation_keeps_shapes(cache):
    ds = FoARDataset(DataConfig(cache_path=cache, val_fraction=0.0, aug_jitter_prob=1.0), subset="train")
    batch = Collate(0.005)([ds[i] for i in range(3)])
    assert batch["coords"].shape[1] == 4 and batch["coords"][:, 0].max() == 2
    assert batch["feats"].shape[0] == batch["coords"].shape[0]
    # rotation part of augmented actions stays a valid 6D rotation (unit rows)
    rows = batch["action"][..., 3:9].reshape(-1, 2, 3)
    torch.testing.assert_close(rows.norm(dim=-1), torch.ones(rows.shape[:2]), atol=1e-5, rtol=0)


def test_train_resume_and_evaluate(cache, tmp_path):
    cfg = small_cfg(cache, tmp_path, max_steps=3)
    path = train(cfg)
    model, ckpt = load_model(path)
    assert ckpt["step"] == 3 and "val_action_loss" in ckpt["history"][-1]
    assert all(np.isfinite(h["loss"]) for h in ckpt["history"])
    # logging: TensorBoard events + metrics.jsonl with train, perf, val and eval scalars
    ckpt_dir = tmp_path / "ckpt"
    assert any(p.name.startswith("events.out.tfevents") for p in (ckpt_dir / "tb").iterdir())
    rows = read_metrics(str(ckpt_dir / "metrics.jsonl"))
    keys = set().union(*rows)
    for k in ("train/loss", "train/cls_loss", "train/cls_accuracy", "train/grad_norm", "train/lr",
              "perf/samples_per_sec", "perf/data_wait_frac", "perf/epoch_time_s",
              "val/action_loss", "val/cls_accuracy", "eval/trans_mm", "eval/rot_deg", "eval/contact_accuracy"):
        assert k in keys, k
    assert [r["step"] for r in rows if "train/loss" in r] == [1, 2, 3]
    assert all(np.isfinite(v) for r in rows for k, v in r.items() if "/" in k)
    path2 = train(dataclasses.replace(cfg, resume=path, max_steps=5))
    steps = [r["step"] for r in read_metrics(str(ckpt_dir / "metrics.jsonl")) if "train/loss" in r]
    assert steps == [1, 2, 3, 4, 5]
    _, ckpt2 = load_model(path2)
    assert ckpt2["step"] == 5
    m = evaluate(EvalConfig(ckpt=path2, batch_size=4, num_workers=0, device="cpu", bf16=False))
    assert m["samples"] == 9 and np.isfinite(m["trans_mm"]) and 0 <= m["contact_accuracy"] <= 1
