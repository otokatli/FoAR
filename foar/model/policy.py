"""FoAR policy: sparse point-cloud tokens + force tokens -> gated fusion -> diffusion action head."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from foar import constants as C
from foar.model.diffusion import DiffusionHead
from foar.model.sparse import SparseResNet14, SparseTensor
from foar.model.transformer import Transformer


@dataclass
class ModelConfig:
    num_action: int = 20
    """Action horizon (set from ``data.num_action`` when training)."""
    num_obs_force: int = 200
    """Force window length (set from ``data.num_obs_force`` when training)."""
    action_dim: int = 10
    obs_feature_dim: int = 512
    hidden_dim: int = 512
    nheads: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 1
    dim_feedforward: int = 2048
    dropout: float = 0.1
    max_num_token: int = 100
    """Max point-cloud tokens per sample (100 for voxel_size=0.005)."""
    max_pos: int = 800
    """Position range [-max_pos/2, max_pos/2) in voxels; 800 for voxel_size=0.005."""
    num_inference_steps: int = 20
    """DDIM denoising steps at inference."""
    pretrained_classifier: bool = True
    """Initialise the contact classifier's ResNet18 with ImageNet weights."""


class SparsePositionalEncoding(nn.Module):
    """Fixed sinusoidal encoding of integer (x, y, z) voxel coordinates."""

    def __init__(self, dim: int, temperature: float = 10000.0, max_pos: int = 800):
        super().__init__()
        self.max_pos, self.origin = max_pos, max_pos // 2
        steps = [dim // 3, dim // 3, dim - 2 * (dim // 3)]
        assert all(n % 2 == 0 for n in steps), f"positional encoding needs dim//3 and the remainder even, got {dim}"
        pos = torch.arange(max_pos, dtype=torch.float32)[:, None]
        tables = []
        for n in steps:
            t = torch.arange(n, dtype=torch.float32)
            t = temperature ** (2 * (t // 2) / n)
            v = pos / t
            tables.append(torch.stack([v[:, 0::2].sin(), v[:, 1::2].cos()], dim=2).flatten(1))
        for i, t in enumerate(tables):
            self.register_buffer(f"table{i}", t, persistent=False)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        idx = (xyz.long() + self.origin).clamp_(0, self.max_pos - 1)
        return torch.cat([self.table0[idx[:, 0]], self.table1[idx[:, 1]], self.table2[idx[:, 2]]], dim=-1)


class Sparse3DEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, max_num_token: int, max_pos: int):
        super().__init__()
        self.backbone = SparseResNet14(input_dim, output_dim)
        self.pos = SparsePositionalEncoding(output_dim, max_pos=max_pos)
        self.max_num_token, self.output_dim = max_num_token, output_dim

    def forward(self, x: SparseTensor, batch_size: int):
        y = self.backbone(x)
        feats, coords = y.F, y.C
        # order tokens within each sample by a fixed spatial hash (stable, not biased to one corner)
        h = ((coords[:, 1] * 73856093) ^ (coords[:, 2] * 19349663) ^ (coords[:, 3] * 83492791)) & 0xFFFFFF
        order = torch.argsort((coords[:, 0] << 24) | h)
        feats, coords = feats[order], coords[order]
        b = coords[:, 0].contiguous()
        first = torch.searchsorted(b, torch.arange(batch_size, device=b.device))
        rank = torch.arange(b.shape[0], device=b.device) - first[b]
        keep = rank < self.max_num_token
        b, rank = b[keep], rank[keep]
        tokens = feats.new_zeros(batch_size, self.max_num_token, self.output_dim)
        pos = tokens.new_zeros(batch_size, self.max_num_token, self.output_dim)
        tokens[b, rank] = feats[keep]
        pos[b, rank] = self.pos(coords[keep, 1:]).to(pos.dtype)
        pad = torch.ones(batch_size, self.max_num_token, dtype=torch.bool, device=feats.device)
        pad[b, rank] = False
        pad[:, 0] = False  # an empty cloud still attends to one (zero) token instead of producing NaNs
        return tokens, pos, pad


class ForceEncoder(nn.Module):
    def __init__(self, num_obs_force: int, input_dim: int, output_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, output_dim), nn.LayerNorm(output_dim), nn.ReLU(),
        )  # fmt: skip
        pe = torch.zeros(num_obs_force, output_dim)
        position = torch.arange(num_obs_force).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, output_dim, 2).float() * -(math.log(10000.0) / output_dim))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * div), torch.cos(position * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, force: torch.Tensor):
        b, t, _ = force.shape
        return self.mlp(force), self.pe[:t].unsqueeze(0).expand(b, -1, -1), None


class ContactClassifier(nn.Module):
    """ResNet18(image) + MLP(force window) -> logit of future contact."""

    def __init__(self, num_obs_force: int, pretrained: bool):
        super().__init__()
        self.resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        feat = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        self.force_fc = nn.Sequential(nn.Linear(6 * num_obs_force, 128), nn.ReLU(), nn.Linear(128, 256))
        self.fc = nn.Linear(feat + 256, 1)

    def forward(self, image: torch.Tensor, force: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat([self.resnet(image), self.force_fc(force.flatten(1))], dim=1)).squeeze(1)


class FoAR(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        assert cfg.obs_feature_dim == d, "obs_feature_dim must equal hidden_dim"
        self.sparse_encoder = Sparse3DEncoder(6, d, cfg.max_num_token, cfg.max_pos)
        self.force_encoder = ForceEncoder(cfg.num_obs_force, 6, d)
        tf = dict(d_model=d, nhead=cfg.nheads, num_encoder_layers=cfg.num_encoder_layers,
                  num_decoder_layers=cfg.num_decoder_layers, dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout)  # fmt: skip
        self.sparse_transformer = Transformer(**tf)
        self.force_transformer = Transformer(**tf)
        self.sparse_readout_embed = nn.Embedding(1, d)
        self.force_readout_embed = nn.Embedding(1, d)
        self.flat_embed = nn.Embedding(1, d)
        self.classifier = ContactClassifier(cfg.num_obs_force, cfg.pretrained_classifier)
        self.action_decoder = DiffusionHead(cfg.action_dim, cfg.num_action, 2 * d, num_inference_steps=cfg.num_inference_steps)
        self.register_buffer("img_mean", torch.tensor(C.IMG_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(C.IMG_STD).view(1, 3, 1, 1), persistent=False)

    def normalize_image(self, image_u8: torch.Tensor) -> torch.Tensor:
        x = image_u8.float().div_(255.0)
        return ((x - self.img_mean) / self.img_std).contiguous(memory_format=torch.channels_last)

    def encode(self, coords, feats, force, image_u8):
        b = force.shape[0]
        cloud = SparseTensor.from_points(coords, feats)
        src, pos, pad = self.sparse_encoder(cloud, b)
        sparse_readout = self.sparse_transformer(src, pad, self.sparse_readout_embed.weight, pos)[:, 0]
        f_feat, f_pos, f_pad = self.force_encoder(force)
        force_readout = self.force_transformer(f_feat, f_pad, self.force_readout_embed.weight, f_pos)[:, 0]
        logit = self.classifier(self.normalize_image(image_u8), force)
        w = torch.sigmoid(logit).unsqueeze(1).to(force_readout.dtype)
        force_readout = w * force_readout + (1 - w) * self.flat_embed.weight
        return torch.cat([sparse_readout, force_readout.to(sparse_readout.dtype)], dim=1), logit

    def forward(self, coords, feats, force, image_u8, actions, contact):
        """Training: returns (action diffusion loss, contact BCE loss, contact logits (B,))."""
        cond, logit = self.encode(coords, feats, force, image_u8)
        loss_action = self.action_decoder.compute_loss(cond, actions)
        loss_cls = F.binary_cross_entropy_with_logits(logit.float(), contact)
        return loss_action, loss_cls, logit.detach()

    @torch.no_grad()
    def predict(self, coords, feats, force, image_u8, num_inference_steps: int | None = None, generator=None):
        """Returns (contact probability (B,), normalised actions (B, num_action, action_dim))."""
        cond, logit = self.encode(coords, feats, force, image_u8)
        return torch.sigmoid(logit.float()), self.action_decoder.sample(cond, num_inference_steps, generator)
