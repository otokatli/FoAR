"""DDIM diffusion action head (epsilon prediction) conditioned on a global feature."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from foar.model.unet1d import ConditionalUnet1D


class DiffusionHead(nn.Module):
    def __init__(
        self,
        action_dim: int,
        horizon: int,
        cond_dim: int,
        num_train_timesteps: int = 100,
        num_inference_steps: int = 20,
        diffusion_step_embed_dim: int = 256,
        down_dims: tuple[int, ...] = (256, 512),
        kernel_size: int = 5,
        n_groups: int = 8,
    ):
        super().__init__()
        self.model = ConditionalUnet1D(
            input_dim=action_dim,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=True,
        )
        self.scheduler = DDIMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )
        self.action_dim, self.horizon = action_dim, horizon
        self.num_inference_steps = num_inference_steps
        self.register_buffer("alphas_cumprod", self.scheduler.alphas_cumprod.clone().float(), persistent=False)

    def compute_loss(self, cond: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        b = actions.shape[0]
        noise = torch.randn_like(actions)
        t = torch.randint(0, self.scheduler.config.num_train_timesteps, (b,), device=actions.device)
        # forward diffusion on-device (no host round-trip through diffusers' add_noise)
        a = self.alphas_cumprod[t].view(b, 1, 1)
        noisy = a.sqrt() * actions + (1 - a).sqrt() * noise
        pred = self.model(noisy, t, global_cond=cond)
        return F.mse_loss(pred.float(), noise)

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, num_inference_steps: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        b = cond.shape[0]
        x = torch.randn((b, self.horizon, self.action_dim), device=cond.device, generator=generator)
        self.scheduler.set_timesteps(num_inference_steps or self.num_inference_steps, device=cond.device)
        for t in self.scheduler.timesteps:
            eps = self.model(x, t, global_cond=cond).float()
            x = self.scheduler.step(eps, t, x, generator=generator).prev_sample
        return x
