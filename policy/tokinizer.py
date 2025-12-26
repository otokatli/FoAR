import math
from typing import List, Tuple, Optional, Union

import torch
import torch.nn as nn
import MinkowskiEngine as ME
import MinkowskiEngine.modules.resnet_block as ME_blocks

try:
    import transformer_engine.pytorch as te
    HAS_TE = True
except ImportError:
    HAS_TE = False
    print("Warning: TransformerEngine not found. Falling back to torch.nn.")

from pytorch3d.structures import Pointclouds


class MinkowskiResNet14(nn.Module):
    """
    A modernized implementation of the custom ResNet14 architecture found in
    'policy.minkowski.resnet'.

    Architecture specifics from legacy code:
    - Stem: Conv(k=3) -> BN -> ReLU -> Pool(k=2, s=2)
    - 4 Layers, each with 1 BasicBlock.
    - Feature channels: 64 -> 64 -> 128 -> 256 -> 512
    - Aggressive downsampling: Stride 2 is used in the Stem AND every Layer.
    - Final projection: 1x1 Conv to output_dim.
    """
    def __init__(self, in_channels: int, out_channels: int, dimension: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.PLANES = (64, 128, 256, 512)
        init_dim = 64

        # --- STEM ---
        self.conv1 = ME.MinkowskiConvolution(
            in_channels, init_dim, kernel_size=3, stride=1, dimension=dimension
        )
        self.bn1 = ME.MinkowskiBatchNorm(init_dim)
        self.relu = ME.MinkowskiReLU()
        self.pool = ME.MinkowskiAvgPooling(kernel_size=2, stride=2, dimension=dimension)

        # --- LAYERS ---
        self.layer1 = self._make_layer(init_dim, self.PLANES[0], stride=2)
        self.layer2 = self._make_layer(self.PLANES[0], self.PLANES[1], stride=2)
        self.layer3 = self._make_layer(self.PLANES[1], self.PLANES[2], stride=2)
        self.layer4 = self._make_layer(self.PLANES[2], self.PLANES[3], stride=2)

        # --- FINAL PROJECTION ---
        self.final = ME.MinkowskiConvolution(
            self.PLANES[3], out_channels, kernel_size=1, stride=1, bias=True, dimension=dimension
        )

    def _make_layer(self, in_channels: int, out_channels: int, stride: int):
        """
        Creates a layer with a single BasicBlock (as defined in ResNet14 LAYERS=(1,1,1,1)).
        Handles the downsampling logic if stride != 1 or channels change.
        """
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                ME.MinkowskiConvolution(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False, dimension=self.dimension
                ),
                ME.MinkowskiBatchNorm(out_channels)
            )

        # We use the standard BasicBlock provided by MinkowskiEngine
        return ME_blocks.BasicBlock(
            in_channels, 
            out_channels, 
            stride=stride, 
            downsample=downsample,
            dimension=self.dimension
        )

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Final Projection
        x = self.final(x)

        return x

class Sparse3DEncoder(nn.Module):
    """
    Encodes a sparse 3D point cloud into fixed-size token embeddings.
    
    Modernization:
    - Uses MinkowskiEngine decomposition for fast batch splitting.
    - Uses PyTorch3D Pointclouds for robust padding and masking.
    """
    def __init__(self, input_dim: int = 6, output_dim: int = 512):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Self-contained ResNet14 implementation
        self.cloud_encoder = MinkowskiResNet14(in_channels=input_dim, out_channels=output_dim)
        self.position_embedding = SparsePositionalEncoding(output_dim)

    def forward(
            self,
            sinput: ME.SparseTensor,
            max_num_token: int = 100
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            sinput: Input ME.SparseTensor (coordinates + features).
            max_num_token: Max tokens to retain per cloud.

        Returns:
            tokens: [B, max_num_token, D]
            pos_emb: [B, max_num_token, D]
            token_padding_mask: [B, max_num_token] (True = padding)
        """
        # 1. Forward Pass (Heavy Downsampling happens here)
        soutput: ME.SparseTensor = self.cloud_encoder(sinput)

        # 2. Decompose Batch (Fast C++ backend via ME)
        # feats_list: List[Tensor], coords_list: List[Tensor]
        feats_list = soutput.decomposed_features
        coords_list = soutput.decomposed_coordinates

        # 3. Compute Positional Embeddings
        pos_list = self.position_embedding(coords_list)

        # 4. Batching & Padding via PyTorch3D
        # Combine [Feats, Pos] to pad them together
        combined_data = [torch.cat([f, p], dim=1) for f, p in zip(feats_list, pos_list)]

        clouds = Pointclouds(points=coords_list, features=combined_data)
        padded_data = clouds.features_padded() # [B, MaxPoints, D*2]

        # 5. Handle Truncation / Padding to fixed 'max_num_token'
        B, N, D2 = padded_data.shape

        if N > max_num_token:
            padded_data = padded_data[:, :max_num_token, :]
        elif N < max_num_token:
            padding = torch.zeros(
                (B, max_num_token - N, D2), 
                device=padded_data.device, 
                dtype=padded_data.dtype
            )
            padded_data = torch.cat([padded_data, padding], dim=1)

        # Split back
        tokens = padded_data[:, :, :self.output_dim]
        pos_emb = padded_data[:, :, self.output_dim:]

        # 6. Generate Padding Mask
        # Pytorch3D tracks valid points efficiently
        valid_points = clouds.num_points_per_cloud()

        indices = torch.arange(max_num_token, device=tokens.device).unsqueeze(0)
        token_padding_mask = indices >= valid_points.unsqueeze(1)

        return tokens, pos_emb, token_padding_mask

class SparsePositionalEncoding(nn.Module):
    """
    Sparse positional encoding for point tokens.
    Computes Sinusoidal embeddings based on 3D grid coordinates.
    """
    def __init__(self, num_pos_feats: int = 64, temperature: int = 10000, max_pos: int = 800):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.max_pos = max_pos
        self.origin_pos = max_pos // 2

        # Initialize fixed vectors as buffers (non-trainable, but saved with model)
        self._init_position_vector()

    def _init_position_vector(self):
        x_steps = y_steps = self.num_pos_feats // 3
        z_steps = self.num_pos_feats - x_steps - y_steps

        # Generate on CPU initially
        xyz_embed = torch.arange(self.max_pos, dtype=torch.float32)[:, None]

        def get_dim_t(steps):
            dim_t = torch.arange(steps, dtype=torch.float32)
            return self.temperature ** (2 * (dim_t // 2) / steps)

        x_dim_t = get_dim_t(x_steps)
        y_dim_t = get_dim_t(y_steps)
        z_dim_t = get_dim_t(z_steps)

        pos_x = xyz_embed / x_dim_t
        pos_y = xyz_embed / y_dim_t
        pos_z = xyz_embed / z_dim_t

        vx = torch.stack([pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()], dim=2).flatten(1)
        vy = torch.stack([pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()], dim=2).flatten(1)
        vz = torch.stack([pos_z[:, 0::2].sin(), pos_z[:, 1::2].cos()], dim=2).flatten(1)

        self.register_buffer("pos_x_vector", vx)
        self.register_buffer("pos_y_vector", vy)
        self.register_buffer("pos_z_vector", vz)

    def forward(self, coords_list: List[torch.Tensor]) -> List[torch.Tensor]:
        pos_list = []
        for coords in coords_list:
            # coords is [N, 3] (IntTensor) or [N, 4] if batch index included
            # ME decomposed_coordinates usually returns [N, 3]

            # Legacy logic: (coords[:,1:4] + origin). 
            # Modern ME 'decomposed_coordinates' removes the batch dim (col 0).
            # So we treat input as [x, y, z] directly.

            c_long = (coords + self.origin_pos).long()
            c_long = torch.clamp(c_long, 0, self.max_pos - 1)

            px = self.pos_x_vector[c_long[:, 0]]
            py = self.pos_y_vector[c_long[:, 1]]
            pz = self.pos_z_vector[c_long[:, 2]]

            pos = torch.cat([px, py, pz], dim=1)
            pos_list.append(pos)

        return pos_list

class ForceEncoder(nn.Module):
    """
    Encodes Force/Torque data using an MLP.
    Supports Nvidia TransformerEngine for optimized Linear layers.
    """
    def __init__(self, num_obs_force: int = 100, input_dim: int = 6, output_dim: int = 512):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # TransformerEngine Linear if available
        LinearLayer = te.Linear if HAS_TE else nn.Linear

        self.mlp = nn.Sequential(
            LinearLayer(input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            LinearLayer(64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            LinearLayer(128, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU()
        )
        self.position_embedding = PositionalEncoding1D(output_dim, num_obs_force)

    def forward(self, force: torch.Tensor, batch_size: int = 24) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_obs_feature = force.shape[1]

        # FP8 autocast context manager would be used here in training loop if TE is enabled
        force_feature = self.mlp(force)
        force_pos = self.position_embedding(force_feature)

        force_padding_mask = torch.zeros(
            [batch_size, num_obs_feature], 
            dtype=torch.bool, 
            device=force.device
        )

        return force_feature, force_pos, force_padding_mask


class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, :x.size(1)].expand(x.size(0), -1, -1)
