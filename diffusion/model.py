"""
U-Net Architecture for Diffusion Models

This module implements a U-Net neural network for predicting noise in images.
The U-Net has an encoder-decoder structure with skip connections, making it
ideal for image-to-image tasks like denoising.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class SinusoidalPositionEmbedding(nn.Module):
    """
    Sinusoidal position embedding for timestep encoding.

    Converts discrete timesteps into continuous representations using
    sine and cosine functions at different frequencies.

    Educational Note:
    - Similar to positional encoding in Transformers
    - Allows the model to understand "how noisy" the input is
    - Each timestep gets a unique, smooth encoding
    """

    def __init__(self, dim: int):
        """
        Args:
            dim: Dimension of the embedding (should be even)
        """
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Create sinusoidal embeddings for timesteps.

        Args:
            timesteps: Tensor of shape [batch_size]

        Returns:
            Embeddings of shape [batch_size, dim]
        """
        device = timesteps.device
        half_dim = self.dim // 2

        # Create logarithmically spaced frequencies
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)

        # Compute sine and cosine embeddings
        embeddings = timesteps[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)

        return embeddings


class ResidualBlock(nn.Module):
    """
    Residual block with timestep conditioning.

    Structure:
    - GroupNorm + Activation + Conv
    - Timestep embedding injection
    - GroupNorm + Activation + Conv
    - Residual connection

    Educational Note:
    - Residual connections help gradients flow during training
    - Timestep embedding tells the model what noise level to expect
    - GroupNorm normalizes features for stable training
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embedding_dim: int,
        num_groups: int = 8
    ):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            time_embedding_dim: Dimension of timestep embedding
            num_groups: Number of groups for GroupNorm
        """
        super().__init__()

        # First convolution path
        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Timestep embedding projection
        self.time_mlp = nn.Linear(time_embedding_dim, out_channels)

        # Second convolution path
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Residual connection (adjust channels if needed)
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with timestep conditioning.

        Args:
            x: Input tensor [batch, in_channels, height, width]
            time_embedding: Timestep embedding [batch, time_embedding_dim]

        Returns:
            Output tensor [batch, out_channels, height, width]
        """
        # Store input for residual connection
        residual = self.residual_conv(x)

        # First conv block
        h = self.norm1(x)
        h = F.silu(h)  # Swish activation
        h = self.conv1(h)

        # Add timestep embedding
        # Reshape: [batch, channels, 1, 1] for broadcasting
        time_emb = self.time_mlp(time_embedding)
        time_emb = time_emb[:, :, None, None]
        h = h + time_emb

        # Second conv block
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)

        # Add residual connection
        return h + residual


class AttentionBlock(nn.Module):
    """
    Self-attention block for capturing long-range dependencies.

    Educational Note:
    - Attention allows the model to look at the entire image
    - Useful for maintaining global coherence in generated images
    - Typically used at lower resolutions to save computation
    """

    def __init__(self, channels: int, num_groups: int = 8):
        """
        Args:
            channels: Number of channels
            num_groups: Number of groups for GroupNorm
        """
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply self-attention.

        Args:
            x: Input tensor [batch, channels, height, width]

        Returns:
            Output tensor (same shape as input)
        """
        batch, channels, height, width = x.shape
        residual = x

        # Normalize and compute Q, K, V
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape for attention: [batch, channels, height*width]
        q = q.view(batch, channels, -1)
        k = k.view(batch, channels, -1)
        v = v.view(batch, channels, -1)

        # Compute attention scores
        # Scale by sqrt(channels) for numerical stability
        scale = channels ** -0.5
        attn = torch.softmax(torch.bmm(q.transpose(1, 2), k) * scale, dim=-1)

        # Apply attention to values
        h = torch.bmm(v, attn.transpose(1, 2))
        h = h.view(batch, channels, height, width)

        # Project and add residual
        h = self.proj(h)
        return h + residual


class UNet(nn.Module):
    """
    U-Net architecture for diffusion models.

    Structure:
    - Encoder: Downsampling path with residual blocks
    - Bottleneck: Lowest resolution with attention
    - Decoder: Upsampling path with skip connections

    Educational Note:
    - The U-shape gives the architecture its name
    - Skip connections preserve fine details from encoder
    - Timestep conditioning at every layer
    """

    def __init__(
        self,
        image_channels: int = 3,
        base_channels: int = 64,
        channel_multipliers: tuple = (1, 2, 4, 8),
        num_residual_blocks: int = 2,
        time_embedding_dim: int = 256,
        use_attention: bool = True,
    ):
        """
        Initialize U-Net.

        Args:
            image_channels: Number of input/output channels (3 for RGB)
            base_channels: Base number of channels (scaled by multipliers)
            channel_multipliers: Channel multipliers for each resolution level
            num_residual_blocks: Number of residual blocks per level
            time_embedding_dim: Dimension of timestep embeddings
            use_attention: Whether to use attention at bottleneck
        """
        super().__init__()

        self.image_channels = image_channels
        self.time_embedding_dim = time_embedding_dim

        # Timestep embedding
        self.time_embedding = SinusoidalPositionEmbedding(time_embedding_dim // 2)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_dim // 2, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )

        # Initial convolution
        self.initial_conv = nn.Conv2d(image_channels, base_channels, kernel_size=3, padding=1)

        # Encoder (downsampling)
        self.encoder_blocks = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()

        channels = [base_channels]  # Track channels at each level
        current_channels = base_channels

        for i, mult in enumerate(channel_multipliers):
            out_channels = base_channels * mult

            # Add residual blocks at this resolution
            for _ in range(num_residual_blocks):
                block = ResidualBlock(
                    current_channels,
                    out_channels,
                    time_embedding_dim
                )
                self.encoder_blocks.append(block)
                current_channels = out_channels
                channels.append(current_channels)

            # Downsample (except at the last level)
            if i < len(channel_multipliers) - 1:
                downsample = nn.Conv2d(current_channels, current_channels, kernel_size=3, stride=2, padding=1)
                self.downsample_blocks.append(downsample)
                channels.append(current_channels)
            else:
                self.downsample_blocks.append(nn.Identity())

        # Bottleneck
        self.bottleneck_blocks = nn.ModuleList([
            ResidualBlock(current_channels, current_channels, time_embedding_dim),
            AttentionBlock(current_channels) if use_attention else nn.Identity(),
            ResidualBlock(current_channels, current_channels, time_embedding_dim),
        ])

        # Decoder (upsampling)
        self.decoder_blocks = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()

        for i, mult in enumerate(reversed(channel_multipliers)):
            out_channels = base_channels * mult

            # Add residual blocks at this resolution
            for j in range(num_residual_blocks + 1):  # +1 for skip connection
                # Skip connection doubles input channels
                in_channels = current_channels + channels.pop()
                block = ResidualBlock(
                    in_channels,
                    out_channels,
                    time_embedding_dim
                )
                self.decoder_blocks.append(block)
                current_channels = out_channels

            # Upsample (except at the last level)
            if i < len(channel_multipliers) - 1:
                upsample = nn.ConvTranspose2d(
                    current_channels, current_channels,
                    kernel_size=4, stride=2, padding=1
                )
                self.upsample_blocks.append(upsample)
            else:
                self.upsample_blocks.append(nn.Identity())

        # Final output convolution
        self.final_norm = nn.GroupNorm(8, current_channels)
        self.final_conv = nn.Conv2d(current_channels, image_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Predict noise in the input image.

        Args:
            x: Noisy images [batch, channels, height, width]
            timesteps: Timestep for each image [batch]

        Returns:
            Predicted noise [batch, channels, height, width]

        Educational Note:
        - Input: Noisy image at timestep t
        - Output: Predicted noise to remove
        - Training: Minimize ||predicted_noise - actual_noise||^2
        """
        # Create timestep embeddings
        time_emb = self.time_embedding(timesteps)
        time_emb = self.time_mlp(time_emb)

        # Initial convolution
        h = self.initial_conv(x)

        # Store skip connections
        skip_connections = [h]

        # Encoder
        encoder_idx = 0
        for i, downsample in enumerate(self.downsample_blocks):
            # Apply residual blocks
            for _ in range(2):  # num_residual_blocks
                h = self.encoder_blocks[encoder_idx](h, time_emb)
                skip_connections.append(h)
                encoder_idx += 1

            # Downsample
            h = downsample(h)
            if not isinstance(downsample, nn.Identity):
                skip_connections.append(h)

        # Bottleneck
        for block in self.bottleneck_blocks:
            if isinstance(block, ResidualBlock):
                h = block(h, time_emb)
            else:
                h = block(h)

        # Decoder
        decoder_idx = 0
        upsample_idx = 0

        for i in range(len(self.channel_multipliers)):
            # Apply residual blocks with skip connections
            for _ in range(3):  # num_residual_blocks + 1
                # Concatenate skip connection
                skip = skip_connections.pop()
                h = torch.cat([h, skip], dim=1)
                h = self.decoder_blocks[decoder_idx](h, time_emb)
                decoder_idx += 1

            # Upsample
            if upsample_idx < len(self.upsample_blocks):
                h = self.upsample_blocks[upsample_idx](h)
                upsample_idx += 1

        # Final output
        h = self.final_norm(h)
        h = F.silu(h)
        h = self.final_conv(h)

        return h

    @property
    def channel_multipliers(self):
        """Get channel multipliers (for decoder iteration)."""
        return (1, 2, 4, 8)  # Default, should match __init__
