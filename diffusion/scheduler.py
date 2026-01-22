"""
Noise Scheduler for Diffusion Models

This module implements the noise scheduling for the forward diffusion process.
The forward process gradually adds Gaussian noise to images over T timesteps.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


class NoiseScheduler:
    """
    Manages the noise schedule for diffusion models.

    The forward diffusion process gradually adds noise to data:
    q(x_t | x_0) = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

    where epsilon ~ N(0, I) is Gaussian noise.

    Educational Notes:
    - alpha_t: Determines how much of the original signal to keep at step t
    - beta_t: Variance of noise added at step t
    - alpha_bar_t: Cumulative product of alphas (controls signal-to-noise ratio)
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "linear",
        device: str = "cuda"
    ):
        """
        Initialize the noise scheduler.

        Args:
            num_timesteps: Total diffusion steps (typical: 1000)
            beta_start: Starting noise variance (typical: 1e-4)
            beta_end: Ending noise variance (typical: 0.02)
            schedule: Type of schedule ("linear" or "cosine")
            device: Device to store tensors on
        """
        self.num_timesteps = num_timesteps
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Generate beta schedule
        if schedule == "linear":
            self.betas = torch.linspace(
                beta_start, beta_end, num_timesteps, device=self.device
            )
        elif schedule == "cosine":
            self.betas = self._cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        # Pre-compute useful values for the forward process
        # alpha_t = 1 - beta_t
        self.alphas = 1.0 - self.betas

        # alpha_bar_t = product of all alphas up to t
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # For the previous timestep
        self.alphas_cumprod_prev = torch.cat([
            torch.tensor([1.0], device=self.device),
            self.alphas_cumprod[:-1]
        ])

        # Pre-compute values for the reverse process (denoising)
        # sqrt(alpha_bar_t)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)

        # sqrt(1 - alpha_bar_t)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # 1 / sqrt(alpha_t)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # Variance for the reverse process
        # posterior_variance = (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t) * beta_t
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

        # Clipping for numerical stability (log requires positive values)
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )

    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """
        Cosine schedule as proposed in "Improved Denoising Diffusion Probabilistic Models".
        Provides better distribution of noise across timesteps.

        Args:
            timesteps: Number of diffusion steps
            s: Small offset to prevent beta from being too small near 0

        Returns:
            Beta schedule tensor
        """
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, device=self.device)
        alphas_cumprod = torch.cos(((t / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def add_noise(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion: Add noise to clean images.

        Implements: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

        This is the "q" distribution in DDPM papers.

        Args:
            x_0: Clean images [batch_size, channels, height, width]
            t: Timesteps [batch_size], values in [0, num_timesteps)
            noise: Optional pre-generated noise (for reproducibility)

        Returns:
            Tuple of (noisy_images, noise_used)

        Educational Note:
        - At t=0: x_t ≈ x_0 (mostly signal)
        - At t=T: x_t ≈ noise (mostly noise)
        - The coefficients ensure we can sample x_t directly without iterating
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        # Get coefficients for this timestep
        # Shape: [batch_size, 1, 1, 1] for broadcasting
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)

        # Add noise according to schedule
        noisy_x = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise

        return noisy_x, noise

    def get_variance(self, t: int) -> torch.Tensor:
        """Get the variance for timestep t."""
        return self.posterior_variance[t]

    def get_coefficients(self, t: torch.Tensor) -> dict:
        """
        Get all relevant coefficients for timestep t.
        Useful for the reverse process.

        Returns:
            Dictionary with pre-computed values for denoising
        """
        return {
            'alpha': self.alphas[t],
            'alpha_cumprod': self.alphas_cumprod[t],
            'alpha_cumprod_prev': self.alphas_cumprod_prev[t],
            'beta': self.betas[t],
            'sqrt_alpha_cumprod': self.sqrt_alphas_cumprod[t],
            'sqrt_one_minus_alpha_cumprod': self.sqrt_one_minus_alphas_cumprod[t],
            'sqrt_recip_alpha': self.sqrt_recip_alphas[t],
            'posterior_variance': self.posterior_variance[t],
            'posterior_log_variance_clipped': self.posterior_log_variance_clipped[t],
        }
