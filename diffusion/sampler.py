"""
Sampling Algorithms for Diffusion Models

This module implements the reverse diffusion process for generating images.
Starting from pure noise, we iteratively denoise to create new images.
"""

import torch
import torch.nn as nn
from typing import Optional, Callable
from tqdm import tqdm

from .scheduler import NoiseScheduler
from .model import UNet


class DiffusionSampler:
    """
    Handles the reverse diffusion process (sampling/generation).

    The reverse process starts with pure noise and gradually denoises
    it to create a clean image. At each step:

    1. Use the model to predict the noise
    2. Remove predicted noise
    3. Add a small amount of random noise (except at final step)

    Educational Notes:
    - This is the "p" distribution in DDPM papers
    - Each step moves from x_t to x_{t-1}
    - The process is stochastic (random) due to added noise
    """

    def __init__(
        self,
        model: UNet,
        scheduler: NoiseScheduler,
        device: str = "cuda"
    ):
        """
        Initialize the sampler.

        Args:
            model: Trained U-Net model for noise prediction
            scheduler: Noise scheduler with pre-computed values
            device: Device to run sampling on
        """
        self.model = model
        self.scheduler = scheduler
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode

    @torch.no_grad()
    def sample(
        self,
        batch_size: int = 4,
        image_size: int = 32,
        channels: int = 3,
        num_inference_steps: Optional[int] = None,
        show_progress: bool = True,
        return_all_steps: bool = False,
    ) -> torch.Tensor:
        """
        Generate images using DDPM sampling.

        This implements the reverse diffusion process:
        - Start with x_T ~ N(0, I) (pure noise)
        - For t = T-1 to 0:
            - Predict noise using model
            - Compute mean and variance
            - Sample x_t from N(mean, variance)

        Args:
            batch_size: Number of images to generate
            image_size: Height/width of generated images
            channels: Number of image channels (3 for RGB)
            num_inference_steps: Number of denoising steps (default: all timesteps)
            show_progress: Whether to show progress bar
            return_all_steps: If True, return all intermediate images

        Returns:
            Generated images [batch_size, channels, image_size, image_size]
            If return_all_steps=True, returns list of all intermediate images
        """
        if num_inference_steps is None:
            num_inference_steps = self.scheduler.num_timesteps

        # Start with pure noise
        x = torch.randn(
            batch_size, channels, image_size, image_size,
            device=self.device
        )

        # Store all steps if requested
        all_images = [x.cpu()] if return_all_steps else None

        # Reverse diffusion loop
        timesteps = range(self.scheduler.num_timesteps - 1, -1, -1)
        if show_progress:
            timesteps = tqdm(timesteps, desc="Sampling")

        for t in timesteps:
            # Create batch of timesteps
            t_batch = torch.full(
                (batch_size,), t,
                device=self.device,
                dtype=torch.long
            )

            # Perform one denoising step
            x = self._denoise_step(x, t_batch, t)

            if return_all_steps:
                all_images.append(x.cpu())

        if return_all_steps:
            return all_images
        else:
            return x

    def _denoise_step(
        self,
        x_t: torch.Tensor,
        t_batch: torch.Tensor,
        t: int
    ) -> torch.Tensor:
        """
        Perform one denoising step: x_t -> x_{t-1}

        Mathematical formulation:
        1. Predict noise: epsilon_theta(x_t, t)
        2. Compute mean: mu = (x_t - beta_t / sqrt(1-alpha_bar_t) * epsilon) / sqrt(alpha_t)
        3. Sample: x_{t-1} ~ N(mu, sigma^2 * I)

        Args:
            x_t: Current noisy image [batch, channels, height, width]
            t_batch: Timestep batch [batch]
            t: Scalar timestep value

        Returns:
            Denoised image x_{t-1}
        """
        # Predict noise using the model
        predicted_noise = self.model(x_t, t_batch)

        # Get pre-computed coefficients
        alpha = self.scheduler.alphas[t]
        alpha_cumprod = self.scheduler.alphas_cumprod[t]
        beta = self.scheduler.betas[t]

        # Compute mean of x_{t-1}
        # Formula: (x_t - (beta / sqrt(1 - alpha_bar)) * noise) / sqrt(alpha)
        coef1 = 1.0 / torch.sqrt(alpha)
        coef2 = beta / torch.sqrt(1.0 - alpha_cumprod)
        mean = coef1 * (x_t - coef2 * predicted_noise)

        # Add noise (except at the final step)
        if t > 0:
            # Variance for this step
            variance = self.scheduler.posterior_variance[t]
            noise = torch.randn_like(x_t)
            x_prev = mean + torch.sqrt(variance) * noise
        else:
            # Final step: no noise added
            x_prev = mean

        return x_prev

    @torch.no_grad()
    def sample_ddim(
        self,
        batch_size: int = 4,
        image_size: int = 32,
        channels: int = 3,
        num_inference_steps: int = 50,
        eta: float = 0.0,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """
        Generate images using DDIM (Denoising Diffusion Implicit Models) sampling.

        DDIM is a deterministic (when eta=0) sampling method that can generate
        images with fewer steps than DDPM.

        Educational Note:
        - eta=0: Fully deterministic, faster sampling
        - eta=1: Equivalent to DDPM (stochastic)
        - DDIM can use 50 steps instead of 1000 for similar quality

        Args:
            batch_size: Number of images to generate
            image_size: Height/width of generated images
            channels: Number of image channels
            num_inference_steps: Number of denoising steps (can be much less than training steps)
            eta: Controls stochasticity (0=deterministic, 1=stochastic like DDPM)
            show_progress: Whether to show progress bar

        Returns:
            Generated images [batch_size, channels, image_size, image_size]
        """
        # Start with pure noise
        x = torch.randn(
            batch_size, channels, image_size, image_size,
            device=self.device
        )

        # Create timestep schedule (subset of training timesteps)
        step_size = self.scheduler.num_timesteps // num_inference_steps
        timesteps = list(range(0, self.scheduler.num_timesteps, step_size))
        timesteps = list(reversed(timesteps))

        if show_progress:
            timesteps = tqdm(timesteps, desc="DDIM Sampling")

        # DDIM reverse process
        for i, t in enumerate(timesteps):
            # Current and previous timesteps
            t_batch = torch.full(
                (batch_size,), t,
                device=self.device,
                dtype=torch.long
            )

            # Predict noise
            predicted_noise = self.model(x, t_batch)

            # Get alpha values
            alpha_cumprod = self.scheduler.alphas_cumprod[t]
            if i < len(timesteps) - 1:
                alpha_cumprod_prev = self.scheduler.alphas_cumprod[timesteps[i + 1]]
            else:
                alpha_cumprod_prev = torch.tensor(1.0, device=self.device)

            # Predict x_0 from x_t and predicted noise
            # Formula: x_0 = (x_t - sqrt(1 - alpha_bar_t) * noise) / sqrt(alpha_bar_t)
            pred_x0 = (x - torch.sqrt(1 - alpha_cumprod) * predicted_noise) / torch.sqrt(alpha_cumprod)
            pred_x0 = torch.clamp(pred_x0, -1, 1)  # Clip for stability

            # Compute direction pointing to x_t
            dir_xt = torch.sqrt(1 - alpha_cumprod_prev - eta ** 2 * self.scheduler.posterior_variance[t]) * predicted_noise

            # Compute x_{t-1}
            x_prev = torch.sqrt(alpha_cumprod_prev) * pred_x0 + dir_xt

            # Add noise if eta > 0
            if eta > 0 and t > 0:
                noise = torch.randn_like(x)
                variance = eta * torch.sqrt(self.scheduler.posterior_variance[t])
                x_prev = x_prev + variance * noise

            x = x_prev

        return x

    @torch.no_grad()
    def interpolate(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        num_steps: int = 5,
        t: int = 500,
    ) -> torch.Tensor:
        """
        Interpolate between two images in latent space.

        Process:
        1. Add noise to both images to timestep t
        2. Interpolate in noisy space
        3. Denoise interpolated images

        Educational Note:
        - Demonstrates that diffusion models learn a meaningful latent space
        - Interpolations are often smooth and semantically meaningful

        Args:
            image1: First image [1 or batch, channels, height, width]
            image2: Second image [1 or batch, channels, height, width]
            num_steps: Number of interpolation steps
            t: Timestep to add noise to (higher = more blending)

        Returns:
            Interpolated images [num_steps, channels, height, width]
        """
        image1 = image1.to(self.device)
        image2 = image2.to(self.device)

        # Add noise to both images
        t_batch = torch.tensor([t], device=self.device)
        noisy_img1, _ = self.scheduler.add_noise(image1, t_batch)
        noisy_img2, _ = self.scheduler.add_noise(image2, t_batch)

        # Interpolate in noisy space
        alphas = torch.linspace(0, 1, num_steps, device=self.device)
        interpolated_noisy = []

        for alpha in alphas:
            interpolated = (1 - alpha) * noisy_img1 + alpha * noisy_img2
            interpolated_noisy.append(interpolated)

        interpolated_noisy = torch.cat(interpolated_noisy, dim=0)

        # Denoise all interpolations
        for timestep in range(t, -1, -1):
            t_batch = torch.full(
                (num_steps,), timestep,
                device=self.device,
                dtype=torch.long
            )
            interpolated_noisy = self._denoise_step(
                interpolated_noisy,
                t_batch,
                timestep
            )

        return interpolated_noisy
