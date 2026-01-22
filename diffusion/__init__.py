"""
Diffusion Model Package for Educational Image Generation

This package implements a Denoising Diffusion Probabilistic Model (DDPM)
for generating images. The implementation is designed to be educational,
with clear documentation and straightforward architecture.

Components:
- NoiseScheduler: Manages the forward diffusion process (adding noise)
- UNet: Neural network for predicting and removing noise
- DiffusionSampler: Handles the reverse diffusion process (generating images)
"""

from .scheduler import NoiseScheduler
from .model import UNet
from .sampler import DiffusionSampler

__all__ = ['NoiseScheduler', 'UNet', 'DiffusionSampler']
