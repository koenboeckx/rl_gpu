"""
Training Script for Educational Diffusion Model

This script trains a diffusion model on image data. The training process:
1. Sample clean images from dataset
2. Add noise at random timesteps
3. Train model to predict the added noise
4. Periodically generate sample images

Educational Notes:
- Training objective: L = E[||noise - predicted_noise||^2]
- Model learns to denoise at all noise levels
- After training, can generate new images from pure noise
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid
import numpy as np
from tqdm import tqdm
import argparse
import os
from pathlib import Path

from diffusion import NoiseScheduler, UNet, DiffusionSampler


class DiffusionTrainer:
    """
    Trainer for diffusion models.

    Handles:
    - Training loop with noise prediction
    - Periodic image generation for monitoring
    - Checkpointing and logging
    - GPU optimization
    """

    def __init__(
        self,
        model: UNet,
        scheduler: NoiseScheduler,
        sampler: DiffusionSampler,
        optimizer: torch.optim.Optimizer,
        device: str = "cuda",
        checkpoint_dir: str = "checkpoints/diffusion",
        sample_dir: str = "samples/diffusion",
    ):
        """
        Initialize trainer.

        Args:
            model: U-Net model to train
            scheduler: Noise scheduler
            sampler: Sampler for generating images
            optimizer: Optimizer for training
            device: Device to train on
            checkpoint_dir: Directory for saving checkpoints
            sample_dir: Directory for saving sample images
        """
        self.model = model
        self.scheduler = scheduler
        self.sampler = sampler
        self.optimizer = optimizer
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Move model to device
        self.model.to(self.device)

        # Create directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.sample_dir = Path(sample_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)

        # Training statistics
        self.global_step = 0
        self.epoch = 0

    def train_step(self, images: torch.Tensor) -> dict:
        """
        Perform one training step.

        Training algorithm:
        1. Sample random timesteps for each image
        2. Add noise according to schedule
        3. Predict noise with model
        4. Compute loss and update weights

        Args:
            images: Batch of clean images [batch, channels, height, width]

        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        images = images.to(self.device)
        batch_size = images.shape[0]

        # Sample random timesteps for each image
        # Educational Note: Each image gets a different noise level
        timesteps = torch.randint(
            0, self.scheduler.num_timesteps,
            (batch_size,),
            device=self.device
        ).long()

        # Add noise to images
        noise = torch.randn_like(images)
        noisy_images, _ = self.scheduler.add_noise(images, timesteps, noise)

        # Predict noise
        predicted_noise = self.model(noisy_images, timesteps)

        # Compute loss (mean squared error)
        # Educational Note: Simple L2 loss works well for diffusion models
        loss = F.mse_loss(predicted_noise, noise)

        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.global_step += 1

        return {
            'loss': loss.item(),
            'step': self.global_step,
        }

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> dict:
        """
        Train for one epoch.

        Args:
            dataloader: DataLoader providing training images
            epoch: Current epoch number

        Returns:
            Dictionary with epoch statistics
        """
        self.epoch = epoch
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

        for batch in progress_bar:
            # Handle different dataset formats
            if isinstance(batch, (list, tuple)):
                images = batch[0]  # (images, labels) format
            else:
                images = batch

            # Training step
            metrics = self.train_step(images)

            # Update statistics
            total_loss += metrics['loss']
            num_batches += 1

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'avg_loss': f"{total_loss / num_batches:.4f}"
            })

        return {
            'epoch': epoch,
            'avg_loss': total_loss / num_batches,
            'num_batches': num_batches,
        }

    @torch.no_grad()
    def generate_samples(
        self,
        num_samples: int = 16,
        image_size: int = 32,
        channels: int = 3,
        save_path: str = None,
    ) -> torch.Tensor:
        """
        Generate sample images for monitoring training progress.

        Args:
            num_samples: Number of images to generate
            image_size: Size of generated images
            channels: Number of channels
            save_path: Optional path to save images

        Returns:
            Generated images
        """
        print(f"\nGenerating {num_samples} sample images...")

        # Generate images
        images = self.sampler.sample(
            batch_size=num_samples,
            image_size=image_size,
            channels=channels,
            show_progress=True,
        )

        # Normalize to [0, 1] for visualization
        images = (images + 1) / 2  # From [-1, 1] to [0, 1]
        images = torch.clamp(images, 0, 1)

        # Save if path provided
        if save_path:
            save_image(images, save_path, nrow=4, padding=2)
            print(f"Saved samples to {save_path}")

        return images

    def save_checkpoint(self, filename: str = None):
        """
        Save training checkpoint.

        Args:
            filename: Optional custom filename
        """
        if filename is None:
            filename = f"checkpoint_epoch_{self.epoch}_step_{self.global_step}.pt"

        path = self.checkpoint_dir / filename

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }

        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

        # Also save as "latest"
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)

    def load_checkpoint(self, path: str):
        """
        Load training checkpoint.

        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']

        print(f"Loaded checkpoint from {path}")
        print(f"Resuming from epoch {self.epoch}, step {self.global_step}")


def create_dataloader(dataset_name: str, batch_size: int, image_size: int) -> DataLoader:
    """
    Create dataloader for training.

    Educational Note:
    - Images are normalized to [-1, 1] range
    - Data augmentation (flip, crop) improves generalization
    - MNIST is great for quick experiments (28x28 grayscale)
    - CIFAR-10 is more challenging (32x32 RGB)

    Args:
        dataset_name: Name of dataset ("mnist", "cifar10", "fashion_mnist")
        batch_size: Batch size for training
        image_size: Size to resize images to

    Returns:
        DataLoader
    """
    # Transform: resize, to tensor, normalize to [-1, 1]
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(),  # Data augmentation
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # Normalize to [-1, 1]
    ])

    # Load dataset
    if dataset_name.lower() == "mnist":
        dataset = datasets.MNIST(
            root="./data",
            train=True,
            download=True,
            transform=transform
        )
    elif dataset_name.lower() == "fashion_mnist":
        dataset = datasets.FashionMNIST(
            root="./data",
            train=True,
            download=True,
            transform=transform
        )
    elif dataset_name.lower() == "cifar10":
        # CIFAR-10 has 3 channels, need different normalization
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        dataset = datasets.CIFAR10(
            root="./data",
            train=True,
            download=True,
            transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,  # Faster GPU transfer
    )

    return dataloader


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train diffusion model")

    # Model arguments
    parser.add_argument("--image_size", type=int, default=32, help="Image size")
    parser.add_argument("--channels", type=int, default=1, help="Number of image channels")
    parser.add_argument("--base_channels", type=int, default=64, help="Base number of channels in U-Net")

    # Training arguments
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashion_mnist", "cifar10"])
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")

    # Diffusion arguments
    parser.add_argument("--timesteps", type=int, default=1000, help="Number of diffusion timesteps")
    parser.add_argument("--schedule", type=str, default="linear", choices=["linear", "cosine"])

    # Sampling arguments
    parser.add_argument("--sample_every", type=int, default=5, help="Generate samples every N epochs")
    parser.add_argument("--num_samples", type=int, default=16, help="Number of samples to generate")

    # System arguments
    parser.add_argument("--device", type=str, default="cuda", help="Device to train on")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/diffusion")
    parser.add_argument("--sample_dir", type=str, default="samples/diffusion")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")

    args = parser.parse_args()

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Update channels based on dataset
    if args.dataset == "cifar10":
        args.channels = 3
        print("CIFAR-10 detected, using 3 channels")

    # Create dataloader
    print(f"\nLoading {args.dataset} dataset...")
    dataloader = create_dataloader(args.dataset, args.batch_size, args.image_size)
    print(f"Dataset size: {len(dataloader.dataset)}")
    print(f"Batches per epoch: {len(dataloader)}")

    # Create model
    print("\nInitializing model...")
    model = UNet(
        image_channels=args.channels,
        base_channels=args.base_channels,
        channel_multipliers=(1, 2, 4, 8),
        num_residual_blocks=2,
        time_embedding_dim=256,
        use_attention=True,
    )

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Create scheduler and sampler
    scheduler = NoiseScheduler(
        num_timesteps=args.timesteps,
        beta_start=1e-4,
        beta_end=0.02,
        schedule=args.schedule,
        device=device,
    )

    sampler = DiffusionSampler(
        model=model,
        scheduler=scheduler,
        device=device,
    )

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Create trainer
    trainer = DiffusionTrainer(
        model=model,
        scheduler=scheduler,
        sampler=sampler,
        optimizer=optimizer,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        sample_dir=args.sample_dir,
    )

    # Resume from checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(args.resume)
        start_epoch = trainer.epoch + 1
    else:
        start_epoch = 0

    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    print("=" * 70)

    for epoch in range(start_epoch, args.epochs):
        # Train for one epoch
        metrics = trainer.train_epoch(dataloader, epoch)

        # Print summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Average Loss: {metrics['avg_loss']:.4f}")
        print(f"  Total Steps: {trainer.global_step}")

        # Generate samples
        if (epoch + 1) % args.sample_every == 0:
            sample_path = trainer.sample_dir / f"epoch_{epoch}.png"
            trainer.generate_samples(
                num_samples=args.num_samples,
                image_size=args.image_size,
                channels=args.channels,
                save_path=sample_path,
            )

        # Save checkpoint
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            trainer.save_checkpoint()

        print("=" * 70)

    print("\nTraining complete!")
    print(f"Checkpoints saved to: {trainer.checkpoint_dir}")
    print(f"Sample images saved to: {trainer.sample_dir}")


if __name__ == "__main__":
    main()
