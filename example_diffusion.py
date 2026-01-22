"""
Example Script for Diffusion Model Image Generation

This script demonstrates how to use a trained diffusion model to:
1. Generate new images from random noise
2. Generate images with DDIM (faster sampling)
3. Visualize the denoising process step-by-step

Educational purpose: Shows how to use the diffusion model for inference.
"""

import torch
from torchvision.utils import save_image, make_grid
import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path

from diffusion import NoiseScheduler, UNet, DiffusionSampler


def load_model(checkpoint_path: str, device: str = "cuda") -> tuple:
    """
    Load a trained diffusion model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on

    Returns:
        Tuple of (model, scheduler, sampler)
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Create model
    # Note: These parameters should match your training configuration
    model = UNet(
        image_channels=1,  # Change to 3 for RGB (CIFAR-10)
        base_channels=64,
        channel_multipliers=(1, 2, 4, 8),
        num_residual_blocks=2,
        time_embedding_dim=256,
        use_attention=True,
    )

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Model loaded (trained for {checkpoint['epoch']} epochs)")

    # Create scheduler and sampler
    scheduler = NoiseScheduler(
        num_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        schedule="linear",
        device=device,
    )

    sampler = DiffusionSampler(
        model=model,
        scheduler=scheduler,
        device=device,
    )

    return model, scheduler, sampler


def generate_images(
    sampler: DiffusionSampler,
    num_images: int = 16,
    image_size: int = 32,
    channels: int = 1,
    save_path: str = "generated_images.png",
    use_ddim: bool = False,
    ddim_steps: int = 50,
):
    """
    Generate images using the diffusion model.

    Args:
        sampler: DiffusionSampler instance
        num_images: Number of images to generate
        image_size: Size of images
        channels: Number of channels
        save_path: Path to save generated images
        use_ddim: Whether to use DDIM sampling
        ddim_steps: Number of DDIM steps (if use_ddim=True)
    """
    print(f"\nGenerating {num_images} images...")

    with torch.no_grad():
        if use_ddim:
            print(f"Using DDIM with {ddim_steps} steps (faster)")
            images = sampler.sample_ddim(
                batch_size=num_images,
                image_size=image_size,
                channels=channels,
                num_inference_steps=ddim_steps,
                eta=0.0,  # Deterministic
                show_progress=True,
            )
        else:
            print("Using DDPM (standard sampling)")
            images = sampler.sample(
                batch_size=num_images,
                image_size=image_size,
                channels=channels,
                show_progress=True,
            )

    # Normalize to [0, 1] for visualization
    images = (images + 1) / 2
    images = torch.clamp(images, 0, 1)

    # Save images
    save_image(images, save_path, nrow=4, padding=2)
    print(f"Saved generated images to {save_path}")

    return images


def visualize_denoising_process(
    sampler: DiffusionSampler,
    image_size: int = 32,
    channels: int = 1,
    save_path: str = "denoising_process.png",
):
    """
    Visualize the step-by-step denoising process.

    This shows how pure noise gradually becomes a coherent image.

    Args:
        sampler: DiffusionSampler instance
        image_size: Size of images
        channels: Number of channels
        save_path: Path to save visualization
    """
    print("\nVisualizing denoising process...")

    # Generate with all intermediate steps
    all_steps = sampler.sample(
        batch_size=1,
        image_size=image_size,
        channels=channels,
        show_progress=True,
        return_all_steps=True,
    )

    # Select steps to visualize (show 16 evenly spaced steps)
    num_vis_steps = 16
    total_steps = len(all_steps)
    step_indices = np.linspace(0, total_steps - 1, num_vis_steps, dtype=int)

    selected_steps = [all_steps[i] for i in step_indices]
    selected_steps = torch.cat(selected_steps, dim=0)

    # Normalize to [0, 1]
    selected_steps = (selected_steps + 1) / 2
    selected_steps = torch.clamp(selected_steps, 0, 1)

    # Save visualization
    save_image(selected_steps, save_path, nrow=8, padding=2)
    print(f"Saved denoising process to {save_path}")

    return selected_steps


def compare_sampling_methods(
    sampler: DiffusionSampler,
    image_size: int = 32,
    channels: int = 1,
    save_path: str = "sampling_comparison.png",
):
    """
    Compare DDPM and DDIM sampling methods.

    Educational Note:
    - DDPM: Full 1000-step sampling (slow but high quality)
    - DDIM-50: 50 steps (much faster, similar quality)
    - DDIM-20: 20 steps (very fast, slightly lower quality)

    Args:
        sampler: DiffusionSampler instance
        image_size: Size of images
        channels: Number of channels
        save_path: Path to save comparison
    """
    print("\nComparing sampling methods...")

    num_images = 4
    all_images = []

    # DDPM (1000 steps)
    print("\n1. DDPM (1000 steps):")
    ddpm_images = sampler.sample(
        batch_size=num_images,
        image_size=image_size,
        channels=channels,
        show_progress=True,
    )
    all_images.append(ddpm_images)

    # DDIM with 50 steps
    print("\n2. DDIM (50 steps):")
    ddim_50_images = sampler.sample_ddim(
        batch_size=num_images,
        image_size=image_size,
        channels=channels,
        num_inference_steps=50,
        eta=0.0,
        show_progress=True,
    )
    all_images.append(ddim_50_images)

    # DDIM with 20 steps
    print("\n3. DDIM (20 steps):")
    ddim_20_images = sampler.sample_ddim(
        batch_size=num_images,
        image_size=image_size,
        channels=channels,
        num_inference_steps=20,
        eta=0.0,
        show_progress=True,
    )
    all_images.append(ddim_20_images)

    # Combine all images
    all_images = torch.cat(all_images, dim=0)

    # Normalize to [0, 1]
    all_images = (all_images + 1) / 2
    all_images = torch.clamp(all_images, 0, 1)

    # Save comparison
    save_image(all_images, save_path, nrow=num_images, padding=2)
    print(f"Saved sampling comparison to {save_path}")

    return all_images


def main():
    """Main function for example script."""
    parser = argparse.ArgumentParser(description="Generate images with diffusion model")

    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--output_dir", type=str, default="examples", help="Directory to save outputs")
    parser.add_argument("--num_images", type=int, default=16, help="Number of images to generate")
    parser.add_argument("--image_size", type=int, default=32, help="Image size")
    parser.add_argument("--channels", type=int, default=1, help="Number of channels")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")

    # Sampling options
    parser.add_argument("--ddim", action="store_true", help="Use DDIM sampling")
    parser.add_argument("--ddim_steps", type=int, default=50, help="Number of DDIM steps")

    # Visualization options
    parser.add_argument("--show_process", action="store_true", help="Visualize denoising process")
    parser.add_argument("--compare_samplers", action="store_true", help="Compare sampling methods")

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model, scheduler, sampler = load_model(args.checkpoint, args.device)

    # Generate images
    if not args.show_process and not args.compare_samplers:
        generate_images(
            sampler=sampler,
            num_images=args.num_images,
            image_size=args.image_size,
            channels=args.channels,
            save_path=output_dir / "generated_images.png",
            use_ddim=args.ddim,
            ddim_steps=args.ddim_steps,
        )

    # Visualize denoising process
    if args.show_process:
        visualize_denoising_process(
            sampler=sampler,
            image_size=args.image_size,
            channels=args.channels,
            save_path=output_dir / "denoising_process.png",
        )

    # Compare sampling methods
    if args.compare_samplers:
        compare_sampling_methods(
            sampler=sampler,
            image_size=args.image_size,
            channels=args.channels,
            save_path=output_dir / "sampling_comparison.png",
        )

    print("\n" + "=" * 70)
    print("Generation complete!")
    print(f"All outputs saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
