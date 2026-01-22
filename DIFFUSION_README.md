# Educational Diffusion Model for Image Generation

An educational implementation of Denoising Diffusion Probabilistic Models (DDPM) for generating images. This implementation is designed to be clear, well-documented, and easy to understand for learning purposes.

## What is a Diffusion Model?

Diffusion models are a class of generative models that learn to create images by reversing a gradual noising process. Think of it like watching a video of ink dispersing in water, then learning to play it backwards to recover the original drop of ink.

### The Two Processes

1. **Forward Process (Diffusion)**: Gradually add noise to images until they become pure random noise
   - Image → Slightly noisy → Very noisy → Pure noise
   - This process is fixed (we don't learn it)

2. **Reverse Process (Denoising)**: Learn to remove noise step-by-step
   - Pure noise → Less noisy → Clearer → Clean image
   - This is what we train the neural network to do

## Architecture Overview

### Components

```
diffusion/
├── __init__.py          # Package exports
├── scheduler.py         # NoiseScheduler - manages noise levels
├── model.py            # UNet - neural network for denoising
└── sampler.py          # DiffusionSampler - generates images
```

### 1. NoiseScheduler (`scheduler.py`)

Manages the forward diffusion process:
- **Beta schedule**: Controls how much noise to add at each step
- **Alpha values**: Pre-computed coefficients for efficiency
- **add_noise()**: Add noise to clean images at any timestep

**Educational Note**: The scheduler implements the mathematical formulation:
```
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
```

### 2. U-Net Model (`model.py`)

Neural network that predicts noise in images:

**Architecture**:
- **Encoder**: Downsamples images while increasing channels
- **Bottleneck**: Lowest resolution with self-attention
- **Decoder**: Upsamples with skip connections from encoder
- **Timestep Embedding**: Tells the model how noisy the input is

**Key Features**:
- Residual blocks for stable gradient flow
- Self-attention for global coherence
- Sinusoidal position embeddings for timesteps
- GroupNorm for stable training

### 3. DiffusionSampler (`sampler.py`)

Generates images using the trained model:

**Sampling Methods**:

1. **DDPM (standard)**: Full 1000-step denoising
   - High quality, slower
   - Stochastic (random) process

2. **DDIM (fast)**: Reduced steps (e.g., 50 steps)
   - Similar quality, much faster
   - Can be deterministic

## Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Training

Train on MNIST (grayscale, 28x28):
```bash
python train_diffusion.py \
    --dataset mnist \
    --image_size 32 \
    --channels 1 \
    --batch_size 128 \
    --epochs 50 \
    --lr 1e-4
```

Train on CIFAR-10 (RGB, 32x32):
```bash
python train_diffusion.py \
    --dataset cifar10 \
    --image_size 32 \
    --channels 3 \
    --batch_size 128 \
    --epochs 100 \
    --lr 1e-4
```

**Training Parameters Explained**:
- `--timesteps`: Number of diffusion steps (default: 1000)
- `--schedule`: Noise schedule type ("linear" or "cosine")
- `--base_channels`: U-Net base channels (default: 64)
- `--sample_every`: Generate samples every N epochs (default: 5)

### Generating Images

Basic generation:
```bash
python example_diffusion.py \
    --checkpoint checkpoints/diffusion/latest.pt \
    --num_images 16
```

Fast generation with DDIM:
```bash
python example_diffusion.py \
    --checkpoint checkpoints/diffusion/latest.pt \
    --num_images 16 \
    --ddim \
    --ddim_steps 50
```

Visualize the denoising process:
```bash
python example_diffusion.py \
    --checkpoint checkpoints/diffusion/latest.pt \
    --show_process
```

Compare sampling methods:
```bash
python example_diffusion.py \
    --checkpoint checkpoints/diffusion/latest.pt \
    --compare_samplers
```

## Understanding the Code

### Training Loop

```python
# 1. Sample random timesteps
timesteps = torch.randint(0, num_timesteps, (batch_size,))

# 2. Add noise to clean images
noise = torch.randn_like(images)
noisy_images = scheduler.add_noise(images, timesteps, noise)

# 3. Predict noise with model
predicted_noise = model(noisy_images, timesteps)

# 4. Compute loss and update
loss = F.mse_loss(predicted_noise, noise)
loss.backward()
optimizer.step()
```

**Key Insight**: The model learns to predict noise at ALL noise levels simultaneously. Each training batch has images at different timesteps.

### Sampling Loop

```python
# Start with pure noise
x = torch.randn(batch_size, channels, height, width)

# Gradually denoise
for t in range(num_timesteps-1, -1, -1):
    # Predict noise
    predicted_noise = model(x, t)

    # Remove noise
    x = denoise_step(x, predicted_noise, t)
```

**Key Insight**: We reverse the diffusion process step-by-step, going from noise to image.

## Mathematical Background (Simplified)

### Forward Process
At each timestep t, add Gaussian noise:
```
q(x_t | x_{t-1}) = N(x_t; sqrt(1-β_t) * x_{t-1}, β_t * I)
```

With the reparameterization trick, we can jump to any timestep:
```
x_t = sqrt(α̅_t) * x_0 + sqrt(1-α̅_t) * ε
```
where ε ~ N(0, I) and α̅_t = ∏(1-β_i) for i=1 to t

### Reverse Process
Learn to denoise:
```
p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
```

The neural network predicts the noise, and we compute the mean:
```
μ_θ(x_t, t) = (x_t - (β_t / sqrt(1-α̅_t)) * ε_θ(x_t, t)) / sqrt(α_t)
```

### Training Objective
Simple mean squared error:
```
L = E[||ε - ε_θ(x_t, t)||²]
```

## Model Parameters

### Small Model (Fast training, lower quality)
- `base_channels=32`
- `channel_multipliers=(1, 2, 4)`
- Parameters: ~3M
- Good for: Quick experiments, MNIST

### Medium Model (Default)
- `base_channels=64`
- `channel_multipliers=(1, 2, 4, 8)`
- Parameters: ~35M
- Good for: General use, CIFAR-10

### Large Model (High quality, slow training)
- `base_channels=128`
- `channel_multipliers=(1, 2, 4, 8)`
- Parameters: ~140M
- Good for: High-resolution images, best quality

## Expected Results

### MNIST (after 20 epochs)
- Clear digit generation
- Good diversity
- Training time: ~15 min on GPU

### CIFAR-10 (after 50 epochs)
- Recognizable objects
- Some blurriness
- Training time: ~2 hours on GPU

### CIFAR-10 (after 200 epochs)
- High-quality images
- Good details and diversity
- Training time: ~8 hours on GPU

## Tips for Better Results

1. **Training Time**: Diffusion models need many epochs (50-200+)
2. **Batch Size**: Larger is better (128-256) for stability
3. **Learning Rate**: 1e-4 to 2e-4 works well
4. **EMA Weights**: For production, use exponential moving average of weights
5. **Schedule**: Cosine schedule often works better than linear
6. **Attention**: Add attention at multiple resolutions for better quality

## Advanced Usage

### Custom Datasets

```python
from torch.utils.data import Dataset, DataLoader

class CustomDataset(Dataset):
    def __init__(self):
        # Load your images
        pass

    def __getitem__(self, idx):
        # Return normalized image in [-1, 1]
        return image

# Create dataloader
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

# Train as usual
trainer.train_epoch(dataloader, epoch)
```

### Conditional Generation

To add class conditioning or text conditioning, modify the U-Net:
1. Add embedding for condition (class label, text, etc.)
2. Inject embedding alongside timestep embedding
3. Train with paired (image, condition) data

### Classifier-Free Guidance

For better conditional generation:
1. Train with random condition dropout (10-20%)
2. At inference, use: `ε = ε_uncond + w * (ε_cond - ε_uncond)`
3. Higher w = stronger conditioning

## References

**Papers**:
- [DDPM](https://arxiv.org/abs/2006.11239): Original diffusion paper
- [Improved DDPM](https://arxiv.org/abs/2102.09672): Better noise schedules
- [DDIM](https://arxiv.org/abs/2010.02502): Faster sampling

**Educational Resources**:
- [Lil'Log: Diffusion Models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- [Hugging Face Diffusion Course](https://github.com/huggingface/diffusion-models-class)

## Troubleshooting

**Issue**: Generated images are pure noise
- **Solution**: Train longer, check learning rate, ensure data is normalized to [-1, 1]

**Issue**: NaN loss during training
- **Solution**: Lower learning rate, check for data issues, use gradient clipping

**Issue**: All generated images look similar
- **Solution**: Train longer, check dataset diversity, increase model capacity

**Issue**: Slow sampling
- **Solution**: Use DDIM with 50 steps instead of DDPM with 1000 steps

## License

This educational implementation is provided as-is for learning purposes.

## Acknowledgments

Implementation based on the DDPM and DDIM papers. Code structure inspired by the DQN implementation in this repository.
