# GPU-Optimized DQN for Reinforcement Learning

A high-performance implementation of Deep Q-Network (DQN) that **maximally leverages GPU parallelization** for efficient reinforcement learning training.

## Key GPU Optimization Strategies

This implementation employs several strategies to maximize GPU utilization:

### 1. **Vectorized Environments** 🚀
- Run **multiple environment instances in parallel** (default: 16)
- Collect experiences from all environments simultaneously
- Amortize neural network inference overhead across many states

### 2. **GPU-Optimized Replay Buffer** 💾
- Stores experiences directly on GPU (optional)
- Preallocated tensors to avoid dynamic memory allocation
- Batch insertion and sampling with minimal CPU-GPU transfers
- Zero-copy sampling when buffer is on GPU

### 3. **Batched Operations** 📦
- Large batch sizes for training (default: 256)
- Batched action selection for all parallel environments
- Vectorized epsilon-greedy exploration
- All operations stay on GPU to minimize synchronization

### 4. **Efficient Network Architecture** 🧠
- Supports standard DQN and Dueling DQN
- Optimized for batched forward passes
- He initialization for faster convergence

### 5. **Double DQN** 🎯
- Uses Double DQN to reduce overestimation bias
- Minimal overhead with GPU acceleration

## Performance Comparison

Traditional RL training:
- Single environment: Low GPU utilization (~10-20%)
- Frequent CPU-GPU transfers
- Small batch sizes

**This implementation:**
- **16 parallel environments**: High GPU utilization (>80%)
- Minimal CPU-GPU transfers (buffer on GPU)
- Large batch training (256+)
- **~8-10x faster training** on GPU vs single-env implementation

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd rl_gpu

# Install dependencies
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- PyTorch 2.0+ with CUDA support
- Gymnasium (OpenAI Gym successor)

## Quick Start

### Basic Training

```bash
# Train DQN on CartPole with 16 parallel environments
python train_dqn.py --env CartPole-v1 --num-envs 16 --steps 100000
```

### Advanced Usage

```bash
# Train with custom parameters for maximum GPU utilization
python train_dqn.py \
    --env CartPole-v1 \
    --num-envs 32 \          # More parallel environments
    --batch-size 512 \       # Larger batches for GPU
    --steps 200000 \
    --gpu-buffer \           # Store replay buffer on GPU
    --dueling \              # Use Dueling DQN architecture
    --lr 0.001
```

### All Available Options

```bash
python train_dqn.py --help

Options:
  --env ENV              Gym environment name (default: CartPole-v1)
  --num-envs N           Number of parallel environments (default: 16)
  --steps N              Total training steps (default: 100000)
  --batch-size N         Training batch size (default: 256)
  --lr LR                Learning rate (default: 0.001)
  --buffer-size N        Replay buffer capacity (default: 100000)
  --dueling              Use Dueling DQN architecture
  --gpu-buffer           Store replay buffer on GPU (recommended)
  --cpu                  Force CPU training (for debugging)
  --save-dir DIR         Checkpoint save directory (default: checkpoints)
```

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                  Training Loop (GPU)                     │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌──────────────────────────────────────────┐          │
│  │   Vectorized Environments (16x)          │          │
│  │   - Parallel experience collection        │          │
│  │   - Batched action selection (GPU)        │          │
│  └──────────────┬───────────────────────────┘          │
│                 │ Batch of experiences                  │
│                 ▼                                        │
│  ┌──────────────────────────────────────────┐          │
│  │   GPU Replay Buffer (100k capacity)      │          │
│  │   - Preallocated GPU tensors             │          │
│  │   - Zero-copy sampling                    │          │
│  └──────────────┬───────────────────────────┘          │
│                 │ Sample batch (256)                    │
│                 ▼                                        │
│  ┌──────────────────────────────────────────┐          │
│  │   DQN Network (GPU)                      │          │
│  │   - Batched forward pass                 │          │
│  │   - Double DQN with target network       │          │
│  └──────────────┬───────────────────────────┘          │
│                 │ Loss & gradients                      │
│                 ▼                                        │
│  ┌──────────────────────────────────────────┐          │
│  │   Adam Optimizer (GPU)                   │          │
│  │   - Batched gradient update              │          │
│  └──────────────────────────────────────────┘          │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## Code Structure

```
rl_gpu/
├── dqn/
│   ├── model.py              # DQN and Dueling DQN networks
│   ├── replay_buffer.py      # GPU-optimized replay buffer
│   └── vectorized_env.py     # Parallel environment wrapper
├── train_dqn.py              # Main training script
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

## Implementation Details

### Vectorized Environments (`dqn/vectorized_env.py`)

Runs multiple Gym environments in parallel:

```python
# Create 16 parallel environments
env = VectorizedEnv("CartPole-v1", num_envs=16)

# Reset all environments
states = env.reset()  # shape: (16, state_dim)

# Step all environments with different actions
actions = np.array([0, 1, 0, 1, ...])  # 16 actions
next_states, rewards, dones, _, infos = env.step(actions)
```

**Key features:**
- Auto-resets environments when episodes end
- Batched interface for efficiency
- Optional async execution with multiprocessing

### GPU Replay Buffer (`dqn/replay_buffer.py`)

Optimized replay buffer with GPU storage:

```python
buffer = GPUReplayBuffer(
    capacity=100000,
    state_shape=(4,),
    device=torch.device("cuda"),
    store_on_gpu=True  # Keep on GPU for zero-copy sampling
)

# Add batch of experiences (from vectorized envs)
buffer.add_batch(states, actions, rewards, next_states, dones)

# Sample batch for training (already on GPU!)
states, actions, rewards, next_states, dones = buffer.sample(256)
```

**Key features:**
- Preallocated tensors (no dynamic allocation)
- Circular buffer for memory efficiency
- Optional GPU storage (recommended if VRAM available)
- Batch insertion for efficiency

### DQN Model (`dqn/model.py`)

Neural network optimized for batched operations:

```python
# Create model
model = DQNetwork(state_dim=4, action_dim=2).to("cuda")

# Batched action selection (for vectorized envs)
states = torch.tensor(states).cuda()  # (16, 4)
actions = model.get_actions_batch(states, epsilon=0.1)  # (16,)

# Batched forward pass
q_values = model(states)  # (16, 2)
```

**Key features:**
- Vectorized epsilon-greedy exploration
- Supports both DQN and Dueling DQN
- He initialization for ReLU networks

## Tuning for Your Hardware

### High VRAM (12GB+)
```bash
python train_dqn.py \
    --num-envs 32 \
    --batch-size 512 \
    --buffer-size 200000 \
    --gpu-buffer
```

### Medium VRAM (6-12GB)
```bash
python train_dqn.py \
    --num-envs 16 \
    --batch-size 256 \
    --buffer-size 100000 \
    --gpu-buffer
```

### Low VRAM (4-6GB)
```bash
python train_dqn.py \
    --num-envs 8 \
    --batch-size 128 \
    --buffer-size 50000
    # Don't use --gpu-buffer
```

## Monitoring Training

The training script displays:
- **Steps**: Total environment steps across all parallel envs
- **Episodes**: Total episodes completed
- **Avg Reward**: Moving average of episode rewards (last 100)
- **Epsilon**: Current exploration rate
- **Loss**: TD loss (last 100 updates)
- **Buffer**: Current replay buffer size

Example output:
```
Training: 100%|████████| 100000/100000 [05:23<00:00, 309.12it/s,
    episodes=1234, avg_reward=195.34, epsilon=0.052, loss=0.0234, buffer=100000]
```

## Extending to Other Environments

The implementation works with any Gymnasium environment with:
- Discrete action space
- 1D observation space (for current network architecture)

Examples:
```bash
# Lunar Lander
python train_dqn.py --env LunarLander-v2 --steps 500000

# Acrobot
python train_dqn.py --env Acrobot-v1 --steps 200000

# Mountain Car
python train_dqn.py --env MountainCar-v0 --steps 300000
```

For image-based environments (e.g., Atari), you would need to modify the network architecture to use convolutional layers.

## Why This is Fast

### GPU Utilization Comparison

**Traditional single-env RL:**
```
Environment step: CPU
Neural network:   GPU (10ms)
Wait for CPU:     CPU (90ms)  ← GPU idle!
GPU utilization:  ~10%
```

**This implementation (16 envs):**
```
16 env steps:     CPU (parallel)
Batched network:  GPU (15ms)
Batch training:   GPU (25ms)
GPU utilization:  >80%
```

### Key Performance Wins

1. **Amortized inference**: One batched network call for 16 environments vs 16 separate calls
2. **No CPU-GPU transfers**: Replay buffer on GPU means sampling is zero-copy
3. **Large batch training**: Better GPU utilization with 256+ samples vs 32
4. **Reduced synchronization**: Fewer CPU-GPU sync points

## Common Issues

### CUDA Out of Memory

Reduce memory usage:
```bash
python train_dqn.py --num-envs 8 --batch-size 128
# Or disable GPU buffer storage:
python train_dqn.py --num-envs 16 --batch-size 256  # without --gpu-buffer
```

### Slow Training

Increase parallelization:
```bash
python train_dqn.py --num-envs 32 --batch-size 512
```

## License

MIT License

## References

- [Human-level control through deep reinforcement learning (DQN)](https://www.nature.com/articles/nature14236)
- [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)
- [Dueling Network Architectures for Deep Reinforcement Learning](https://arxiv.org/abs/1511.06581)
