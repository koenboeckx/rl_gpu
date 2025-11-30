"""
Quick test to verify all modules can be imported and basic functionality works.
"""

import sys
print("Testing imports...")

try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"✗ PyTorch import failed: {e}")
    sys.exit(1)

try:
    import gymnasium as gym
    print(f"✓ Gymnasium")
except ImportError as e:
    print(f"✗ Gymnasium import failed: {e}")
    sys.exit(1)

try:
    import numpy as np
    print(f"✓ NumPy {np.__version__}")
except ImportError as e:
    print(f"✗ NumPy import failed: {e}")
    sys.exit(1)

try:
    from dqn import DQNetwork, GPUReplayBuffer, VectorizedEnv
    print(f"✓ DQN modules")
except ImportError as e:
    print(f"✗ DQN modules import failed: {e}")
    sys.exit(1)

print("\nTesting basic functionality...")

# Test 1: Create environment
try:
    env = VectorizedEnv("CartPole-v1", num_envs=4)
    states = env.reset()
    print(f"✓ Vectorized environment created: {states.shape}")
    env.close()
except Exception as e:
    print(f"✗ Environment test failed: {e}")
    sys.exit(1)

# Test 2: Create model
try:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DQNetwork(state_dim=4, action_dim=2).to(device)
    print(f"✓ DQN model created on {device}")
except Exception as e:
    print(f"✗ Model creation failed: {e}")
    sys.exit(1)

# Test 3: Create replay buffer
try:
    buffer = GPUReplayBuffer(
        capacity=1000,
        state_shape=(4,),
        device=device,
        store_on_gpu=torch.cuda.is_available()
    )
    print(f"✓ Replay buffer created")
except Exception as e:
    print(f"✗ Replay buffer creation failed: {e}")
    sys.exit(1)

# Test 4: Batched action selection
try:
    test_states = torch.randn(8, 4).to(device)
    actions = model.get_actions_batch(test_states, epsilon=0.1)
    print(f"✓ Batched action selection: {actions.shape}")
except Exception as e:
    print(f"✗ Batched action selection failed: {e}")
    sys.exit(1)

# Test 5: Add experiences to buffer
try:
    states_np = np.random.randn(4, 4).astype(np.float32)
    actions_np = np.array([0, 1, 0, 1])
    rewards_np = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    next_states_np = np.random.randn(4, 4).astype(np.float32)
    dones_np = np.array([False, True, False, True])

    buffer.add_batch(states_np, actions_np, rewards_np, next_states_np, dones_np)
    print(f"✓ Batch add to buffer: size={len(buffer)}")
except Exception as e:
    print(f"✗ Buffer batch add failed: {e}")
    sys.exit(1)

print("\n✓ All tests passed! The implementation is ready to use.")
print(f"\nTo train, run:")
print(f"  python train_dqn.py --env CartPole-v1 --num-envs 16 --steps 100000")
