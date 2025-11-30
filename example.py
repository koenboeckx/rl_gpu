"""
Example script showing GPU-optimized DQN training.

This demonstrates the key optimizations:
1. Vectorized environments (16 parallel)
2. Large batch training (256)
3. GPU replay buffer
4. Batched operations
"""

import torch
from dqn.model import DQNetwork
from dqn.replay_buffer import GPUReplayBuffer
from dqn.vectorized_env import VectorizedEnv


def main():
    # Configuration
    ENV_NAME = "CartPole-v1"
    NUM_ENVS = 16  # Run 16 environments in parallel
    BATCH_SIZE = 256  # Large batches for GPU efficiency
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {DEVICE}")
    print(f"Parallel environments: {NUM_ENVS}")
    print(f"Batch size: {BATCH_SIZE}\n")

    # Create vectorized environments
    print("Creating vectorized environments...")
    env = VectorizedEnv(ENV_NAME, num_envs=NUM_ENVS)

    # Create DQN model
    print("Creating DQN model...")
    model = DQNetwork(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n
    ).to(DEVICE)

    # Create GPU replay buffer
    print("Creating GPU replay buffer...")
    buffer = GPUReplayBuffer(
        capacity=100000,
        state_shape=env.observation_space.shape,
        device=DEVICE,
        store_on_gpu=torch.cuda.is_available()  # Store on GPU if available
    )

    # Collect some experiences
    print("\nCollecting experiences from parallel environments...")
    states = env.reset()

    for step in range(100):
        # Convert to tensor on GPU
        states_tensor = torch.from_numpy(states).float().to(DEVICE)

        # Get actions for ALL environments in one batched call (GPU optimized!)
        with torch.no_grad():
            actions = model.get_actions_batch(states_tensor, epsilon=0.5)

        # Step all environments
        next_states, rewards, terminated, truncated, infos = env.step(actions.cpu().numpy())
        dones = terminated | truncated

        # Add batch of experiences to buffer (efficient!)
        buffer.add_batch(states, actions.cpu().numpy(), rewards, next_states, dones)

        states = next_states

        if step % 20 == 0:
            print(f"Step {step}: Buffer size = {len(buffer)}")

    # Sample and train
    print(f"\nFinal buffer size: {len(buffer)}")
    print("Sampling a batch for training...")

    states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch = buffer.sample(BATCH_SIZE)

    print(f"Batch shapes:")
    print(f"  States: {states_batch.shape}")
    print(f"  Actions: {actions_batch.shape}")
    print(f"  Rewards: {rewards_batch.shape}")
    print(f"  Next states: {next_states_batch.shape}")
    print(f"  Dones: {dones_batch.shape}")

    # Forward pass with batch
    print("\nRunning batched forward pass on GPU...")
    with torch.no_grad():
        q_values = model(states_batch)
        print(f"Q-values shape: {q_values.shape}")

    print("\n✓ Example completed successfully!")
    print("\nKey GPU optimizations demonstrated:")
    print("  1. ✓ Vectorized environments (16 parallel)")
    print("  2. ✓ Batched action selection on GPU")
    print("  3. ✓ Batch insertion into replay buffer")
    print("  4. ✓ GPU replay buffer (zero-copy sampling)")
    print("  5. ✓ Batched network forward pass")

    env.close()


if __name__ == "__main__":
    main()
