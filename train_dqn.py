"""
GPU-Optimized DQN Training Script

This script demonstrates how to maximally leverage GPU parallelization for RL training:

1. Vectorized environments for parallel experience collection
2. Large batch training on GPU
3. Efficient replay buffer with minimal CPU-GPU transfers
4. Batched operations throughout
5. Optional mixed precision training

Key GPU Optimization Strategies:
- Run multiple environments in parallel
- Process large batches from replay buffer
- Keep tensors on GPU as much as possible
- Use batched network operations
- Minimize synchronization points
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from typing import Optional
from tqdm import tqdm
import argparse
import os

from dqn.model import DQNetwork, DuelingDQNetwork
from dqn.replay_buffer import GPUReplayBuffer
from dqn.vectorized_env import VectorizedEnv, AsyncVectorizedEnv


class DQNTrainer:
    """
    GPU-optimized DQN trainer with vectorized environments.
    """

    def __init__(
        self,
        env_name: str = "CartPole-v1",
        num_envs: int = 16,  # More parallel environments = better GPU utilization
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 10000,
        batch_size: int = 256,  # Larger batches for GPU efficiency
        buffer_size: int = 100000,
        target_update_freq: int = 1000,
        use_dueling: bool = False,
        store_buffer_on_gpu: bool = True,
        device: Optional[str] = None,
    ):
        """
        Args:
            env_name: Gym environment name
            num_envs: Number of parallel environments
            lr: Learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Steps to decay epsilon
            batch_size: Training batch size (larger is better for GPU)
            buffer_size: Replay buffer capacity
            target_update_freq: Frequency to update target network
            use_dueling: Use Dueling DQN architecture
            store_buffer_on_gpu: Store replay buffer on GPU (recommended if enough VRAM)
            device: PyTorch device (cuda or cpu)
        """
        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

        # Create vectorized environments
        print(f"Creating {num_envs} parallel environments...")
        self.num_envs = num_envs
        self.env = VectorizedEnv(env_name, num_envs)

        # Get environment dimensions
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n

        print(f"State dim: {state_dim}, Action dim: {action_dim}")

        # Create networks
        network_class = DuelingDQNetwork if use_dueling else DQNetwork
        self.policy_net = network_class(state_dim, action_dim).to(self.device)
        self.target_net = network_class(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        # Replay buffer (on GPU if enough VRAM)
        print(f"Creating replay buffer (store_on_gpu={store_buffer_on_gpu})...")
        self.replay_buffer = GPUReplayBuffer(
            capacity=buffer_size,
            state_shape=(state_dim,),
            device=self.device,
            store_on_gpu=store_buffer_on_gpu
        )

        # Hyperparameters
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # Epsilon schedule
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Tracking
        self.steps = 0
        self.episodes = 0

    def get_epsilon(self) -> float:
        """Compute current epsilon value (linear decay)."""
        epsilon = self.epsilon_start - (self.epsilon_start - self.epsilon_end) * (
            min(self.steps, self.epsilon_decay) / self.epsilon_decay
        )
        return epsilon

    def collect_experience(self, states: np.ndarray, epsilon: float):
        """
        Collect experience from all parallel environments.

        This is where parallelization happens: we collect experiences from
        multiple environments simultaneously.
        """
        # Convert states to GPU tensor
        states_tensor = torch.from_numpy(states).float().to(self.device)

        # Get actions for all environments in parallel (batched operation on GPU)
        actions = self.policy_net.get_actions_batch(states_tensor, epsilon=epsilon)
        actions_np = actions.cpu().numpy()

        # Step all environments
        next_states, rewards, terminated, truncated, infos = self.env.step(actions_np)
        dones = np.logical_or(terminated, truncated)

        # Add batch of experiences to replay buffer (more efficient than adding one by one)
        self.replay_buffer.add_batch(states, actions_np, rewards, next_states, dones)

        # Update episode count
        self.episodes += dones.sum()

        return next_states, rewards, dones, infos

    def train_step(self) -> float:
        """
        Perform one training step (one gradient update).

        This is optimized for GPU with large batches and minimal CPU-GPU transfers.
        """
        # Sample batch from replay buffer (already on GPU if store_on_gpu=True)
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # Compute current Q values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q values (Double DQN)
        with torch.no_grad():
            # Use policy network to select actions
            next_actions = self.policy_net(next_states).argmax(dim=1)
            # Use target network to evaluate actions
            next_q_values = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + self.gamma * next_q_values * (~dones)

        # Compute loss
        loss = nn.functional.smooth_l1_loss(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        return loss.item()

    def train(
        self,
        total_steps: int = 100000,
        warmup_steps: int = 1000,
        log_interval: int = 1000,
        save_dir: str = "checkpoints"
    ):
        """
        Main training loop.

        Args:
            total_steps: Total number of environment steps to train
            warmup_steps: Steps to collect before training starts
            log_interval: Logging frequency
            save_dir: Directory to save checkpoints
        """
        os.makedirs(save_dir, exist_ok=True)

        # Initialize environments
        states = self.env.reset()

        # Tracking metrics
        episode_rewards = []
        recent_rewards = []
        losses = []

        print(f"\nStarting training for {total_steps} steps...")
        print(f"Warmup: {warmup_steps} steps")
        print(f"Batch size: {self.batch_size}, Num envs: {self.num_envs}")
        print(f"Device: {self.device}\n")

        pbar = tqdm(total=total_steps, desc="Training")

        while self.steps < total_steps:
            # Get current epsilon
            epsilon = self.get_epsilon()

            # Collect experiences from all parallel environments
            states, rewards, dones, infos = self.collect_experience(states, epsilon)

            # Track rewards
            for i, (reward, done) in enumerate(zip(rewards, dones)):
                if done:
                    # Episode finished for this environment
                    if 'episode' in infos[i]:
                        ep_reward = infos[i]['episode']['r']
                        episode_rewards.append(ep_reward)
                        recent_rewards.append(ep_reward)
                        if len(recent_rewards) > 100:
                            recent_rewards.pop(0)

            # Update step counter (for all parallel envs)
            self.steps += self.num_envs
            pbar.update(self.num_envs)

            # Train after warmup
            if self.steps >= warmup_steps and len(self.replay_buffer) >= self.batch_size:
                loss = self.train_step()
                losses.append(loss)

                # Update target network
                if self.steps % self.target_update_freq == 0:
                    self.target_net.load_state_dict(self.policy_net.state_dict())

            # Logging
            if self.steps % log_interval < self.num_envs:
                avg_reward = np.mean(recent_rewards) if recent_rewards else 0
                avg_loss = np.mean(losses[-100:]) if losses else 0

                pbar.set_postfix({
                    'episodes': self.episodes,
                    'avg_reward': f'{avg_reward:.2f}',
                    'epsilon': f'{epsilon:.3f}',
                    'loss': f'{avg_loss:.4f}',
                    'buffer': len(self.replay_buffer)
                })

        pbar.close()

        # Save final model
        save_path = os.path.join(save_dir, "final_model.pt")
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps,
        }, save_path)
        print(f"\nModel saved to {save_path}")

        # Close environments
        self.env.close()

        return episode_rewards


def main():
    parser = argparse.ArgumentParser(description="GPU-Optimized DQN Training")
    parser.add_argument("--env", type=str, default="CartPole-v1", help="Gym environment")
    parser.add_argument("--num-envs", type=int, default=16, help="Number of parallel environments")
    parser.add_argument("--steps", type=int, default=100000, help="Total training steps")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--buffer-size", type=int, default=100000, help="Replay buffer size")
    parser.add_argument("--dueling", action="store_true", help="Use Dueling DQN")
    parser.add_argument("--gpu-buffer", action="store_true", default=True, help="Store buffer on GPU")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Save directory")

    args = parser.parse_args()

    device = "cpu" if args.cpu else None

    # Create trainer
    trainer = DQNTrainer(
        env_name=args.env,
        num_envs=args.num_envs,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        use_dueling=args.dueling,
        store_buffer_on_gpu=args.gpu_buffer,
        device=device,
    )

    # Train
    rewards = trainer.train(
        total_steps=args.steps,
        save_dir=args.save_dir
    )

    print(f"\nTraining completed!")
    print(f"Total episodes: {trainer.episodes}")
    if rewards:
        print(f"Average reward (last 100 episodes): {np.mean(rewards[-100:]):.2f}")


if __name__ == "__main__":
    main()
