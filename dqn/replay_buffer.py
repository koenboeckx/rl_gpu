"""
GPU-Optimized Replay Buffer for DQN

Key optimizations:
1. Stores data as PyTorch tensors on GPU (optional)
2. Preallocates memory to avoid dynamic allocation
3. Supports batched sampling with minimal CPU-GPU transfers
4. Uses circular buffer for efficient memory usage
"""

import torch
import numpy as np
from typing import Tuple, Optional


class GPUReplayBuffer:
    """
    Experience replay buffer optimized for GPU training.

    Stores experiences on GPU to minimize transfer overhead.
    Uses preallocated tensors for maximum efficiency.
    """

    def __init__(
        self,
        capacity: int,
        state_shape: Tuple[int, ...],
        device: torch.device,
        store_on_gpu: bool = True
    ):
        """
        Args:
            capacity: Maximum number of experiences to store
            state_shape: Shape of observation/state (e.g., (4,) for CartPole)
            device: PyTorch device (cuda or cpu)
            store_on_gpu: If True, stores experiences directly on GPU
        """
        self.capacity = capacity
        self.device = device
        self.store_on_gpu = store_on_gpu
        self.position = 0
        self.size = 0

        # Preallocate tensors
        storage_device = device if store_on_gpu else torch.device('cpu')

        self.states = torch.zeros((capacity, *state_shape), dtype=torch.float32, device=storage_device)
        self.actions = torch.zeros(capacity, dtype=torch.int64, device=storage_device)
        self.rewards = torch.zeros(capacity, dtype=torch.float32, device=storage_device)
        self.next_states = torch.zeros((capacity, *state_shape), dtype=torch.float32, device=storage_device)
        self.dones = torch.zeros(capacity, dtype=torch.bool, device=storage_device)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Add a single experience to the buffer."""
        # Convert to tensors
        state_tensor = torch.from_numpy(state).float()
        next_state_tensor = torch.from_numpy(next_state).float()

        # Move to storage device if needed
        if self.store_on_gpu:
            state_tensor = state_tensor.to(self.device)
            next_state_tensor = next_state_tensor.to(self.device)

        # Store in preallocated buffers
        self.states[self.position] = state_tensor
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state_tensor
        self.dones[self.position] = done

        # Update position (circular buffer)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray
    ):
        """
        Add a batch of experiences (from vectorized environments).
        This is more efficient than adding one at a time.
        """
        batch_size = len(states)

        # Convert to tensors in one go
        states_tensor = torch.from_numpy(states).float()
        actions_tensor = torch.from_numpy(actions).long()
        rewards_tensor = torch.from_numpy(rewards).float()
        next_states_tensor = torch.from_numpy(next_states).float()
        dones_tensor = torch.from_numpy(dones).bool()

        # Move to storage device if needed
        if self.store_on_gpu:
            states_tensor = states_tensor.to(self.device)
            actions_tensor = actions_tensor.to(self.device)
            rewards_tensor = rewards_tensor.to(self.device)
            next_states_tensor = next_states_tensor.to(self.device)
            dones_tensor = dones_tensor.to(self.device)

        # Handle circular buffer wrapping
        for i in range(batch_size):
            pos = (self.position + i) % self.capacity
            self.states[pos] = states_tensor[i]
            self.actions[pos] = actions_tensor[i]
            self.rewards[pos] = rewards_tensor[i]
            self.next_states[pos] = next_states_tensor[i]
            self.dones[pos] = dones_tensor[i]

        self.position = (self.position + batch_size) % self.capacity
        self.size = min(self.size + batch_size, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a batch of experiences.

        Returns tensors on the training device (GPU).
        """
        # Random sampling
        indices = torch.randint(0, self.size, (batch_size,))

        # Gather samples
        states = self.states[indices]
        actions = self.actions[indices]
        rewards = self.rewards[indices]
        next_states = self.next_states[indices]
        dones = self.dones[indices]

        # Move to device if not already there
        if not self.store_on_gpu:
            states = states.to(self.device)
            actions = actions.to(self.device)
            rewards = rewards.to(self.device)
            next_states = next_states.to(self.device)
            dones = dones.to(self.device)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return self.size
