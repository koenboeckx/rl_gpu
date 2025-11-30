"""
GPU-Optimized DQN Model

Key optimizations:
1. Efficient forward pass with batched operations
2. Support for mixed precision training (optional)
3. Optimized for parallel batch processing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class DQNetwork(nn.Module):
    """
    Deep Q-Network with GPU optimizations.

    Uses fully connected layers with ReLU activations.
    Designed for efficient batched forward passes on GPU.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Tuple[int, ...] = (128, 128)):
        """
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space (number of discrete actions)
            hidden_dims: Tuple of hidden layer dimensions
        """
        super(DQNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        # Build network layers
        layers = []
        prev_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, action_dim))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights using He initialization for ReLU networks."""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            state: Batch of states, shape (batch_size, state_dim)

        Returns:
            Q-values for each action, shape (batch_size, action_dim)
        """
        return self.network(state)

    @torch.no_grad()
    def get_action(self, state: torch.Tensor, epsilon: float = 0.0) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Single state, shape (state_dim,)
            epsilon: Exploration probability

        Returns:
            Selected action
        """
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, self.action_dim, (1,)).item()
        else:
            # Add batch dimension
            state = state.unsqueeze(0)
            q_values = self.forward(state)
            return q_values.argmax(dim=1).item()

    @torch.no_grad()
    def get_actions_batch(self, states: torch.Tensor, epsilon: float = 0.0) -> torch.Tensor:
        """
        Select actions for a batch of states (vectorized environments).

        More efficient than calling get_action repeatedly.

        Args:
            states: Batch of states, shape (batch_size, state_dim)
            epsilon: Exploration probability

        Returns:
            Selected actions, shape (batch_size,)
        """
        batch_size = states.shape[0]

        # Random actions for exploration
        random_actions = torch.randint(0, self.action_dim, (batch_size,), device=states.device)

        # Greedy actions
        q_values = self.forward(states)
        greedy_actions = q_values.argmax(dim=1)

        # Epsilon-greedy selection (vectorized)
        explore_mask = torch.rand(batch_size, device=states.device) < epsilon
        actions = torch.where(explore_mask, random_actions, greedy_actions)

        return actions


class DuelingDQNetwork(nn.Module):
    """
    Dueling DQN architecture for potentially better performance.

    Separates value and advantage streams.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super(DuelingDQNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        # Shared feature extraction
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using dueling architecture.

        Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
        """
        features = self.feature_layer(state)

        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Combine value and advantage
        # Subtract mean advantage for stability
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values

    @torch.no_grad()
    def get_action(self, state: torch.Tensor, epsilon: float = 0.0) -> int:
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, self.action_dim, (1,)).item()
        else:
            state = state.unsqueeze(0)
            q_values = self.forward(state)
            return q_values.argmax(dim=1).item()

    @torch.no_grad()
    def get_actions_batch(self, states: torch.Tensor, epsilon: float = 0.0) -> torch.Tensor:
        batch_size = states.shape[0]
        random_actions = torch.randint(0, self.action_dim, (batch_size,), device=states.device)
        q_values = self.forward(states)
        greedy_actions = q_values.argmax(dim=1)
        explore_mask = torch.rand(batch_size, device=states.device) < epsilon
        actions = torch.where(explore_mask, random_actions, greedy_actions)
        return actions
