"""
GPU-Optimized DQN Package

This package provides a high-performance DQN implementation
optimized for GPU training with parallel environments.
"""

from .model import DQNetwork, DuelingDQNetwork
from .replay_buffer import GPUReplayBuffer
from .vectorized_env import VectorizedEnv, AsyncVectorizedEnv

__all__ = [
    'DQNetwork',
    'DuelingDQNetwork',
    'GPUReplayBuffer',
    'VectorizedEnv',
    'AsyncVectorizedEnv',
]
