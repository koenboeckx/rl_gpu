"""
Vectorized Environment Wrapper

Runs multiple environment instances in parallel for efficient experience collection.
This maximizes GPU utilization by collecting experiences from multiple environments simultaneously.
"""

import gymnasium as gym
import numpy as np
from typing import Tuple, List, Any


class VectorizedEnv:
    """
    Wrapper to run multiple Gym environments in parallel.

    This enables parallel experience collection, which is crucial for
    maximizing GPU utilization in RL training.
    """

    def __init__(self, env_name: str, num_envs: int, seed: int = 0):
        """
        Args:
            env_name: Name of the Gym environment
            num_envs: Number of parallel environments
            seed: Random seed for reproducibility
        """
        self.env_name = env_name
        self.num_envs = num_envs

        # Create multiple environment instances
        self.envs = [gym.make(env_name) for _ in range(num_envs)]

        # Set seeds for each environment
        for i, env in enumerate(self.envs):
            env.reset(seed=seed + i)

        # Get observation and action space info from first env
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space

        # Track which environments are done
        self.dones = np.zeros(num_envs, dtype=bool)

    def reset(self) -> np.ndarray:
        """
        Reset all environments.

        Returns:
            Array of initial observations, shape (num_envs, obs_dim)
        """
        observations = []
        for env in self.envs:
            obs, _ = env.reset()
            observations.append(obs)

        self.dones = np.zeros(self.num_envs, dtype=bool)
        return np.array(observations)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        Step all environments with given actions.

        Args:
            actions: Array of actions, shape (num_envs,)

        Returns:
            observations: shape (num_envs, obs_dim)
            rewards: shape (num_envs,)
            terminated: shape (num_envs,) - episode ended naturally
            truncated: shape (num_envs,) - episode ended due to time limit
            infos: List of info dicts
        """
        observations = []
        rewards = []
        terminated = []
        truncated = []
        infos = []

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, term, trunc, info = env.step(int(action))

            # If environment is done, auto-reset it
            if term or trunc:
                obs, reset_info = env.reset()
                info['final_observation'] = info.get('final_observation', obs)

            observations.append(obs)
            rewards.append(reward)
            terminated.append(term)
            truncated.append(trunc)
            infos.append(info)

        self.dones = np.logical_or(terminated, truncated)

        return (
            np.array(observations),
            np.array(rewards, dtype=np.float32),
            np.array(terminated, dtype=bool),
            np.array(truncated, dtype=bool),
            infos
        )

    def close(self):
        """Close all environments."""
        for env in self.envs:
            env.close()

    def __len__(self):
        return self.num_envs


class AsyncVectorizedEnv:
    """
    Asynchronous vectorized environment using multiprocessing.

    For CPU-intensive environments, this can provide better parallelization
    by running each environment in a separate process.
    """

    def __init__(self, env_name: str, num_envs: int, seed: int = 0):
        """
        Args:
            env_name: Name of the Gym environment
            num_envs: Number of parallel environments
            seed: Random seed
        """
        try:
            # Try to use Gymnasium's native vectorization
            self.envs = gym.vector.AsyncVectorEnv(
                [lambda i=i: gym.make(env_name) for i in range(num_envs)]
            )

            # Set seeds
            self.envs.reset(seed=seed)

            self.num_envs = num_envs
            self.observation_space = self.envs.single_observation_space
            self.action_space = self.envs.single_action_space
            self.is_native = True

        except Exception as e:
            print(f"Could not create AsyncVectorEnv: {e}")
            print("Falling back to synchronous VectorizedEnv")
            # Fallback to synchronous version
            self.envs = VectorizedEnv(env_name, num_envs, seed)
            self.num_envs = num_envs
            self.observation_space = self.envs.observation_space
            self.action_space = self.envs.action_space
            self.is_native = False

    def reset(self) -> np.ndarray:
        if self.is_native:
            obs, _ = self.envs.reset()
            return obs
        else:
            return self.envs.reset()

    def step(self, actions: np.ndarray):
        if self.is_native:
            obs, rewards, terminated, truncated, infos = self.envs.step(actions)
            return obs, rewards, terminated, truncated, infos
        else:
            return self.envs.step(actions)

    def close(self):
        self.envs.close()

    def __len__(self):
        return self.num_envs
