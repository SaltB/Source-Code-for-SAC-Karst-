from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ReplayBuffer:
    """Fixed-size replay buffer for SAC transitions."""

    capacity: int
    obs_dim: int
    action_dim: int
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("capacity must be positive.")
        self.observations = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.discounts = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self._rng = np.random.default_rng(self.seed)
        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def clear(self) -> None:
        self.observations.fill(0.0)
        self.actions.fill(0.0)
        self.rewards.fill(0.0)
        self.discounts.fill(0.0)
        self.next_observations.fill(0.0)
        self.dones.fill(0.0)
        self._pos = 0
        self._size = 0

    def add(
        self,
        observation,
        action,
        reward: float,
        next_observation,
        done: bool,
        *,
        discount: float,
    ) -> None:
        self.observations[self._pos] = np.asarray(observation, dtype=np.float32)
        self.actions[self._pos] = np.asarray(action, dtype=np.float32)
        self.rewards[self._pos, 0] = float(reward)
        self.discounts[self._pos, 0] = float(discount)
        self.next_observations[self._pos] = np.asarray(next_observation, dtype=np.float32)
        self.dones[self._pos, 0] = float(done)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self._size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer size {self._size}.")
        indices = self._rng.integers(0, self._size, size=batch_size)
        return {
            "observations": torch.as_tensor(self.observations[indices], device=device),
            "actions": torch.as_tensor(self.actions[indices], device=device),
            "rewards": torch.as_tensor(self.rewards[indices], device=device),
            "discounts": torch.as_tensor(self.discounts[indices], device=device),
            "next_observations": torch.as_tensor(self.next_observations[indices], device=device),
            "dones": torch.as_tensor(self.dones[indices], device=device),
        }

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "seed": self.seed,
            "observations": self.observations.copy(),
            "actions": self.actions.copy(),
            "rewards": self.rewards.copy(),
            "discounts": self.discounts.copy(),
            "next_observations": self.next_observations.copy(),
            "dones": self.dones.copy(),
            "pos": self._pos,
            "size": self._size,
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError("Replay buffer capacity does not match checkpoint.")
        if int(state["obs_dim"]) != self.obs_dim:
            raise ValueError("Replay buffer observation dimension does not match checkpoint.")
        if int(state["action_dim"]) != self.action_dim:
            raise ValueError("Replay buffer action dimension does not match checkpoint.")
        self.observations[...] = np.asarray(state["observations"], dtype=np.float32)
        self.actions[...] = np.asarray(state["actions"], dtype=np.float32)
        self.rewards[...] = np.asarray(state["rewards"], dtype=np.float32)
        self.discounts[...] = np.asarray(state["discounts"], dtype=np.float32)
        self.next_observations[...] = np.asarray(state["next_observations"], dtype=np.float32)
        self.dones[...] = np.asarray(state["dones"], dtype=np.float32)
        self._pos = int(state["pos"])
        self._size = int(state["size"])
        self._rng.bit_generator.state = state["rng_state"]
