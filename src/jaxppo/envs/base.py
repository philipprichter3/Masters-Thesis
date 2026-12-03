"""
Abstract base class definitions and utilities for reinforcement learning Environments.

This module provides an API for creating environments for RL systems with modularity,
JIT compilation support, and state encapsulation.
"""

import abc
from typing import Any, Dict, List, Mapping, TypeAlias, Union, Tuple

import chex
import jax
from flax import struct
from jax.typing import ArrayLike

from jaxppo.envs.spaces import Space

# --- Type Aliases ---
EnvState: TypeAlias = Mapping[str, Union[jax.Array, float, int]]
Observation: TypeAlias = jax.Array
ObservationShape: TypeAlias = Tuple[int, ...]
Reward: TypeAlias = float
Action: TypeAlias = jax.Array
Done: TypeAlias = bool
Info: TypeAlias = Dict[str, Any]


@struct.dataclass
class State:
    """Encapsulates the environment's state during an RL loop.

    Attributes:
        env_state: Internal state of the environment, necessary for its dynamics.
        observation: Agent's current observation.
        reward: Immediate reward from the environment for the last action.
        done: Boolean indicating if the episode has ended.
        info: Additional info from the environment, e.g. steps, truncation.
        metrics: Dictionary tracking custom metrics (e.g., performance, loss).
    """

    env_state: EnvState
    observation: Observation
    reward: Reward
    done: Done
    metrics: Dict[str, ArrayLike] = struct.field(default_factory=dict)
    info: Dict[str, Any] = struct.field(default_factory=dict)


class Env(abc.ABC):
    """Abstract base class for defining RL environments.

    This interface defines key methods for resetting and stepping through the environment.
    It supports JIT (Just-In-Time) compilation by registering JAX pytree structures.

    The API is inspired by [brax](https://github.com/google/brax/blob/main/brax/envs/base.py).
    """

    __pytree_ignore__: List[str] = []

    @abc.abstractmethod
    def reset(
        self,
        key: chex.PRNGKey,
    ) -> State:
        """
        Resets the environment to an initial state.

        Args:
            key: A PRNGKey used for generating random initial states.

        Returns:
            State: The environment's initial state, including all components.
        """
        pass

    @abc.abstractmethod
    def step(
        self,
        key: chex.PRNGKey,
        state: State,
        action: Action,
    ) -> State:
        """
        Executes one step in the environment's dynamics.

        Args:
            key: A PRNGKey for generating random numbers during the step.
            state: The current state of the environment.
            action: The action(s) to take, provided as integer or array.

        Returns:
            State: The updated environment state after applying the action.
        """
        pass

    @abc.abstractmethod
    def _get_obs(
        self,
        state: EnvState,
    ) -> Observation:
        """
        Extracts the agent's observation from the environment's internal state.

        Args:
            state: The environment's internal state.

        Returns:
            Observation: The agent's current observation.
        """
        pass

    @abc.abstractmethod
    def _get_info(
        self,
        state: EnvState,
    ) -> Info:
        """
        Extracts additional information about the environment's state.

        Args:
            state: The environment's internal state.

        Returns:
            Info: A dictionary with additional metadata.
        """
        pass

    def _tree_flatten(self):
        """
        Registers the environment class as a pytree structure for use with JAX.

        Attributes in `__pytree_ignore__` are treated as static and excluded
        from JAX transformations.

        Inspired by [brax](https://github.com/google/brax/blob/main/brax/v1/pytree.py).
        """
        pytree_data = []
        pytree_fields = []
        static_data = {}
        static_fields = set()

        if hasattr(self, "__pytree_ignore__"):
            static_fields.update(self.__pytree_ignore__)

        for k, v in vars(self).items():
            if k in static_fields:
                static_data[k] = v
            else:
                pytree_fields.append(k)
                pytree_data.append(v)

        return (pytree_data, (pytree_fields, static_data))

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        obj = cls.__new__(cls)
        pytree_fields, static_fields = aux_data
        for k, v in zip(pytree_fields, children):
            setattr(obj, k, v)
        for k, v in static_fields.items():
            setattr(obj, k, v)
        return obj

    # --- Properties ---
    @property
    def name(self) -> str:
        """Returns the name of the environment."""
        return type(self).__name__

    @property
    def unwrapped(self) -> "Env":
        """Returns the base environment (unwrapped)."""
        return self

    @property
    @abc.abstractmethod
    def num_actions(self) -> int:
        """Returns the number of valid actions in the environment."""
        pass

    @property
    @abc.abstractmethod
    def action_space(self) -> Space:
        """Returns the action space of the environment."""
        pass

    @property
    @abc.abstractmethod
    def observation_shape(self) -> ObservationShape:
        """Returns the shape of observations expected by an agent."""
        pass

    @property
    @abc.abstractmethod
    def observation_space(self) -> Space:
        """Returns the observation space of the environment."""
        pass

    @property
    @abc.abstractmethod
    def state_space(self) -> Space:
        """Returns the internal state space of the environment."""
        pass



class Wrapper(Env):
    """Wraps an environment to allow modular extensions and transformations.

    A Wrapper class enables modifying or extending the behavior of an environment
    without changing its core implementation.
    """

    def __init__(self, env: Env):
        self.env = env

    def reset(self, key: chex.PRNGKey) -> State:
        """Resets the wrapped environment."""
        return self.env.reset(key)

    def step(self, key: chex.PRNGKey, state: State, action: Action) -> State:
        """Advances the wrapped environment by one step."""
        return self.env.step(key, state, action)

    def _get_obs(self, state: EnvState) -> Observation:
        """Fetches the observation from the wrapped environment."""
        return self.env._get_obs(state)

    def _get_info(self, state: EnvState) -> Info:
        """Fetches additional info from the wrapped environment."""
        return self.env._get_info(state)

    # --- Delegated Properties ---
    @property
    def observation_space(self) -> Space:
        return self.env.observation_space

    @property
    def observation_shape(self) -> ObservationShape:
        return self.env.observation_shape

    @property
    def action_space(self) -> Space:
        return self.env.action_space

    @property
    def state_space(self) -> Space:
        return self.env.state_space

    @property
    def num_actions(self) -> int:
        return self.env.num_actions

    @property
    def unwrapped(self) -> Env:
        return self.env.unwrapped

    def __getattr__(self, name):
        """Forwards attribute access to the wrapped environment."""
        if name == "__setstate__":
            raise AttributeError(name)
        return getattr(self.env, name)
