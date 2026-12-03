"""Wrappers for supporting training in jaxppo environments.

The API design is inspired by [brax](https://github.com/google/brax/tree/main/brax/envs/wrappers/training.py).

This module provides wrappers for managing environments during training, such as
handling episode termination, automatic resets, vectorized execution across
multiple environments, and evaluation metrics.

NOTE: These wrappers are designed for a single environment, with `vmap` applied externally
for batching.
"""

from typing import Optional, Dict

import chex
import jax
from flax import struct
from jax import lax
from jax import numpy as jnp

from jaxppo.envs.base import Wrapper, State, Action, Env


def wrap(
    env: Env, episode_length: int = 1000, num_envs: Optional[int] = None
) -> Wrapper:
    """Common wrapper pattern for all training agents.

    Wrappers applied:
    1. `EpisodeWrapper`: Tracks episode length and handles truncation.
    2. `AutoResetWrapper`: Automatically resets environments once terminated.
    3. `VmapWrapper`: Enables vectorized execution for batched environments.

    Args:
        env: Environment instance to be wrapped.
        episode_length: The maximum number of steps per episode.
        num_envs: The number of parallel environments to vectorize (used by `VmapWrapper`).

    Returns:
        Wrapped environment with the applied wrappers.
    """
    env = VmapWrapper(env, num_envs=num_envs)
    env = EpisodeWrapper(env, episode_length=episode_length)
    env = AutoResetWrapper(env)
    return env


class VmapWrapper(Wrapper):
    """Wrapper to enable vectorized execution of environments."""

    def __init__(self, env: Env, num_envs: Optional[int] = None):
        super().__init__(env)
        self.num_envs = num_envs

    def reset(self, key: chex.PRNGKey) -> State:
        if self.num_envs is not None:
            key = jax.random.split(key, self.num_envs)
        return jax.vmap(self.env.reset)(key)

    def step(self, key: chex.PRNGKey, state: State, action: Action) -> State:
        if self.num_envs is not None:
            key = jax.random.split(key, self.num_envs)
        return jax.vmap(self.env.step)(key, state, action)


class EpisodeWrapper(Wrapper):
    """Tracks episode length and handles truncation."""

    def __init__(self, env: Env, episode_length: int):
        super().__init__(env)
        self.episode_length = episode_length

    def reset(self, key: chex.PRNGKey) -> State:
        """Resets the environment and initializes episode-specific information."""
        state = self.env.reset(key)
        num_envs = state.done.shape[0] if state.done.ndim > 0 else 1
        state.info["steps"] = jnp.zeros(num_envs, dtype=jnp.int32)
        state.info["truncation"] = jnp.zeros(num_envs, dtype=bool)

        state.info['episode_done'] = jnp.zeros(num_envs, dtype=bool)
        episode_metrics = dict()
        episode_metrics['sum_reward'] = jnp.zeros(num_envs, dtype=jnp.float32)
        episode_metrics['length'] = jnp.zeros(num_envs, dtype=jnp.int32)
        for metric_name, metric in state.metrics.items():
            # same dtype as the metric, so the state keeps a fixed structure in scans
            episode_metrics[metric_name] = jnp.zeros_like(metric)
        state.info['episode_metrics'] = episode_metrics
        return state

    def step(self, key: chex.PRNGKey, state: State, action: Action) -> State:
        """Takes a step and handles truncation at episode length."""
        new_state = self.env.step(key, state, action)

        # update steps and truncation
        new_state.info["steps"] = state.info["steps"] + 1
        new_state.info["truncation"] = ~new_state.done & (
            new_state.info["steps"] >= self.episode_length
        )
        done = new_state.done | (new_state.info["steps"] >= self.episode_length)

        # Aggregate state metrics into episode metrics
        prev_done = state.info['episode_done']
        new_state.info['episode_metrics']['sum_reward'] += new_state.reward
        new_state.info['episode_metrics']['sum_reward'] *= (1 - prev_done)
        new_state.info['episode_metrics']['length'] += 1
        new_state.info['episode_metrics']['length'] *= (1 - prev_done)
        for metric_name in state.metrics.keys():
            if metric_name != 'reward':
                new_state.info['episode_metrics'][metric_name] += new_state.metrics[metric_name]
                new_state.info['episode_metrics'][metric_name] *= (1 - prev_done)
        new_state.info['episode_done'] = done
        return new_state.replace(done=done)


class AutoResetWrapper(Wrapper):
    """Automatically resets environments once they are done."""

    def __init__(self, env: Env):
        super().__init__(env)

    def step(self, key: chex.PRNGKey, state: State, action: Action) -> State:
        # Reset done and steps variables
        if "steps" in state.info:
            steps = state.info["steps"]
            state.info.update(steps=jnp.where(state.done, jnp.zeros_like(steps), steps))
        state = state.replace(done=jnp.zeros_like(state.done))  # type: ignore

        # Step
        key, reset_key, step_key = jax.random.split(key, 3)
        state = self.env.step(step_key, state, action)

        # Reset
        def where_done(x, y):
            done = state.done
            if done.shape and done.shape[0] != x.shape[0]:
                return y
            if done.shape:
                done = jnp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1))  # type: ignore
            return jnp.where(done, x, y)

        reset_state = self.env.reset(reset_key)
        env_state = jax.tree.map(
            where_done, reset_state.env_state, state.env_state
        )
        observation = jax.tree.map(where_done, reset_state.observation, state.observation)
        return state.replace(env_state=env_state, observation=observation)


@struct.dataclass
class EvalMetrics:
    """Tracks and aggregates evaluation metrics for episodes.

    Attributes:
        episode_metrics: Aggregated metrics for the episode since its start.
        active_episodes: Indicates which episodes are still active (not done).
        episode_steps: Tracks the step count for the current episode.
    """

    episode_metrics: Dict[str, jax.Array]
    active_episodes: jax.Array
    episode_steps: jax.Array


class EvalWrapper(Wrapper):
    """Wrapper for collecting and evaluating metrics during training."""

    def reset(self, key: chex.PRNGKey) -> State:
        """Initializes evaluation metrics when resetting the environment."""
        state = self.env.reset(key)

        state.metrics["reward"] = state.reward

        # this way of building metrics is completely useless, but gives a
        # blueprint for possible expansions: more metrics
        eval_metrics = EvalMetrics(
            episode_metrics=jax.tree_util.tree_map(jnp.zeros_like, state.metrics),
            active_episodes=jnp.ones_like(state.reward),
            episode_steps=jnp.zeros_like(state.reward),
        )
        state.info["eval_metrics"] = eval_metrics
        return state

    def step(self, key: chex.PRNGKey, state: State, action: Action) -> State:
        """Updates evaluation metrics and takes a step in the environment."""
        # Extract evaluation metrics
        state_metrics = state.info["eval_metrics"]
        if not isinstance(state_metrics, EvalMetrics):
            raise ValueError(f"Incorrect type for state_metrics: {type(state_metrics)}")
        del state.info["eval_metrics"]

        new_state = self.env.step(key, state, action)

        # Update metrics
        new_state.metrics["reward"] = new_state.reward
        # Update reward only if active episode
        episode_steps = jnp.where(
            state_metrics.active_episodes,
            new_state.info["steps"],
            state_metrics.episode_steps,
        )
        # Add to metrics only if active episodes
        episode_metrics = jax.tree_util.tree_map(
            lambda a, b: a + b * state_metrics.active_episodes,
            state_metrics.episode_metrics,
            new_state.metrics,
        )
        # Update active episodes
        active_episodes = state_metrics.active_episodes * (1 - new_state.done)

        eval_metrics = EvalMetrics(
            episode_metrics=episode_metrics,
            active_episodes=active_episodes,
            episode_steps=episode_steps,
        )
        new_state.info["eval_metrics"] = eval_metrics
        return new_state

