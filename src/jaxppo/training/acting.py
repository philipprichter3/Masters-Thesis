# This file includes code from the Brax library.
# Source: https://github.com/google/brax/blob/main/brax/training/acting.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications made by Giovanni Cemin, 2024.
"""Training acting functions."""

import time
from collections.abc import Callable, Sequence

import chex
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from jaxppo import envs
from jaxppo.envs.base import State
from jaxppo.training.types import Metrics, Policy, PolicyParams, Transition


def actor_step(
    env: envs.Env,
    env_state: envs.State,
    policy: Policy,
    key: chex.PRNGKey,
    extra_fields: Sequence[str] = (),
) -> tuple[State, Transition]:
    """Collects data from single environment step."""
    key_policy, key_step = jax.random.split(key)
    actions, policy_extras = policy(key_policy, env_state.observation)
    new_state = env.step(key_step, env_state, actions)
    state_extras = {x: new_state.info[x] for x in extra_fields}
    return new_state, Transition(
        observation=env_state.observation,
        action=actions,
        reward=new_state.reward,
        discount=1 - new_state.done,
        next_observation=new_state.observation,
        extras={"policy_extras": policy_extras, "state_extras": state_extras},
    )


def generate_unroll(
    env: envs.Env,
    env_state: envs.State,
    policy: Policy,
    key: chex.PRNGKey,
    unroll_length: int,
    extra_fields: Sequence[str] = (),
) -> tuple[envs.State, Transition]:
    """Collect trajectories of given unroll_length."""

    def f(carry, unused_t):
        state, current_key = carry
        current_key, next_key = jax.random.split(current_key)
        nstate, transition = actor_step(
            env, state, policy, current_key, extra_fields=extra_fields
        )
        return (nstate, next_key), transition

    (final_state, _), data = jax.lax.scan(f, (env_state, key), (), length=unroll_length)
    return final_state, data


class Evaluator:
    """Class to run evaluations."""

    def __init__(
        self,
        eval_env: envs.Env,
        eval_policy_fn: Callable[[PolicyParams], Policy],
        num_eval_envs: int,
        episode_length: int,
        key: chex.PRNGKey,
    ):
        """Init.

        Args:
          eval_env: Batched environment to run evals on (per device).
          eval_policy_fn: Function returning the policy from the policy parameters.
          num_eval_envs: Each env will run 1 episode in parallel for each eval.
          episode_length: Maximum length of an episode.
          key: RNG key.
        """
        self._key = key
        self._num_envs = num_eval_envs
        self._eval_walltime = 0.0

        mesh = Mesh(devices=jax.devices(), axis_names=("i",))

        eval_env = envs.training.EvalWrapper(eval_env)

        def generate_eval_unroll(
            policy_params: PolicyParams, key: chex.PRNGKey
        ) -> State:
            # Different devices must evaluate different episodes.
            key = jax.random.fold_in(key, jax.lax.axis_index("i"))
            key_reset, key_unroll = jax.random.split(key)
            eval_first_state = eval_env.reset(key_reset)
            return generate_unroll(
                eval_env,
                eval_first_state,
                eval_policy_fn(policy_params),
                key_unroll,
                unroll_length=episode_length,
            )[0]

        self._generate_eval_unroll = jax.jit(
            jax.shard_map(
                generate_eval_unroll,
                mesh=mesh,
                in_specs=P(),
                out_specs=P("i"),
                check_vma=False,
            )
        )
        self._steps_per_unroll = episode_length * num_eval_envs

    def run_evaluation(
        self,
        policy_params: PolicyParams,
        training_metrics: Metrics,
        aggregate_episodes: bool = True,
    ) -> Metrics:
        """Run one epoch of evaluation."""
        self._key, unroll_key = jax.random.split(self._key)

        t = time.time()
        eval_state = self._generate_eval_unroll(policy_params, unroll_key)
        eval_metrics = eval_state.info["eval_metrics"]
        eval_metrics.active_episodes.block_until_ready()
        epoch_eval_time = time.time() - t
        metrics = {}
        for fn in [jnp.mean, jnp.std]:
            suffix = "_std" if fn == jnp.std else ""
            metrics.update(
                {
                    f"eval/episode_{name}{suffix}": (
                        fn(value) if aggregate_episodes else value
                    )
                    for name, value in eval_metrics.episode_metrics.items()
                }
            )
        metrics["eval/avg_episode_length"] = jnp.mean(eval_metrics.episode_steps)
        metrics["eval/epoch_eval_time"] = epoch_eval_time
        metrics["eval/sps"] = self._steps_per_unroll / epoch_eval_time
        self._eval_walltime = self._eval_walltime + epoch_eval_time
        metrics = {"eval/walltime": self._eval_walltime, **training_metrics, **metrics}

        return metrics
