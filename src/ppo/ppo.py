"""Agent facade for quantum-control training and evaluation."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from jaxppo.training.ppo.networks import PPONetworkParams, make_inference_fn
from ppo.continuous import make_networks


class PPO:

    def __init__(self, observation_space, action_space, hidden_sizes=(512, 256), seed=0):

        #make actor and critic networks

        self.networks = make_networks(
            observation_space.shape, 
            action_space, 
            hidden_sizes
        )

        #initialize trainable parameters

        self.key, p, v = jax.random.split(jax.random.PRNGKey(seed), 3)

        self.params = PPONetworkParams(
            self.networks.policy_network.init(p), 
            self.networks.value_network.init(v)
        )

        #compile relevant JAX kernels

        self._infer = jax.jit(
            lambda params, 
            key, 
            obs: make_inference_fn(self.networks)(params)(key, obs)
        )

        self._mode = jax.jit(
            lambda params, 
            key, 
            obs: make_inference_fn(self.networks)(params, deterministic=True)(key, obs)[0]
        )

    def sample(self, obs):
        self.key, key = jax.random.split(self.key)

        return self._infer(
            self.params.policy, 
            key, 
            jnp.asarray(obs)
        )

    def act(self, obs, deterministic=False):

        if deterministic:

            action = self._mode(
                self.params.policy, 
                self.key, 
                jnp.asarray(obs)
            )

        else:
            action, _ = self.sample(obs)

        return np.asarray(
            action, 
            dtype=np.float32
        )

    def get_actions(self, env, *, seed=0, deterministic=False):

        obs, _ = env.reset(seed=seed)

        key = jax.random.PRNGKey(seed)

        times, actions = [float(env.qm_env.t)], []

        while True:

            key, sub = jax.random.split(key)

            if deterministic:

                action = self._mode(
                    self.params.policy, 
                    sub, 
                    jnp.asarray(obs)
                )

            else:

                action, _ = self._infer(
                    self.params.policy, 
                    sub, 
                    jnp.asarray(obs)
                )

            obs, _, done, truncated, info = env.step(np.asarray(action, dtype=np.float32))

            actions.append(float(action[0]))

            times.append(float(env.qm_env.t))

            if done or truncated:

                return np.asarray(times), np.asarray(actions, dtype=np.float32), info

    def save(self, path):

        Path(path).write_bytes(serialization.to_bytes(self.params))

    @classmethod
    def load(cls, path, observation_space, action_space, *, hidden_sizes=(512, 256)):

        agent = cls(
            observation_space,
            action_space, 
            hidden_sizes
        )

        agent.params = serialization.from_bytes(
            agent.params, 
            Path(path).read_bytes()
        )
        
        return agent
