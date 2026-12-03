# API inspired by [brax](https://github.com/google/brax/tree/main/brax/training/networks.py)

"""PPO networks with discrete actions."""

from typing import Sequence, Tuple
from flax import linen, struct
import jax
import jax.numpy as jnp
import chex

from jaxppo.envs import base, spaces
from jaxppo.training import distribution
from jaxppo.training import networks
from jaxppo.training import types


@struct.dataclass
class PPONetworks:
    policy_network: networks.FeedForwardNetwork
    value_network: networks.FeedForwardNetwork
    parametric_action_distribution: distribution.ParametricDistribution


@struct.dataclass
class PPONetworkParams:
    """Contains training state for the PPO Networks."""

    policy: types.Params
    value: types.Params


def make_inference_fn(ppo_networks: PPONetworks):
    """Creates params and inference function for the PPO agent."""

    def make_policy(
        params: types.PolicyParams, deterministic: bool = False, train: bool = True
    ) -> types.Policy:
        policy_network = ppo_networks.policy_network
        parametric_action_distribution = ppo_networks.parametric_action_distribution

        def policy(
            key: chex.PRNGKey, observations: types.Observation
        ) -> Tuple[types.Action, types.Extra]:
            k1, k2 = jax.random.split(key)
            logits = policy_network.apply(
                params, observations, train=train, rngs={"dropout": k1}
            )

            if deterministic:
                return ppo_networks.parametric_action_distribution.mode(logits), {}
            raw_actions = parametric_action_distribution.sample_no_postprocessing(
                logits, k2
            )
            log_prob = parametric_action_distribution.log_prob(logits, raw_actions)
            postprocessed_actions = parametric_action_distribution.postprocess(
                raw_actions
            )
            return postprocessed_actions, {
                "log_prob": log_prob,
                "raw_action": raw_actions,
                "distribution_params": logits,
            }

        return policy

    return make_policy


def make_ppo_networks(
    observation_shape: base.ObservationShape,
    action_space: spaces.Space,
    policy_hidden_layer_sizes: Sequence[int] = (32,) * 2,
    value_hidden_layer_sizes: Sequence[int] = (256,) * 3,
    activation: networks.ActivationFn = linen.swish,
) -> PPONetworks:
    """Make PPO networks."""
    parametric_action_distribution = distribution.CategoricalDistribution(
        event_size=action_space.n
    )
    policy_network = networks.make_policy_network(
        action_space=action_space,
        obs_shape=observation_shape,
        hidden_layer_sizes=policy_hidden_layer_sizes,
        activation=activation,
    )
    value_network = networks.make_value_network(
        observation_shape,
        hidden_layer_sizes=value_hidden_layer_sizes,
        activation=activation,
    )

    return PPONetworks(
        policy_network=policy_network,
        value_network=value_network,
        parametric_action_distribution=parametric_action_distribution,
    )


def make_ppo_networks_encoder(
    observation_shape: base.ObservationShape,
    action_space: spaces.Space,
    policy_num_heads: int = 2,
    value_num_heads: int = 2,
    policy_feedforward_sizes: Sequence[int] = (256,),
    value_feedforward_sizes: Sequence[int] = (256,),
    policy_dropout_prob: float = 0,
    value_dropout_prob: float = 0,
    policy_num_layers: int = 1,
    value_num_layers: int = 1,
    policy_tokenization_sizes: Sequence[int] = (16,),
    value_tokenization_sizes: Sequence[int] = (16,),
) -> PPONetworks:
    """Make PPO networks."""
    # --- parametric action distribution ---
    if isinstance(action_space, spaces.Discrete):
        parametric_action_distribution = distribution.CategoricalDistribution(
            event_size=action_space.n
        )
    else:
        # Tuple[Discrete, Discrete, ...] → factorized distribution
        parametric_action_distribution = distribution.FactorizedCategoricalDistribution(
            event_sizes=[sp.n for sp in action_space.spaces]
        )

    # --- Networks ---
    policy_network = networks.make_policy_network_encoder(
        action_space=action_space,
        obs_shape=observation_shape,
        num_heads=policy_num_heads,
        feedforward_sizes=policy_feedforward_sizes,
        dropout_prob=policy_dropout_prob,
        num_layers=policy_num_layers,
        tokenization_sizes=policy_tokenization_sizes,
    )

    value_network = networks.make_value_network_encoder(
        observation_shape,
        num_heads=value_num_heads,
        feedforward_sizes=value_feedforward_sizes,
        dropout_prob=value_dropout_prob,
        num_layers=value_num_layers,
        tokenization_sizes=value_tokenization_sizes,
    )

    return PPONetworks(
        policy_network=policy_network,
        value_network=value_network,
        parametric_action_distribution=parametric_action_distribution,
    )
