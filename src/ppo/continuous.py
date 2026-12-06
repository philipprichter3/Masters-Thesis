"""Continuous action extension of the supplied jaxppo network/distribution API."""
import distrax
import jax
import jax.numpy as jnp
from flax import linen as nn

from jaxppo.training import networks
from jaxppo.training.distribution import ParametricDistribution
from jaxppo.training.ppo.networks import PPONetworks


class SquashedGaussian(ParametricDistribution):

    def __init__(self, low, high):

        self.mid = jnp.asarray((high + low) / 2)
        self.scale = jnp.asarray((high - low) / 2)

        super().__init__(2 * len(low), event_ndims=1)

    def create_dist(self, parameters):

        #get mean and log_std from actor output

        mean, log_std = jnp.split(
            parameters, 
            2, 
            axis=-1
        )

        #sample the resulting distribution for some unprocessed action 

        return distrax.Normal(
            mean, 
            jnp.exp(jnp.clip(log_std, 5., 2.))
        )

    def postprocess(self, raw):

        #given some unprocessed action, remap to tanh function (strictly [min_u, max_u])

        return self.mid + self.scale * jnp.tanh(raw)

    def mode(self, parameters):

        return self.postprocess(
            self.create_dist(parameters).mode()
        )

    def entropy(self, parameters, seed):

        dist = self.create_dist(parameters)
        raw = dist.sample(seed=seed)
        jac = jnp.log(self.scale) + 2 * (jnp.log(2.) - raw - jax.nn.softplus(-2 * raw))

        return jnp.sum(dist.entropy() + jac, axis=-1)

def make_networks(obs_shape, action_space, hidden_sizes):

    #squashed gaussian action distribution

    dist = SquashedGaussian(
        action_space.low, 
        action_space.high
    )

    #actor NN is created

    module = networks.MLP(
        tuple(hidden_sizes) + (dist.param_size,), 
        activation=nn.swish
    )

    policy = networks.FeedForwardNetwork(
        init=lambda key: module.init(key, jnp.zeros((1,) + obs_shape)),
        apply=lambda params, obs, **kwargs: module.apply(params, obs)
    )

    #critic NN is created

    value = networks.make_value_network(
        obs_shape, 
        hidden_sizes, 
        activation=nn.swish
    )

    #group policy and critic NNs, return

    return PPONetworks(
        policy, 
        value, 
        dist
    )
