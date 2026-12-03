"""Parametric action distributions (discrete actions).

Adapted from [brax](https://github.com/google/brax/blob/main/brax/training/distribution.py),
using distrax distributions.
"""

import abc
from collections.abc import Sequence
from typing import Any

import distrax
import jax
import jax.numpy as jnp

from jaxppo.training import types


class ParametricDistribution(abc.ABC):
    """Parametric (action) distribution."""

    def __init__(
        self,
        param_size: int,
        bijector: distrax.Bijector | None = None,
        event_ndims: int = 0,
        reparametrizable: bool = True,
    ):
        """Initialize parametric distribution.

        Args:
            param_size: Size of the parameters for the distribution
            bijector: Distrax bijector applied after sampling (e.g., distrax.Tanh())
            event_ndims: Rank of the distribution sample (0 for scalar, 1 for vector)
            reparametrizable: Whether the distribution is reparametrizable
        """
        self._param_size = param_size
        self._bijector = bijector  # Can be None for no transformation
        self._event_ndims = event_ndims
        self._reparametrizable = reparametrizable
        assert event_ndims in [0, 1]

    @abc.abstractmethod
    def create_dist(self, parameters: types.Array) -> distrax.Distribution:
        """Creates Distrax distribution from parameters."""

    @property
    def param_size(self) -> int:
        return self._param_size

    @property
    def reparametrizable(self) -> bool:
        return self._reparametrizable

    def postprocess(self, event: types.Array) -> types.Array:
        """Apply bijector transformation."""
        if self._bijector is None:
            return event
        return self._bijector.forward(event)

    def inverse_postprocess(self, event: types.Array) -> types.Array:
        """Apply inverse bijector transformation."""
        if self._bijector is None:
            return event
        return self._bijector.inverse(event)

    def sample_no_postprocessing(
        self, parameters: types.Array, seed: Any
    ) -> types.Array:
        """Sample from base distribution without postprocessing."""
        return self.create_dist(parameters).sample(seed=seed)

    def sample(self, parameters: types.Array, seed: Any) -> types.Array:
        """Sample from the postprocessed distribution."""
        return self.postprocess(self.sample_no_postprocessing(parameters, seed))

    def mode(self, parameters: types.Array) -> types.Array:
        """Return mode of the postprocessed distribution."""
        return self.postprocess(self.create_dist(parameters).mode())

    def log_prob(self, parameters: types.Array, actions: types.Array) -> types.Array:
        """Compute log probability of actions."""
        base_dist = self.create_dist(parameters)

        if self._bijector is None:
            # No transformation needed
            log_probs = base_dist.log_prob(actions)
        else:
            # Create transformed distribution using Distrax
            transformed_dist = distrax.Transformed(
                distribution=base_dist, bijector=self._bijector
            )
            log_probs = transformed_dist.log_prob(actions)

        # Sum over action dimensions if needed
        if self._event_ndims == 1:
            log_probs = jnp.sum(log_probs, axis=-1)

        return log_probs

    def entropy(self, parameters: types.Array, seed: Any) -> types.Array:
        """Return entropy of the distribution."""
        base_dist = self.create_dist(parameters)

        if self._bijector is None:
            # No transformation needed
            entropy = base_dist.entropy()
        else:
            # For transformed distributions, we can use Distrax's entropy calculation
            transformed_dist = distrax.Transformed(
                distribution=base_dist, bijector=self._bijector
            )
            entropy = transformed_dist.entropy()

        # Sum over action dimensions if needed
        if self._event_ndims == 1:
            entropy = jnp.sum(entropy, axis=-1)

        return entropy

    def kl_divergence(
        self, old_parameters: types.Array, new_parameters: types.Array
    ) -> jax.Array:
        """Compute KL divergence KL(old_dist || new_dist)."""
        old_base_dist = self.create_dist(old_parameters)
        new_base_dist = self.create_dist(new_parameters)

        if self._bijector is None:
            # No transformation needed - use base distributions directly
            kl_div = old_base_dist.kl_divergence(new_base_dist)
        else:
            # Create transformed distributions
            old_transformed_dist = distrax.Transformed(
                distribution=old_base_dist, bijector=self._bijector
            )
            new_transformed_dist = distrax.Transformed(
                distribution=new_base_dist, bijector=self._bijector
            )
            kl_div = old_transformed_dist.kl_divergence(new_transformed_dist)

        # Sum over action dimensions if needed
        if self._event_ndims == 1:
            kl_div = jnp.sum(kl_div, axis=-1)

        return kl_div


class CategoricalDistribution(ParametricDistribution):
    """Categorical distribution implementation for discrete actions."""

    def __init__(self, event_size: int):
        # event_size is the number of discrete actions
        # No bijector needed for discrete actions, event_ndims=0 for scalar output
        super().__init__(
            event_size, bijector=None, event_ndims=0, reparametrizable=False
        )
        self._event_size = event_size

    def create_dist(self, parameters: types.Array) -> distrax.Distribution:
        """Create categorical distribution from logits."""
        return distrax.Categorical(logits=parameters)


class FactorizedCategoricalDistribution(ParametricDistribution):
    """Factorized categorical distribution for a tuple of discrete actions."""

    def __init__(self, event_sizes: Sequence[int]):
        """
        Args:
            event_sizes: list of integers, each specifying the number of categories
                         for the corresponding action factor.
        """
        self.event_sizes = jnp.array(event_sizes)
        self.n_factors = len(event_sizes)

        # Param size is sum of all logits sizes
        param_size = sum(event_sizes)
        super().__init__(param_size=param_size, event_ndims=0, reparametrizable=False)

    def create_dist(self, parameters: types.Array) -> Sequence[distrax.Categorical]:
        """
        Split the flat parameter vector into factor-specific logits,
        and create one Categorical per factor.
        """
        # `parameters` is a list of logits, one per factor (see `PolicyHead`).
        return [distrax.Categorical(logits=logits) for logits in parameters]

    def sample_no_postprocessing(
        self, parameters: types.Array, seed: Any
    ) -> types.Array:
        rngs = jax.random.split(seed, self.n_factors)
        dists = self.create_dist(parameters)
        samples = [d.sample(seed=rng) for d, rng in zip(dists, rngs)]
        return jnp.stack(samples, axis=-1)  # shape [..., n_factors]

    def log_prob(self, parameters: types.Array, actions: types.Array) -> types.Array:
        """
        Compute log probability of a batch of actions.
        `actions` should have shape [..., n_factors]
        """
        dists = self.create_dist(parameters)
        log_probs = [d.log_prob(actions[..., i]) for i, d in enumerate(dists)]
        return jnp.sum(jnp.stack(log_probs, axis=-1), axis=-1)

    def entropy(self, parameters: types.Array, seed: Any) -> types.Array:
        dists = self.create_dist(parameters)
        entropies = [d.entropy() for d in dists]
        return jnp.sum(jnp.stack(entropies, axis=-1), axis=-1)

    def mode(self, parameters: types.Array) -> types.Array:
        dists = self.create_dist(parameters)
        modes = [d.mode() for d in dists]
        return jnp.stack(modes, axis=-1)

    def kl_divergence(
        self, old_parameters: types.Array, new_parameters: types.Array
    ) -> jax.Array:
        old_dists = self.create_dist(old_parameters)
        new_dists = self.create_dist(new_parameters)
        kls = [old_d.kl_divergence(new_d) for old_d, new_d in zip(old_dists, new_dists)]
        return jnp.sum(jnp.stack(kls, axis=-1), axis=-1)

