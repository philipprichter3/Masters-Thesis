"""Training types.

Code with slight modifications taken from [brax](https://github.com/google/brax/blob/main/brax/training/types.py)

Note: `typing.Protocol` defines structural types: any callable with a matching
signature is accepted, without inheriting from the protocol class.
"""

from collections.abc import Mapping
from typing import Any, NamedTuple, Protocol, TypeAlias, TypeVar

import chex
import jax
from jax.typing import ArrayLike

from jaxppo.envs import spaces
from jaxppo.envs.base import Action, Observation, Reward

Array: TypeAlias = jax.Array
Params: TypeAlias = Any
Metrics: TypeAlias = Mapping[str, Array]
Extra: TypeAlias = Mapping[str, Any]
PolicyParams: TypeAlias = Params
NetworkType = TypeVar("NetworkType")


class Transition(NamedTuple):
    """Container for a transition."""

    observation: Observation
    action: Action
    reward: Reward
    discount: ArrayLike
    next_observation: Observation
    extras: Mapping[str, Any] = dict()


class Policy(Protocol):
    def __call__(
        self,
        key: chex.PRNGKey,
        observations: Observation,
    ) -> tuple[Action, Extra]: ...


class NetworkFactory(Protocol[NetworkType]):
    def __call__(
        self,
        observation_shape: tuple,
        action_space: spaces.Space,
    ) -> NetworkType: ...
