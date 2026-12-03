"""Environments and wrappers.

An environment subclasses `Env` (see `base.py`) and implements a pure-JAX
`reset(key)` and `step(key, state, action)`, so that it can be `jit`-ed and
`vmap`-ed. `CartPole` is a minimal, commented example.
"""

from jaxppo.envs import spaces
from jaxppo.envs.base import (
    Action,
    Done,
    Env,
    Info,
    Observation,
    Reward,
    State,
    Wrapper,
)
from jaxppo.envs.cartpole import CartPole
from jaxppo.envs.wrappers import training

__all__ = [
    "Action",
    "CartPole",
    "Done",
    "Env",
    "Info",
    "Observation",
    "Reward",
    "State",
    "Wrapper",
    "spaces",
    "training",
]
