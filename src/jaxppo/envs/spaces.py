"""
Spaces module for Jittable State and Action Spaces
---------------------------------------------------

This module provides minimal implementations of jittable spaces inspired by
[gymnax](https://github.com/RobertTLange/gymnax). These spaces include:
- `Discrete`: For discrete, categorical state or action spaces.
- `Box`: For continuous array-shaped state or action spaces.
- `Dict`: For composite spaces combining other simpler spaces.

These classes are designed to work seamlessly with JAX and chex, enabling
efficient sampling and compatibility with differentiable programming.

Classes:
--------
- `Space`: Base class for all spaces.
- `Discrete`: Categorical discrete space class.
- `Box`: Continuous multidimensional space with defined bounds.
- `Dict`: Composite space composed of simpler subspaces.
"""

import collections
from collections.abc import Sequence
from typing import Any

import chex
import jax
import jax.numpy as jnp


class Space:
    """
    Abstract base class for all spaces.

    Attributes:
    -----------
    - No common attributes; subclasses define their own state or action space properties.

    Methods:
    --------
    - `sample(rng: chex.PRNGKey) -> chex.Array`: Sample a random element from the space.
    - `contains(x: Any) -> bool`: Check if a given object lies within the space.
    """

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        raise NotImplementedError

    def contains(self, x: int) -> Any:
        raise NotImplementedError

class Tuple(Space):
    """
    Space representing a tuple of spaces (e.g., factorized action space).

    Attributes:
    -----------
    - spaces: Sequence of Space instances.
    """

    def __init__(self, spaces: Sequence):
        self.spaces = spaces
        self.shape = tuple(s.shape for s in spaces)
        self.dtype = tuple(s.dtype for s in spaces)

    def sample(self, rng: chex.PRNGKey):
        """
        Sample each component independently.
        rng should be split for each subspace.
        """
        rngs = jax.random.split(rng, len(self.spaces))
        return tuple(space.sample(r) for space, r in zip(self.spaces, rngs))

    def contains(self, x):
        """
        Check that x is a tuple and each element is valid in its subspace.
        """
        if not isinstance(x, tuple) or len(x) != len(self.spaces):
            return False
        return all(space.contains(xi) for space, xi in zip(self.spaces, x))


class Discrete(Space):
    """
    Space representing a finite number of discrete categories.

    Attributes:
    -----------
    - `n (int)`: Number of categories (size of the space).
    - `shape (tuple)`: Shape of the space (empty for discrete spaces).
    - `dtype (jnp.dtype)`: Data type of sampled elements (default: int32).

    Methods:
    --------
    - `sample(rng: chex.PRNGKey) -> jax.Array`: Uniformly sample a random category.
    - `contains(x: int) -> jnp.ndarray`: Check if the value is a valid category.
    """

    def __init__(self, num_categories: int):
        assert num_categories >= 0
        self.n = num_categories
        self.shape = ()
        self.dtype = jnp.int32

    def sample(self, rng: chex.PRNGKey) -> jax.Array:
        """Uniformly sample a random category from the space."""
        return jax.random.randint(
            rng, shape=self.shape, minval=0, maxval=self.n
        ).astype(self.dtype)

    def contains(self, x: int) -> jnp.ndarray:
        """Check if the given value is within the valid range of the space."""
        range_cond = jnp.logical_and(x >= 0, x < self.n)
        return range_cond


class Box(Space):
    """
    Space representing a multidimensional array with continuous values.

    Attributes:
    -----------
    - `low (Union[jnp.ndarray, float])`: Lower bounds for each dimension.
    - `high (Union[jnp.ndarray, float])`: Upper bounds for each dimension.
    - `shape (Any)`: Shape of the array.
    - `dtype (jnp.dtype)`: Data type of the elements (default: float32).

    Methods:
    --------
    - `sample(rng: chex.PRNGKey) -> chex.Array`: Uniformly sample values within bounds.
    - `contains(x: Any) -> jnp.ndarray`: Check if the given array is within bounds.
    """

    def __init__(
        self,
        low: jnp.ndarray | float,
        high: jnp.ndarray | float,
        shape: Any,  # Tuple[int],
        dtype: jnp.dtype = jnp.float32,
    ):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        """Uniformly sample a random array within the space's bounds."""
        return jax.random.uniform(
            rng, shape=self.shape, minval=self.low, maxval=self.high
        ).astype(self.dtype)

    def contains(self, x: int) -> jnp.ndarray:
        """Check if the given array lies within the space's bounds."""
        range_cond = jnp.logical_and(jnp.all(x >= self.low), jnp.all(x <= self.high))
        return range_cond


class Dict(Space):
    """
    Space representing a dictionary of subspaces.

    This is useful for combining multiple spaces into a single composite space.

    Attributes:
    -----------
    - `spaces (collections.OrderedDict)`: A dictionary of subspaces keyed by their names.
    - `num_spaces (int)`: Number of subspaces.

    Methods:
    --------
    - `sample(rng: chex.PRNGKey) -> collections.OrderedDict`: Sample from all subspaces.
    - `contains(x: Any) -> bool`: Check if a dictionary of values conforms to the subspaces.
    """

    def __init__(self, spaces: Any):  # Dict[Any, Space]):
        self.spaces = spaces
        self.num_spaces = len(spaces)

    def sample(self, rng: chex.PRNGKey) -> Any:  # Dict:
        """Sample randomly from all subspaces using a split PRNG key."""
        key_split = jax.random.split(rng, self.num_spaces)
        return collections.OrderedDict(
            [
                (k, self.spaces[k].sample(key_split[i]))
                for i, k in enumerate(self.spaces)
            ]
        )

    def contains(self, x: int) -> bool:
        """Check if the given dictionary of objects lies within the space."""
        # Check for each space individually
        out_of_space = 0
        for k, space in self.spaces.items():
            out_of_space += 1 - space.contains(getattr(x, k))
        return out_of_space == 0
