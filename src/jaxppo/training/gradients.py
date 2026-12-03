# This file includes code from the Brax library.
# Source: https://github.com/google/brax/blob/main/brax/training/gradients.py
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
"""Brax training gradient utility functions."""

from collections.abc import Callable
from typing import Any

import jax
import optax


def loss_and_pgrad(
    loss_fn: Callable[..., tuple[jax.Array, Any]],
    axis_name: str | None = None,
    has_aux: bool = False,
):
    """Calculates the loss and its gradient for a given function.
    Optionally applies jax.lax.pmean to synchronize gradients across devices.

    Args:
        loss_fn: The loss function.
        pmap_axis_name: If relevant, the name of the axis to synchronize gradients.
        has_aux: Whether the loss_fn has auxiliary data.

    Returns:
        A function that calculates the loss and gradient.
    """
    g = jax.value_and_grad(loss_fn, has_aux=has_aux)

    def h(*args, **kwargs):
        value, grad = g(*args, **kwargs)
        return value, jax.lax.pmean(grad, axis_name=axis_name)

    return g if axis_name is None else h


def gradient_update_fn(
    loss_fn: Callable[..., tuple[jax.Array, Any]],
    optimizer: optax.GradientTransformation,
    axis_name: str | None = None,
    has_aux: bool = False,
):
    """Wrapper of the loss function that apply gradient updates.

    Args:
        loss_fn: The loss function.
        optimizer: The optimizer to apply gradients.
        axis_name: If relevant, the name of the pmap axis to synchronize gradients.
        has_aux: Whether the loss_fn has auxiliary data.

    Returns:
        A function that takes the same arguments as the loss function plus the
        optimizer state. The output of this function is the loss, the new
        parameter, and the new optimizer state.
    """
    loss_and_pgrad_fn = loss_and_pgrad(loss_fn, axis_name=axis_name, has_aux=has_aux)

    def f(*args, optimizer_state):
        value, grads = loss_and_pgrad_fn(*args)
        params_update, optimizer_state = optimizer.update(grads, optimizer_state)
        params = optax.apply_updates(args[0], params_update)
        return value, params, optimizer_state

    return f
