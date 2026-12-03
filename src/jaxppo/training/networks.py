# API inspired by [brax](https://github.com/google/brax/tree/main/brax/training/networks.py)

"""Network definitions."""

import jax
import dataclasses
import jax.numpy as jnp

from typing import Any, Callable, Sequence
from flax import linen as nn

from jaxppo.training import types
from jaxppo.envs import spaces

ActivationFn = Callable[[jnp.ndarray], jnp.ndarray]
Initializer = Callable[..., Any]


@dataclasses.dataclass
class FeedForwardNetwork:
    init: Callable[..., Any]
    apply: Callable[..., Any]


class TransformerBlock(nn.Module):
    """
    A single Transformer encoder block with self-attention followed by a
    multi-layer feed-forward MLP.
    Args:
        num_heads: Number of attention heads.
        feedforward_sizes: List of hidden layer sizes for the MLP.
        dropout_prob: Dropout probability.
    """

    num_heads: int
    feedforward_sizes: Sequence[int]
    dropout_prob: float

    @nn.compact
    def __call__(self, x, mask=None, train=True):
        embed_dim = x.shape[-1]

        residual = x
        x = nn.LayerNorm()(x)  # pre-LN https://arxiv.org/pdf/2002.04745
        # Multi-head attention: produces attention outputs of shape [*, seq_length, embed_dim]
        attn_out = nn.SelfAttention(
            num_heads=self.num_heads,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=nn.initializers.zeros,
        )(x, mask=mask)
        # attn_out = nn.Dropout(self.dropout_prob)(attn_out, deterministic=not train)
        x = residual + attn_out

        # MLP
        residual = x
        x = nn.LayerNorm()(x)

        for i, hidden_size in enumerate(self.feedforward_sizes):
            x = nn.Dense(hidden_size, name=f"ff_{i}")(x)
            x = nn.gelu(x)
            # x = nn.Dropout(self.dropout_prob)(x, deterministic=not train)

        # Final projection back to embed_dim (no activation after this)
        x = nn.Dense(embed_dim, name="ff_out")(x)
        x = nn.Dropout(self.dropout_prob)(x, deterministic=not train)

        x = residual + x

        return x


class Encoder(nn.Module):
    """
    A stack of Transformer encoder blocks producing a flattened feature
    representation from a sequence input.

    Args:
        num_heads: Number of attention heads in each block.
        feedforward_sizes: Hidden sizes for the MLP inside each block.
        dropout_prob: Dropout probability.
        num_layers: Number of Transformer blocks to apply.
        num_cls_tokens: How many cls tokens to use, if 0 no token is used.
    """

    num_heads: int
    feedforward_sizes: Sequence[int]
    dropout_prob: float
    num_layers: int = 1
    num_cls_tokens: int = 1
    tokenization_sizes: Sequence[int] = ()

    @nn.compact
    def __call__(self, x, mask=None, train=True):
        seq_len, embed_dim = x.shape[-2:]
        batch_shape = x.shape[:-2]

        for i, hidden_size in enumerate(self.tokenization_sizes):
            x = nn.Dense(
                hidden_size,
                name=f"tokenization_hidden_{i}",
            )(x)
            x = nn.gelu(x)
            embed_dim = hidden_size

        if self.num_cls_tokens:
            # CLS token
            cls = self.param(
                "cls_token",
                nn.initializers.normal(stddev=0.02),
                (self.num_cls_tokens, embed_dim),
            )

            cls_tokens = jnp.broadcast_to(
                cls, batch_shape + (self.num_cls_tokens, embed_dim)
            )  # shape: (batch_shape, 1, embed_dim)
            x = jnp.concatenate(
                [cls_tokens, x], axis=-2
            )  # shape: (batch_shape, seq_len + 1, embed_dim)

            # Update mask if provided
            # if mask is not None:
            #     cls_mask = jnp.ones((batch_size, 1), dtype=mask.dtype)
            #     mask = jnp.concatenate([cls_mask, mask], axis=1)

        for i in range(self.num_layers):
            x = TransformerBlock(
                num_heads=self.num_heads,
                feedforward_sizes=self.feedforward_sizes,
                dropout_prob=self.dropout_prob,
                name=f"block_{i}",
            )(x, mask=mask, train=train)

        x = nn.LayerNorm()(x)  # final layer norm

        if self.num_cls_tokens:
            if self.num_cls_tokens == 1:
                return x[..., 0, :]  # shape: (batch, embed_dim)
            return x[..., : self.num_cls_tokens, :]  # shape: (batch, embed_dim)
        else:
            return x.reshape(x.shape[:-2] + (-1,))


class MLP(nn.Module):
    """
    MLP (Multi-Layer Perceptron) module.
    """

    layer_sizes: Sequence[int]
    activation: ActivationFn = nn.relu
    kernel_init: Initializer = jax.nn.initializers.lecun_uniform()
    activate_final: bool = False
    bias: bool = True
    layer_norm: bool = False

    @nn.compact
    def __call__(self, data: jnp.ndarray):
        hidden = data
        for i, hidden_size in enumerate(self.layer_sizes):
            hidden = nn.Dense(
                hidden_size,
                name=f"hidden_{i}",
                kernel_init=self.kernel_init,
                use_bias=self.bias,
            )(hidden)

            if i != len(self.layer_sizes) - 1 or self.activate_final:
                hidden = self.activation(hidden)
                if self.layer_norm:
                    hidden = nn.LayerNorm()(hidden)

        return hidden


class PolicyHead(nn.Module):
    """
    Maps encoded features to action logits.

    For a Discrete action space, outputs a single logits vector.
    For a Tuple action space, outputs a list of logits heads (factorized
    action distribution).

    Args:
        action_space: A jaxppo.envs.spaces.Space instance describing the
                      action space structure (Discrete or Tuple of Discrete).
    """

    action_space: spaces.Space

    @nn.compact
    def __call__(self, x):
        if isinstance(self.action_space, spaces.Discrete):
            # Single head: standard
            logits = nn.Dense(self.action_space.n)(x)
            return logits
        else:
            # Factorized: one head per factor
            logits_list = []
            for i, subspace in enumerate(self.action_space.spaces):
                in_x = x[..., i, :]
                logits = nn.Dense(subspace.n, name=f"logits_{i}")(in_x)
                logits_list.append(logits)
            return logits_list


class ValueHead(nn.Module):
    """
    Maps encoded features to a scalar value estimate V(s). Produces an output
    of shape [..., 1].
    """

    @nn.compact
    def __call__(self, x):
        # Output a scalar value
        v = nn.Dense(1)(x)
        return v


def make_policy_network(
    action_space: spaces.Space,
    obs_shape: tuple,
    hidden_layer_sizes: Sequence[int] = (256, 256),
    activation: ActivationFn = nn.relu,
    kernel_init: Initializer = jax.nn.initializers.lecun_uniform(),
    layer_norm: bool = False,
) -> FeedForwardNetwork:
    """Creates a policy network."""
    policy_module = MLP(
        layer_sizes=list(hidden_layer_sizes) + [action_space.n],
        activation=activation,
        kernel_init=kernel_init,
        layer_norm=layer_norm,
    )

    def apply(policy_params, obs, **kwargs):
        return policy_module.apply(policy_params, obs)

    dummy_obs = jnp.zeros((1,) + obs_shape)
    return FeedForwardNetwork(
        init=lambda key: policy_module.init(key, dummy_obs), apply=apply
    )


def make_value_network(
    obs_shape: tuple,
    hidden_layer_sizes: Sequence[int] = (256, 256),
    activation: ActivationFn = nn.relu,
) -> FeedForwardNetwork:
    """Creates a policy network."""
    value_module = MLP(
        layer_sizes=list(hidden_layer_sizes) + [1],
        activation=activation,
        kernel_init=jax.nn.initializers.lecun_uniform(),
    )

    def apply(value_params, obs, **kwargs):
        return jnp.squeeze(value_module.apply(value_params, obs), axis=-1)

    dummy_obs = jnp.zeros((1,) + obs_shape)
    return FeedForwardNetwork(
        init=lambda key: value_module.init(key, dummy_obs), apply=apply
    )


def make_policy_network_encoder(
    action_space: spaces.Space,
    obs_shape: tuple,
    num_heads: int = 2,
    feedforward_sizes: Sequence[int] = (256,),
    dropout_prob: float = 0,
    num_layers: int = 1,
    tokenization_sizes: Sequence[int] = (),
) -> FeedForwardNetwork:
    """
    Builds a policy network consisting of:
      (1) a Transformer-based encoder, and
      (2) a policy head that outputs logits for a (possibly factorized)
          action space.

    Returns:
        FeedForwardNetwork:
            - init(rng): initializes encoder and head parameters
            - apply(policy_params, obs, **kwargs): computes logits
              given observations
    """
    policy_module = Encoder(
        num_heads=num_heads,
        # out_dim=action_size,
        feedforward_sizes=feedforward_sizes,
        dropout_prob=dropout_prob,
        num_layers=num_layers,
        num_cls_tokens=len(action_space.shape),
        tokenization_sizes=tokenization_sizes,
    )
    policy_head = PolicyHead(action_space)

    def apply(policy_params, obs, **kwargs):
        z = policy_module.apply(policy_params["encoder"], obs, **kwargs)
        return policy_head.apply(policy_params["head"], z)

    dummy_obs = jnp.zeros((1,) + obs_shape)

    def init_fn(rng):
        rng_encoder, rng_head = jax.random.split(rng)
        encoder_params = policy_module.init(rng_encoder, dummy_obs)
        encoder_out = policy_module.apply(encoder_params, dummy_obs)
        head_params = policy_head.init(rng_head, encoder_out)
        return {"encoder": encoder_params, "head": head_params}

    return FeedForwardNetwork(init=init_fn, apply=apply)


def make_value_network_encoder(
    obs_shape: tuple,
    num_heads: int = 2,
    feedforward_sizes: Sequence[int] = (256,),
    dropout_prob: float = 0,
    num_layers: int = 1,
    tokenization_sizes: Sequence[int] = (),
) -> FeedForwardNetwork:
    """
    Builds a value network consisting of:
      (1) a Transformer-based encoder, and
      (2) a value head producing a scalar estimate V(s).

    Returns:
        FeedForwardNetwork:
            - init(rng): initializes encoder and head parameters
            - apply(value_params, obs, **kwargs): computes scalar
              value predictions
    """
    value_module = Encoder(
        num_heads=num_heads,
        feedforward_sizes=feedforward_sizes,
        dropout_prob=dropout_prob,
        num_layers=num_layers,
        tokenization_sizes=tokenization_sizes,
    )
    value_head = ValueHead()

    def apply(value_params, obs, **kwargs):
        z = value_module.apply(value_params["encoder"], obs, **kwargs)
        v = value_head.apply(value_params["head"], z)
        return jnp.squeeze(v, axis=-1)

    dummy_obs = jnp.zeros((1,) + obs_shape)

    def init_fn(rng):
        rng_encoder, rng_head = jax.random.split(rng)
        encoder_params = value_module.init(rng_encoder, dummy_obs)
        encoder_out = value_module.apply(encoder_params, dummy_obs)
        head_params = value_head.init(rng_head, encoder_out)
        return {"encoder": encoder_params, "head": head_params}

    return FeedForwardNetwork(init=init_fn, apply=apply)
