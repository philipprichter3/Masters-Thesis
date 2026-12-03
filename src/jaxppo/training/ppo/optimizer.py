"""Optimizers for PPO."""

from typing import Any, Dict, Optional, Union

import optax


def create_optimizer(
    learning_rate_schedule: Optional[Union[str, Dict[str, Any]]],
    learning_rate: float,
    total_steps: int,
):
    """Creates an Adam optimizer with an (optional) learning-rate schedule.

    Args:
        learning_rate_schedule: `None`, the name of a schedule, or a dict
            `{"type": <name>, **options}`. Available schedules and their options
            (fractions are relative to `total_steps`):
              - "none": constant learning rate.
              - "linear": `end_factor` (0), `transition_fraction` (1),
                `transition_begin_fraction` (0).
              - "exponential": `decay_rate` (0.9), `transition_fraction` (0.1),
                `transition_begin_fraction` (0), `end_value` (0).
              - "warmup_cosine_decay": `init_factor` (0.01), `end_factor` (0.01),
                `warmup_fraction` (0.05).
              - "warmup_constant_schedule": `init_factor` (0.01),
                `warmup_fraction` (0.05).
        learning_rate: Base (peak) learning rate.
        total_steps: Total number of optimizer steps of the training.

    Returns:
        The optax optimizer and the learning-rate schedule.
    """
    # Parse the schedule input
    if isinstance(learning_rate_schedule, str):
        lr_schedule = learning_rate_schedule
        schedule_config = {}
    elif isinstance(learning_rate_schedule, dict):
        lr_schedule = learning_rate_schedule.get("type", "none")
        schedule_config = {
            k: v for k, v in learning_rate_schedule.items() if k != "type"
        }
    else:
        lr_schedule = "none"
        schedule_config = {}

    if lr_schedule == "none":
        schedule = optax.constant_schedule(learning_rate)
    elif lr_schedule == "linear":
        end_factor = schedule_config.get("end_factor", 0)
        transition_fraction = schedule_config.get("transition_fraction", 1)
        transition_begin_fraction = schedule_config.get("transition_begin_fraction", 0)
        schedule = optax.linear_schedule(
            init_value=learning_rate,
            end_value=end_factor,
            transition_steps=int(transition_fraction * total_steps),
            transition_begin=int(transition_begin_fraction * total_steps),
        )
    elif lr_schedule == "exponential":
        decay_rate = schedule_config.get("decay_rate", 0.9)
        transition_fraction = schedule_config.get("transition_fraction", 0.1)
        transition_begin_fraction = schedule_config.get("transition_begin_fraction", 0)
        end_value = schedule_config.get("end_value", 0)
        schedule = optax.exponential_decay(
            init_value=learning_rate,
            transition_steps=int(transition_fraction * total_steps),
            transition_begin=int(transition_begin_fraction * total_steps),
            decay_rate=decay_rate,
            end_value=end_value,
        )
    elif lr_schedule == "warmup_cosine_decay":
        init_factor = schedule_config.get("init_factor", 0.01)
        end_factor = schedule_config.get("end_factor", 0.01)
        warmup_fraction = schedule_config.get("warmup_fraction", 0.05)
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=init_factor * learning_rate,
            peak_value=learning_rate,
            end_value=end_factor * learning_rate,
            warmup_steps=int(warmup_fraction * total_steps),
            decay_steps=total_steps,
        )
    elif lr_schedule == "warmup_constant_schedule":
        init_factor = schedule_config.get("init_factor", 0.01)
        warmup_fraction = schedule_config.get("warmup_fraction", 0.05)
        schedule = optax.warmup_constant_schedule(
            init_value=init_factor * learning_rate,
            peak_value=learning_rate,
            warmup_steps=int(warmup_fraction * total_steps),
        )
    else:
        raise ValueError("Invalid 'learning_rate_schedule' type.")

    optimizer = optax.inject_hyperparams(optax.adam)(learning_rate=schedule)

    return optimizer, schedule

