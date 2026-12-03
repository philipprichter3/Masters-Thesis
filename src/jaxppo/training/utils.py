"""Logging helpers for training."""

from collections.abc import Mapping

import jax
from tabulate import tabulate

from jaxppo.utils import format_time, log_info


def log_metrics(metrics: Mapping[str, jax.Array]):
    """Logs training and evaluation metrics as a table."""
    # List to store all metrics
    combined_stats = []

    # Add Training Stats header
    combined_stats.append(["--- Training Stats ---", ""])

    # Add Training Stats
    for key, value in metrics.items():
        if key.startswith("training"):
            key = key.replace("training/", "")
            if "time" in key:
                value = format_time(value)
            if "sps" in key:
                value = int(value)
            combined_stats.append([key, value])

    # Add Evaluation Stats header
    combined_stats.append(["--- Evaluation Stats ---", ""])

    # Add Evaluation Stats
    for key, value in metrics.items():
        if key.startswith("eval"):
            key = key.replace("eval/", "")
            if "time" in key:
                value = format_time(value)
            if "sps" in key:
                value = int(value)
            combined_stats.append([key, value])

    # Log combined table
    log_info(tabulate(combined_stats))
