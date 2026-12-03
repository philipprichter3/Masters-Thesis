"""Generic utilities."""

import logging

import jax


def log_info(msg):
    """Logs `msg` (logger "jaxppo", level INFO) only in the main process.

    To see the messages, e.g. `logging.basicConfig(level=logging.INFO)`.
    """
    if jax.process_index() == 0:
        logging.getLogger("jaxppo").info(msg)


def format_time(seconds):
    """Format seconds in human readable format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    # Create the formatted string
    return f"{hours}:{minutes:02d}:{secs:02.0f}"
