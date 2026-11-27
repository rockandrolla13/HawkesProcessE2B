"""Functions extracted from the investigation notebook."""

from __future__ import annotations

import logging
import sys

import matplotlib.pyplot as plt
import seaborn as sns


# Cell 1: imports, logging, and plotting defaults.


LOGGER_NAME = "hawkes_demo"
FIGURE_DPI = 110
FIGURE_SIZE = (11.0, 4.2)


def configure_logging() -> logging.Logger:
    """
    Create the notebook logger.

    The format carries no clock time so that re-running the notebook produces
    byte-identical log output, which keeps the reproducibility check simple.

    :return: Logger used by every cell for observability messages.
    """
    notebook_logger = logging.getLogger(LOGGER_NAME)
    notebook_logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    notebook_logger.addHandler(handler)
    notebook_logger.setLevel(logging.INFO)
    notebook_logger.propagate = False
    return notebook_logger


def configure_plotting() -> None:
    """
    Apply the seaborn theme and shared matplotlib defaults so every figure has the same look.

    :return: None.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.figsize": FIGURE_SIZE,
            "figure.dpi": FIGURE_DPI,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

logger = configure_logging()
