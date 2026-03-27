"""
Structured logging setup.

Configures both console and file handlers with a consistent format.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_CONFIGURED = False


def setup_logging(
    log_dir: Optional[str] = None,
    experiment_name: str = "experiment",
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Configure the root logger with console + optional file output.

    Returns the root logger for convenience.
    """
    global _CONFIGURED

    logger = logging.getLogger()
    logger.setLevel(level)

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not _CONFIGURED:
        # Console handler
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(level)
        console.setFormatter(fmt)
        logger.addHandler(console)

        # File handler (optional)
        if log_dir is not None:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_path / f"{experiment_name}.log", encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(fmt)
            logger.addHandler(fh)

        _CONFIGURED = True

    return logger
