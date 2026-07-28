"""Structured application logging."""

import logging


def configure_logs(level: str) -> None:
    """Configure required timestamped component logging."""

    logging.basicConfig(
        level=getattr(logging, level),
        format=("[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(name)s] %(message)s"),
        datefmt="%Y-%m-%d] [%H:%M:%S",
    )
