"""Application workflow settings."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AutoLabelSettings:
    """Configure label suggestion behavior."""

    enabled: bool
    auto_accept: float
    review_minimum: float
    reject_below: float
    class_thresholds: dict[int, float]


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    """Configure bounded processing behavior."""

    batch_size: int
    fail_fast: bool
