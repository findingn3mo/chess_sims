"""Bayesian trait-weight inference and multi-step Monte Carlo projection."""

from .core import (
    BeliefState,
    CrossroadsModel,
    DecisionModel,
    ParticleFilter,
    PosteriorSummary,
    Projection,
    entropy_bits,
    systematic_resample,
    wilson_interval,
)

__all__ = [
    "BeliefState",
    "CrossroadsModel",
    "DecisionModel",
    "ParticleFilter",
    "PosteriorSummary",
    "Projection",
    "entropy_bits",
    "systematic_resample",
    "wilson_interval",
]
