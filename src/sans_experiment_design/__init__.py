"""SANS Experiment Design package.

Simulation and Fisher-information experiment design for nonmagnetic SANS.
"""

from sans_experiment_design.core.config import (
    ContrastConfig,
    InstrumentConfig,
    MeasurementConfig,
    TimeSegment,
)
from sans_experiment_design.fisher.derivatives import (
    finite_difference_step,
    parameter_derivatives,
)
from sans_experiment_design.fisher.matrix import (
    fisher_channel_poisson,
    fisher_matrix_for_config,
)
from sans_experiment_design.optimization.allocations import (
    build_contrast_configurations,
    compositions,
    optimise_allocations,
    simulate_best_data,
)
from sans_experiment_design.optimization.scoring import (
    covariance_from_fisher,
    score_design,
)
from sans_experiment_design.simulation.model import (
    build_q_grid,
    evaluate_model,
    flux_profile,
    simulate_counts,
    to_data1d,
)

__version__ = "0.1.0"

__all__ = [
    "ContrastConfig",
    "InstrumentConfig",
    "MeasurementConfig",
    "TimeSegment",
    "build_q_grid",
    "evaluate_model",
    "flux_profile",
    "simulate_counts",
    "to_data1d",
    "finite_difference_step",
    "parameter_derivatives",
    "fisher_channel_poisson",
    "fisher_matrix_for_config",
    "covariance_from_fisher",
    "score_design",
    "build_contrast_configurations",
    "compositions",
    "optimise_allocations",
    "simulate_best_data",
]
