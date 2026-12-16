"""Numerical differentiation routines for SANS models."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from sans_experiment_design.simulation.model import evaluate_model


# Parameters that are physically required to remain strictly positive
STRICTLY_POSITIVE_PARAMS = frozenset({"radius", "length", "thickness", "scale", "rg", "d_factor"})


def finite_difference_step(value: float, step_frac: float = 1e-3, step_abs: float = 1e-5) -> float:
    """Return a numerically stable step size for central finite differences."""
    return max(abs(value) * step_frac, step_abs)


def parameter_derivatives(
    model_name: str,
    q: np.ndarray,
    params: Dict[str, float],
    param_names: Sequence[str],
    step_frac: float = 1e-3,
    step_abs: float = 1e-5,
    dq_over_q: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute central finite-difference derivatives dI(q)/dtheta_i for specified parameters.

    Correctly supports parameters that can be zero or negative (such as SLDs and contrasts)
    without corrupting the backward step, while enforcing positivity bounds for strictly
    positive geometric dimensions.
    """
    intensity = evaluate_model(model_name, q, params, dq_over_q=dq_over_q)
    derivatives: Dict[str, np.ndarray] = {}

    for param_name in param_names:
        value = float(params[param_name])
        step = finite_difference_step(value, step_frac, step_abs)

        val_plus = value + step
        if param_name in STRICTLY_POSITIVE_PARAMS and value > 0:
            val_minus = max(value - step, 1e-12)
        else:
            val_minus = value - step

        params_plus = dict(params)
        params_minus = dict(params)
        params_plus[param_name] = val_plus
        params_minus[param_name] = val_minus

        i_plus = evaluate_model(model_name, q, params_plus, dq_over_q=dq_over_q)
        i_minus = evaluate_model(model_name, q, params_minus, dq_over_q=dq_over_q)
        denominator = val_plus - val_minus

        derivatives[param_name] = (i_plus - i_minus) / denominator

    return intensity, derivatives
