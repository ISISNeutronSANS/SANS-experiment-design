"""Fisher information calculation for Poisson counting channels."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from sans_experiment_design.core.config import MeasurementConfig
from sans_experiment_design.fisher.derivatives import parameter_derivatives
from sans_experiment_design.simulation.model import build_q_grid, flux_profile


def fisher_channel_poisson(
    incident: np.ndarray,
    intensity: np.ndarray,
    d_intensity: np.ndarray,
    background: float,
    calibration_factor: float = 1.0,
) -> np.ndarray:
    """Compute local Poisson Fisher information contribution for each detector channel.

    F_k = (K * incident_k) * (dI_k / dtheta)^2 / (I_k + background)
    """
    denom = np.maximum(intensity + background, 1e-30)
    eff_incident = incident * calibration_factor
    return eff_incident * (d_intensity**2) / denom


def fisher_matrix_for_config(
    model_name: str,
    params: Dict[str, float],
    param_names: Sequence[str],
    config: MeasurementConfig,
    seconds: float,
    step_frac: float = 1e-3,
    step_abs: float = 1e-5,
    use_resolution_smearing: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Compute one configuration's Fisher information matrix contribution.

    Calculated via discrete channel summation:
        I_ij = sum_k [ K * incident_k / (I(q_k) + bkg) * (dI/dtheta_i) * (dI/dtheta_j) ]

    Args:
        model_name: sasmodels model name
        params: model parameter dictionary
        param_names: names of parameters included in the Fisher matrix
        config: measurement configuration (instrument + optional contrast)
        seconds: dwell time in seconds
        step_frac: relative step for finite differences
        step_abs: absolute step floor for finite differences
        use_resolution_smearing: whether to enable dq/q smearing

    Returns:
        (fisher_matrix, q, intensity, derivatives)
    """
    # Merge contrast settings if specified
    active_params = dict(params)
    effective_bkg = config.instrument.background
    effective_trans = config.instrument.transmission

    if config.contrast is not None:
        active_params["sld_solvent"] = config.contrast.sld_solvent
        effective_bkg = config.contrast.background
        effective_trans = config.contrast.transmission

    q = build_q_grid(config.instrument)
    dq_over_q = config.instrument.dq_over_q if use_resolution_smearing else 0.0

    intensity, derivatives = parameter_derivatives(
        model_name,
        q,
        active_params,
        param_names,
        step_frac=step_frac,
        step_abs=step_abs,
        dq_over_q=dq_over_q,
    )

    shape = flux_profile(q, config.instrument)
    incident = config.instrument.monitor_rate * config.monitor_scale * shape * seconds * effective_trans
    calib = config.instrument.calibration_factor
    eff_incident = incident * calib

    denom = np.maximum(intensity + effective_bkg, 1e-30)
    derivative_stack = np.vstack([derivatives[name] for name in param_names])
    weighted = derivative_stack / np.sqrt(denom)

    # Outer product for each channel k: [P x P x N_q]
    fisher_channels = eff_incident[np.newaxis, np.newaxis, :] * weighted[:, np.newaxis, :] * weighted[np.newaxis, :, :]

    # Discrete summation over channels (k=1..N_q)
    fisher = np.sum(fisher_channels, axis=2)

    return fisher, q, intensity, derivatives
