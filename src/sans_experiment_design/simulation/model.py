"""Forward simulation routines for nonmagnetic SANS using sasmodels and sasdata."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from sasdata.dataloader.data_info import Data1D
from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel

from sans_experiment_design.core.config import InstrumentConfig, TimeSegment


def build_q_grid(config: InstrumentConfig) -> np.ndarray:
    """Return geometric Q spacing similar to typical SANS data reductions."""
    if config.q_min <= 0 or config.q_max <= 0:
        raise ValueError(f"Q bounds must be positive, got q_min={config.q_min}, q_max={config.q_max}")
    if config.q_min >= config.q_max:
        raise ValueError(f"q_min ({config.q_min}) must be strictly less than q_max ({config.q_max})")
    if config.n_points < 2:
        raise ValueError(f"n_points must be at least 2, got {config.n_points}")
    return np.geomspace(config.q_min, config.q_max, config.n_points)


def flux_profile(q: np.ndarray, config: InstrumentConfig) -> np.ndarray:
    """Return normalized incident intensity profile across Q."""
    if config.flux_shape == "flat":
        profile = np.ones_like(q)
    elif config.flux_shape == "gaussian":
        center = 0.5 * (config.q_min + config.q_max)
        sigma = 0.35 * (config.q_max - config.q_min)
        profile = np.exp(-0.5 * ((q - center) / sigma) ** 2)
    else:
        raise ValueError(f"Unsupported flux shape: {config.flux_shape}")

    # Normalize so that mean(profile) = 1
    mean_val = float(np.mean(profile))
    return profile / mean_val if mean_val > 0 else profile


def evaluate_model(
    model_name: str,
    q: np.ndarray,
    params: Dict[str, float],
    dq_over_q: float = 0.0,
) -> np.ndarray:
    """Evaluate a sasmodels model on the q vector with optional resolution smearing.

    Args:
        model_name: sasmodels model name (e.g. 'sphere', 'cylinder', 'core_shell_sphere')
        q: 1D array of momentum transfer values (A^-1)
        params: model parameter dictionary
        dq_over_q: relative resolution dq/q (e.g. 0.1 for 10% resolution smearing)
    """
    model = load_model(model_name)
    data = empty_data1D(q)
    if dq_over_q > 0.0:
        data.dx = q * dq_over_q
    calculator = DirectModel(data, model)
    intensity = calculator(**params)
    return np.asarray(intensity, dtype=float)


def simulate_counts(
    theory_i: np.ndarray,
    q: np.ndarray,
    config: InstrumentConfig,
    segments: Iterable[TimeSegment],
    seed: int | None = None,
    subtract_background: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Poisson counting statistics for the configured time segments.

    Args:
        theory_i: theoretical cross section in cm^-1
        q: momentum transfer vector in A^-1
        config: instrument configuration including physical calibration factor K
        segments: measurement time segments
        seed: random seed for reproducibility
        subtract_background: whether to subtract instrument background from i_obs

    Returns:
        (i_obs, di_obs, total_incident)
    """
    rng = np.random.default_rng(seed)

    flux_shape = flux_profile(q, config)
    total_incident = np.zeros_like(q, dtype=float)
    total_scattered = np.zeros_like(q, dtype=float)
    calib = config.calibration_factor

    for seg in segments:
        incident_rate = config.monitor_rate * seg.monitor_scale * flux_shape
        incident = incident_rate * seg.seconds * config.transmission
        mean_counts = (theory_i + config.background) * calib * incident
        scattered = rng.poisson(np.clip(mean_counts, a_min=0.0, a_max=None)).astype(float)

        total_incident += incident
        total_scattered += scattered

    effective_norm = total_incident * calib
    i_raw = np.divide(
        total_scattered,
        effective_norm,
        out=np.zeros_like(total_scattered),
        where=effective_norm > 0,
    )
    di_raw = np.divide(
        np.sqrt(np.maximum(total_scattered, 1.0)),
        effective_norm,
        out=np.zeros_like(total_scattered),
        where=effective_norm > 0,
    )

    if subtract_background:
        i_obs = i_raw - config.background
    else:
        i_obs = i_raw

    return i_obs, di_raw, total_incident


def to_data1d(q: np.ndarray, i_obs: np.ndarray, di_obs: np.ndarray, config: InstrumentConfig) -> Data1D:
    """Create a sasdata Data1D object for downstream SasView usage."""
    data = Data1D(x=q, y=i_obs, dy=di_obs)
    data.dx = q * config.dq_over_q
    data.title = f"Simulated nonmagnetic SANS ({config.instrument_name})"
    data.filename = "simulated_nonmagnetic_sans.dat"
    return data
