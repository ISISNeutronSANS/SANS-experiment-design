"""Discrete beamtime allocation search and contrast-variation optimization."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from sans_experiment_design.core.config import (
    ContrastConfig,
    InstrumentConfig,
    MeasurementConfig,
    TimeSegment,
)
from sans_experiment_design.fisher.matrix import fisher_matrix_for_config
from sans_experiment_design.optimization.scoring import score_design
from sans_experiment_design.simulation.model import build_q_grid, evaluate_model, simulate_counts


def compositions(total: int, parts: int) -> Iterable[Tuple[int, ...]]:
    """Yield all integer compositions of total into parts bins."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, parts - 1):
            yield (first,) + rest


def build_contrast_configurations(
    base_configs: Sequence[MeasurementConfig],
    contrasts: Sequence[ContrastConfig],
) -> Tuple[MeasurementConfig, ...]:
    """Generate combinations of instrument configurations and solvent contrast states.

    Allows joint optimization of beamtime allocation and contrast variation.
    """
    if not contrasts:
        return tuple(base_configs)

    combined: List[MeasurementConfig] = []
    for cfg in base_configs:
        for cont in contrasts:
            combo_name = f"{cfg.name}_{cont.name}"
            combined.append(
                MeasurementConfig(
                    name=combo_name,
                    instrument=cfg.instrument,
                    monitor_scale=cfg.monitor_scale,
                    contrast=cont,
                )
            )
    return tuple(combined)


def optimise_allocations(
    model_name: str,
    params: Dict[str, float],
    param_names: Sequence[str],
    target_names: Sequence[str],
    configs: Sequence[MeasurementConfig],
    total_time: float,
    allocation_steps: int = 12,
    metric: str = "determinant",
    step_frac: float = 1e-3,
    step_abs: float = 1e-5,
    ridge: float = 1e-12,
    use_resolution_smearing: bool = True,
) -> Tuple[dict, List[dict]]:
    """Search discrete beamtime allocations across candidate configurations.

    Args:
        model_name: sasmodels model name
        params: model parameter dictionary
        param_names: all parameters in Fisher matrix
        target_names: subset of parameters to optimize
        configs: candidate measurement configurations (including any contrast variations)
        total_time: total beam time in seconds
        allocation_steps: discrete steps for allocation grid search
        metric: 'determinant' (D_s), 'a_optimality', or 'e_optimality'
        step_frac: relative step for derivatives
        step_abs: absolute step floor for derivatives
        ridge: Tikhonov regularization scale
        use_resolution_smearing: whether to enable dq/q smearing

    Returns:
        (best_result_dict, all_tested_rows)
    """
    if allocation_steps <= 0:
        raise ValueError("--allocation-steps must be positive")
    if not configs:
        raise ValueError("At least one measurement configuration is required")

    target_indices = [param_names.index(name) for name in target_names]
    unit_seconds = total_time / allocation_steps
    per_unit_fisher = []
    per_config_detail = []

    for config in configs:
        fisher_unit, q, intensity, derivatives = fisher_matrix_for_config(
            model_name,
            params,
            param_names,
            config,
            seconds=unit_seconds,
            step_frac=step_frac,
            step_abs=step_abs,
            use_resolution_smearing=use_resolution_smearing,
        )
        per_unit_fisher.append(fisher_unit)
        per_config_detail.append({
            "name": config.name,
            "q": q,
            "intensity": intensity,
            "derivatives": derivatives,
        })

    rows: List[dict] = []
    best_result: dict | None = None

    for units in compositions(allocation_steps, len(configs)):
        fisher = np.zeros((len(param_names), len(param_names)), dtype=float)
        seconds = []

        for index, unit_count in enumerate(units):
            fisher += per_unit_fisher[index] * unit_count
            seconds.append(unit_count * unit_seconds)

        score, covariance = score_design(fisher, target_indices, metric, ridge)
        uncertainties = np.sqrt(np.maximum(np.diag(covariance), 0.0))

        row = {
            "units": units,
            "seconds": tuple(seconds),
            "score": score,
            "fisher": fisher,
            "covariance": covariance,
            "uncertainties": uncertainties,
        }
        rows.append(row)

        if best_result is None or score > best_result["score"]:
            best_result = row

    if best_result is None:
        raise RuntimeError("No design candidates were evaluated")

    best_result["config_details"] = per_config_detail
    return best_result, rows


def simulate_best_data(
    model_name: str,
    params: Dict[str, float],
    configs: Sequence[MeasurementConfig],
    seconds: Sequence[float],
    seed: int = 17,
) -> np.ndarray:
    """Generate realistic synthetic SANS dataset for the selected design."""
    blocks = []
    for index, (config, dwell_time) in enumerate(zip(configs, seconds)):
        if dwell_time <= 0:
            continue

        active_params = dict(params)
        eff_config = config.instrument
        if config.contrast is not None:
            active_params["sld_solvent"] = config.contrast.sld_solvent
            eff_config = InstrumentConfig(
                instrument_name=config.instrument.instrument_name,
                q_min=config.instrument.q_min,
                q_max=config.instrument.q_max,
                n_points=config.instrument.n_points,
                monitor_rate=config.instrument.monitor_rate,
                background=config.contrast.background,
                dq_over_q=config.instrument.dq_over_q,
                transmission=config.contrast.transmission,
                flux_shape=config.instrument.flux_shape,
                sample_thickness_cm=config.instrument.sample_thickness_cm,
                sample_area_cm2=config.instrument.sample_area_cm2,
                detector_efficiency=config.instrument.detector_efficiency,
                solid_angle_per_pixel=config.instrument.solid_angle_per_pixel,
                pixels_per_q_bin=config.instrument.pixels_per_q_bin,
                calibration_scale=config.instrument.calibration_scale,
            )

        q = build_q_grid(eff_config)
        intensity = evaluate_model(model_name, q, active_params, dq_over_q=eff_config.dq_over_q)
        i_obs, di_obs, incident = simulate_counts(
            intensity,
            q,
            eff_config,
            (TimeSegment(seconds=dwell_time, monitor_scale=config.monitor_scale),),
            seed=seed + index,
        )
        config_col = np.full_like(q, index, dtype=float)
        blocks.append(np.column_stack([q, i_obs, di_obs, intensity, incident, config_col]))

    if not blocks:
        return np.zeros((0, 6))

    data = np.vstack(blocks)
    return data[np.argsort(data[:, 0])]
