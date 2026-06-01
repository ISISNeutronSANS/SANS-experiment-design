#!/usr/bin/env python3
"""Optimize a SANS experiment design using a HOGBEN-like Fisher workflow.

This script extends the existing SANS simulator with a multi-parameter Fisher
matrix, discrete time-allocation search across candidate instrument
configurations, and synthetic data generation for the best design.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from simulate_nonmagnetic_sans_sasview import (
    InstrumentConfig,
    TimeSegment,
    build_q_grid,
    evaluate_model,
    simulate_counts,
)


@dataclass(frozen=True)
class MeasurementConfig:
    name: str
    instrument: InstrumentConfig
    monitor_scale: float = 1.0


def finite_difference_step(value: float, step_frac: float, step_abs: float) -> float:
    """Choose a stable finite-difference step."""
    return max(abs(value) * step_frac, step_abs)


def default_design_configs(args: argparse.Namespace) -> Tuple[MeasurementConfig, ...]:
    """Build a small default low-q/high-q design space."""
    q_mid = np.sqrt(args.q_min * args.q_max)
    common = {
        "monitor_rate": args.monitor_rate,
        "background": args.background,
        "dq_over_q": args.dq_over_q,
        "transmission": args.transmission,
    }
    return (
        MeasurementConfig(
            name="low_q",
            instrument=InstrumentConfig(
                q_min=args.q_min,
                q_max=q_mid,
                n_points=max(args.n_points // 2, 20),
                flux_shape="gaussian",
                **common,
            ),
            monitor_scale=1.15,
        ),
        MeasurementConfig(
            name="high_q",
            instrument=InstrumentConfig(
                q_min=q_mid,
                q_max=args.q_max,
                n_points=max(args.n_points // 2, 20),
                flux_shape="gaussian",
                **common,
            ),
            monitor_scale=0.85,
        ),
    )


def parse_design_configs(config_text: str | None, args: argparse.Namespace) -> Tuple[MeasurementConfig, ...]:
    """Parse candidate measurement configurations from JSON."""
    if not config_text:
        return default_design_configs(args)

    raw = json.loads(config_text)
    if not isinstance(raw, list) or not raw:
        raise ValueError("--design-configs must be a non-empty JSON list")

    configs = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError("Each design config must be a JSON object")

        instrument = InstrumentConfig(
            q_min=float(item.get("q_min", args.q_min)),
            q_max=float(item.get("q_max", args.q_max)),
            n_points=int(item.get("n_points", args.n_points)),
            monitor_rate=float(item.get("monitor_rate", args.monitor_rate)),
            background=float(item.get("background", args.background)),
            dq_over_q=float(item.get("dq_over_q", args.dq_over_q)),
            transmission=float(item.get("transmission", args.transmission)),
            flux_shape=str(item.get("flux_shape", args.flux_shape)),
        )
        configs.append(
            MeasurementConfig(
                name=str(item.get("name", f"config_{idx + 1}")),
                instrument=instrument,
                monitor_scale=float(item.get("monitor_scale", 1.0)),
            )
        )

    return tuple(configs)


def model_with_params(model_name: str, q: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    """Evaluate one sasmodels parameter set."""
    return evaluate_model(model_name, q, params)


def parameter_derivatives(
    model_name: str,
    q: np.ndarray,
    params: Dict[str, float],
    param_names: Sequence[str],
    step_frac: float,
    step_abs: float,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Return I(q) and finite-difference derivatives for each parameter."""
    intensity = model_with_params(model_name, q, params)
    derivatives: Dict[str, np.ndarray] = {}

    for param_name in param_names:
        value = float(params[param_name])
        step = finite_difference_step(value, step_frac, step_abs)

        params_plus = dict(params)
        params_minus = dict(params)
        params_plus[param_name] = value + step
        params_minus[param_name] = max(value - step, 1e-12)

        i_plus = model_with_params(model_name, q, params_plus)
        i_minus = model_with_params(model_name, q, params_minus)
        denominator = (value + step) - max(value - step, 1e-12)
        derivatives[param_name] = (i_plus - i_minus) / denominator

    return intensity, derivatives


def fisher_matrix_for_config(
    model_name: str,
    params: Dict[str, float],
    param_names: Sequence[str],
    config: MeasurementConfig,
    seconds: float,
    step_frac: float,
    step_abs: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Compute one configuration's Fisher matrix contribution."""
    q = build_q_grid(config.instrument)
    intensity, derivatives = parameter_derivatives(model_name, q, params, param_names, step_frac, step_abs)
    segment = TimeSegment(seconds=seconds, monitor_scale=config.monitor_scale)
    _, _, incident = simulate_counts(intensity, q, config.instrument, (segment,), seed=0)

    denom = np.maximum(intensity + config.instrument.background, 1e-30)
    derivative_stack = np.vstack([derivatives[name] for name in param_names])
    weighted = derivative_stack / np.sqrt(denom)
    fisher_density = incident[np.newaxis, np.newaxis, :] * weighted[:, np.newaxis, :] * weighted[np.newaxis, :, :]
    fisher = np.trapezoid(fisher_density, q, axis=2)
    return fisher, q, intensity, derivatives


def compositions(total: int, parts: int) -> Iterable[Tuple[int, ...]]:
    """Yield all integer compositions of total into parts bins."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, parts - 1):
            yield (first,) + rest


def covariance_from_fisher(fisher: np.ndarray, ridge: float) -> np.ndarray:
    """Return a stable inverse covariance estimate."""
    regularized = fisher + ridge * np.eye(fisher.shape[0])
    return np.linalg.pinv(regularized, hermitian=True)


def score_design(
    fisher: np.ndarray,
    target_indices: Sequence[int],
    metric: str,
    ridge: float,
) -> Tuple[float, np.ndarray]:
    """Convert a Fisher matrix into an optimization score."""
    covariance = covariance_from_fisher(fisher, ridge)
    target_cov = covariance[np.ix_(target_indices, target_indices)]
    target_fisher = fisher[np.ix_(target_indices, target_indices)]

    if metric == "determinant":
        sign, logdet = np.linalg.slogdet(target_fisher + ridge * np.eye(len(target_indices)))
        score = float(logdet) if sign > 0 else float("-inf")
    elif metric == "a_optimality":
        score = -float(np.trace(target_cov))
    elif metric == "e_optimality":
        eigenvalues = np.linalg.eigvalsh(target_fisher + ridge * np.eye(len(target_indices)))
        score = float(np.min(eigenvalues))
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    return score, covariance


def optimise_allocations(
    model_name: str,
    params: Dict[str, float],
    param_names: Sequence[str],
    target_names: Sequence[str],
    configs: Sequence[MeasurementConfig],
    total_time: float,
    allocation_steps: int,
    metric: str,
    step_frac: float,
    step_abs: float,
    ridge: float,
) -> Tuple[dict, List[dict]]:
    """Search discrete time allocations and return the best design."""
    if allocation_steps <= 0:
        raise ValueError("--allocation-steps must be positive")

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
            unit_seconds,
            step_frac,
            step_abs,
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
        raise RuntimeError("No design candidates were generated")

    best_result["config_details"] = per_config_detail
    return best_result, rows


def simulate_best_data(
    model_name: str,
    params: Dict[str, float],
    configs: Sequence[MeasurementConfig],
    seconds: Sequence[float],
    seed: int,
) -> np.ndarray:
    """Generate a realistic synthetic dataset for the selected design."""
    blocks = []
    for index, (config, dwell_time) in enumerate(zip(configs, seconds)):
        if dwell_time <= 0:
            continue

        q = build_q_grid(config.instrument)
        intensity = evaluate_model(model_name, q, params)
        i_obs, di_obs, incident = simulate_counts(
            intensity,
            q,
            config.instrument,
            (TimeSegment(seconds=dwell_time, monitor_scale=config.monitor_scale),),
            seed=seed + index,
        )
        config_column = np.full_like(q, index, dtype=float)
        blocks.append(np.column_stack([q, i_obs, di_obs, intensity, incident, config_column]))

    if not blocks:
        return np.zeros((0, 6))

    data = np.vstack(blocks)
    return data[np.argsort(data[:, 0])]


def write_summary_table(
    output_prefix: str,
    rows: Sequence[dict],
    configs: Sequence[MeasurementConfig],
    param_names: Sequence[str],
) -> None:
    """Write all tested allocations and resulting uncertainties."""
    table_rows = []
    for row in rows:
        flat_row = [row["score"]]
        flat_row.extend(row["seconds"])
        flat_row.extend(row["uncertainties"])
        table_rows.append(flat_row)

    header = ["score"]
    header.extend(f"seconds_{config.name}" for config in configs)
    header.extend(f"sigma_{name}" for name in param_names)
    np.savetxt(f"{output_prefix}_allocation_summary.dat", np.asarray(table_rows), header=" ".join(header))


def write_matrix(path: str, matrix: np.ndarray, names: Sequence[str]) -> None:
    """Write a labelled matrix with a human-readable header."""
    header = " ".join(names)
    np.savetxt(path, matrix, header=header)


def write_design_report(
    output_prefix: str,
    args: argparse.Namespace,
    configs: Sequence[MeasurementConfig],
    param_names: Sequence[str],
    target_names: Sequence[str],
    best_result: dict,
) -> None:
    """Persist the selected design as JSON metadata."""
    payload = {
        "model": args.model,
        "params": json.loads(args.params),
        "param_names": list(param_names),
        "target_names": list(target_names),
        "metric": args.metric,
        "total_time": args.total_time,
        "allocation_steps": args.allocation_steps,
        "best_score": best_result["score"],
        "best_seconds": {
            config.name: seconds for config, seconds in zip(configs, best_result["seconds"])
        },
    }
    with open(f"{output_prefix}_best_design.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def maybe_plot(
    output_prefix: str,
    configs: Sequence[MeasurementConfig],
    param_names: Sequence[str],
    best_result: dict,
) -> None:
    """Create a compact summary plot for the best design."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    axes[0].bar([config.name for config in configs], best_result["seconds"])
    axes[0].set_ylabel("Allocated time (s)")
    axes[0].set_title("Optimal time allocation")

    axes[1].bar(param_names, best_result["uncertainties"])
    axes[1].set_ylabel("Estimated sigma")
    axes[1].set_title("Posterior uncertainty estimate")
    axes[1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(f"{output_prefix}.png", dpi=180)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optimize a SANS experiment design using a multi-parameter Fisher matrix."
    )
    parser.add_argument("--model", default="sphere", help="sasmodels model name")
    parser.add_argument(
        "--params",
        default='{"scale": 1.0, "radius": 60.0, "sld": 3.0, "sld_solvent": 1.0, "background": 0.0}',
        help="Model parameters as JSON",
    )
    parser.add_argument(
        "--fisher-params",
        default="radius,sld",
        help="Comma-separated model parameters to include in the Fisher matrix",
    )
    parser.add_argument(
        "--target-params",
        default="",
        help="Optional comma-separated subset to optimize directly; defaults to all Fisher parameters",
    )
    parser.add_argument(
        "--design-configs",
        default="",
        help=(
            "Optional JSON list of measurement configs with keys such as "
            "name,q_min,q_max,n_points,monitor_rate,background,dq_over_q,transmission,flux_shape,monitor_scale"
        ),
    )
    parser.add_argument("--total-time", type=float, default=1800.0, help="Total beam time to allocate in seconds")
    parser.add_argument(
        "--allocation-steps",
        type=int,
        default=12,
        help="Discrete units for the time-allocation search",
    )
    parser.add_argument("--metric", choices=["determinant", "a_optimality", "e_optimality"], default="determinant")
    parser.add_argument("--q-min", type=float, default=0.002)
    parser.add_argument("--q-max", type=float, default=0.3)
    parser.add_argument("--n-points", type=int, default=160)
    parser.add_argument("--monitor-rate", type=float, default=2.5e7)
    parser.add_argument("--background", type=float, default=2.0e-4)
    parser.add_argument("--dq-over-q", type=float, default=0.1)
    parser.add_argument("--transmission", type=float, default=1.0)
    parser.add_argument("--flux-shape", choices=["gaussian", "flat"], default="gaussian")
    parser.add_argument("--diff-frac", type=float, default=1e-3)
    parser.add_argument("--diff-abs", type=float, default=1e-5)
    parser.add_argument("--ridge", type=float, default=1e-12, help="Small diagonal regularizer for inversion")
    parser.add_argument("--seed", type=int, default=17, help="Base seed for synthetic-data generation")
    parser.add_argument("--output-prefix", default="sans_design", help="Output file prefix")
    parser.add_argument("--plot", action="store_true", help="Save a compact design-summary plot")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    params = json.loads(args.params)
    param_names = tuple(name.strip() for name in args.fisher_params.split(",") if name.strip())
    if not param_names:
        raise ValueError("At least one Fisher parameter is required")

    missing = [name for name in param_names if name not in params]
    if missing:
        raise KeyError(f"Missing Fisher parameters in --params: {missing}")

    target_names = tuple(name.strip() for name in args.target_params.split(",") if name.strip()) or param_names
    unknown_targets = [name for name in target_names if name not in param_names]
    if unknown_targets:
        raise KeyError(f"Target parameters must be a subset of --fisher-params: {unknown_targets}")

    configs = parse_design_configs(args.design_configs, args)
    best_result, rows = optimise_allocations(
        args.model,
        params,
        param_names,
        target_names,
        configs,
        args.total_time,
        args.allocation_steps,
        args.metric,
        args.diff_frac,
        args.diff_abs,
        args.ridge,
    )

    write_summary_table(args.output_prefix, rows, configs, param_names)
    write_matrix(f"{args.output_prefix}_best_fisher.dat", best_result["fisher"], param_names)
    write_matrix(f"{args.output_prefix}_best_covariance.dat", best_result["covariance"], param_names)
    write_design_report(args.output_prefix, args, configs, param_names, target_names, best_result)

    simulated = simulate_best_data(args.model, params, configs, best_result["seconds"], args.seed)
    np.savetxt(
        f"{args.output_prefix}_best_simulated.dat",
        simulated,
        header="q_A^-1 I_cm^-1 dI_cm^-1 I_theory_cm^-1 incident_counts config_index",
    )

    if args.plot:
        maybe_plot(args.output_prefix, configs, param_names, best_result)

    allocation_summary = ", ".join(
        f"{config.name}={seconds:.1f}s" for config, seconds in zip(configs, best_result["seconds"])
    )
    print(f"Best score: {best_result['score']:.6g}")
    print(f"Best allocation: {allocation_summary}")
    print(f"Wrote {args.output_prefix}_allocation_summary.dat")
    print(f"Wrote {args.output_prefix}_best_fisher.dat and {args.output_prefix}_best_covariance.dat")
    print(f"Wrote {args.output_prefix}_best_simulated.dat and {args.output_prefix}_best_design.json")


if __name__ == "__main__":
    main()