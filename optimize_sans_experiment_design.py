#!/usr/bin/env python3
"""Optimize a SANS experiment design using a HOGBEN-like Fisher workflow.

This script extends the SANS simulation framework with multi-parameter Fisher
matrix calculation, discrete beamtime allocation search across candidate
configurations and optional solvent contrast variations, and realistic synthetic
data generation.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from sans_experiment_design.core.config import (
    ContrastConfig,
    InstrumentConfig,
    MeasurementConfig,
    TimeSegment,
)
from sans_experiment_design.fisher.derivatives import finite_difference_step, parameter_derivatives
from sans_experiment_design.fisher.matrix import fisher_matrix_for_config
from sans_experiment_design.io.data_io import write_design_report, write_matrix, write_summary_table
from sans_experiment_design.optimization.allocations import (
    build_contrast_configurations,
    compositions,
    optimise_allocations,
    simulate_best_data,
)
from sans_experiment_design.optimization.scoring import covariance_from_fisher, score_design
from sans_experiment_design.simulation.model import build_q_grid, evaluate_model, simulate_counts


def model_with_params(model_name: str, q: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    """Evaluate one sasmodels parameter set."""
    return evaluate_model(model_name, q, params)


def default_design_configs(args: argparse.Namespace) -> Tuple[MeasurementConfig, ...]:
    """Build default low-q/high-q measurement configurations for LARMOR."""
    q_mid = np.sqrt(args.q_min * args.q_max)
    common = {
        "instrument_name": getattr(args, "instrument", "LARMOR"),
        "monitor_rate": args.monitor_rate,
        "background": args.background,
        "dq_over_q": args.dq_over_q,
        "transmission": args.transmission,
        "sample_thickness_cm": getattr(args, "sample_thickness", 0.1),
        "sample_area_cm2": getattr(args, "sample_area", 0.64),
        "detector_efficiency": getattr(args, "detector_efficiency", 0.9),
        "solid_angle_per_pixel": getattr(args, "solid_angle_pixel", (8.0 / 4000.0) ** 2),
        "calibration_scale": getattr(args, "calibration_scale", 1.0),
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
            instrument_name=str(item.get("instrument", getattr(args, "instrument", "LARMOR"))),
            q_min=float(item.get("q_min", args.q_min)),
            q_max=float(item.get("q_max", args.q_max)),
            n_points=int(item.get("n_points", args.n_points)),
            monitor_rate=float(item.get("monitor_rate", args.monitor_rate)),
            background=float(item.get("background", args.background)),
            dq_over_q=float(item.get("dq_over_q", args.dq_over_q)),
            transmission=float(item.get("transmission", args.transmission)),
            flux_shape=str(item.get("flux_shape", args.flux_shape)),
            sample_thickness_cm=float(item.get("sample_thickness", getattr(args, "sample_thickness", 0.1))),
            sample_area_cm2=float(item.get("sample_area", getattr(args, "sample_area", 0.64))),
            detector_efficiency=float(item.get("detector_efficiency", getattr(args, "detector_efficiency", 0.9))),
            solid_angle_per_pixel=float(item.get("solid_angle_pixel", getattr(args, "solid_angle_pixel", (8.0 / 4000.0) ** 2))),
            calibration_scale=float(item.get("calibration_scale", getattr(args, "calibration_scale", 1.0))),
        )
        configs.append(
            MeasurementConfig(
                name=str(item.get("name", f"config_{idx + 1}")),
                instrument=instrument,
                monitor_scale=float(item.get("monitor_scale", 1.0)),
            )
        )

    return tuple(configs)


def parse_contrast_options(args: argparse.Namespace) -> List[ContrastConfig]:
    """Parse optional solvent contrast variation states."""
    contrasts: List[ContrastConfig] = []
    if getattr(args, "contrast_d2o_fractions", ""):
        fractions = [float(x.strip()) for x in args.contrast_d2o_fractions.split(",") if x.strip()]
        for f in fractions:
            contrasts.append(ContrastConfig.from_d2o_fraction(f))
    elif getattr(args, "contrast_slds", ""):
        slds = [float(x.strip()) for x in args.contrast_slds.split(",") if x.strip()]
        for sld in slds:
            contrasts.append(ContrastConfig(name=f"sld_{sld:.2f}", sld_solvent=sld))
    return contrasts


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
    axes[0].tick_params(axis="x", rotation=30)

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
        help="Optional JSON list of measurement configs",
    )
    parser.add_argument(
        "--contrast-d2o-fractions",
        default="",
        help="Optional comma-separated D2O volume fractions [0.0 to 1.0] to optimize contrast variation (e.g. '0.0,0.5,1.0')",
    )
    parser.add_argument(
        "--contrast-slds",
        default="",
        help="Optional comma-separated solvent SLD values (10^-6 A^-2) to optimize contrast variation",
    )
    parser.add_argument("--total-time", type=float, default=1800.0, help="Total beam time to allocate in seconds")
    parser.add_argument(
        "--allocation-steps",
        type=int,
        default=12,
        help="Discrete units for the time-allocation search",
    )
    parser.add_argument("--metric", choices=["determinant", "a_optimality", "e_optimality"], default="determinant")
    parser.add_argument("--instrument", default="LARMOR", help="Instrument name (default: LARMOR)")
    parser.add_argument("--q-min", type=float, default=0.002)
    parser.add_argument("--q-max", type=float, default=0.3)
    parser.add_argument("--n-points", type=int, default=160)
    parser.add_argument("--monitor-rate", type=float, default=2.5e7)
    parser.add_argument("--background", type=float, default=2.0e-4)
    parser.add_argument("--dq-over-q", type=float, default=0.1)
    parser.add_argument("--transmission", type=float, default=1.0)
    parser.add_argument("--flux-shape", choices=["gaussian", "flat"], default="gaussian")
    parser.add_argument("--sample-thickness", type=float, default=0.1, help="Sample thickness in cm (default 0.1)")
    parser.add_argument("--sample-area", type=float, default=0.64, help="Sample area in cm^2 (default 0.64)")
    parser.add_argument("--detector-efficiency", type=float, default=0.9, help="Detector efficiency (default 0.9)")
    parser.add_argument("--solid-angle-pixel", type=float, default=(8.0 / 4000.0) ** 2, help="Solid angle per pixel")
    parser.add_argument("--calibration-scale", type=float, default=1.0, help="Calibration scale multiplier")
    parser.add_argument("--diff-frac", type=float, default=1e-3)
    parser.add_argument("--diff-abs", type=float, default=1e-5)
    parser.add_argument("--ridge", type=float, default=1e-12, help="Relative Tikhonov ridge for matrix inversion")
    parser.add_argument("--no-smearing", action="store_true", help="Disable instrumental resolution smearing")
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

    base_configs = parse_design_configs(args.design_configs, args)
    contrasts = parse_contrast_options(args)
    configs = build_contrast_configurations(base_configs, contrasts)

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
        use_resolution_smearing=not args.no_smearing,
    )

    write_summary_table(args.output_prefix, rows, configs, param_names)
    write_matrix(f"{args.output_prefix}_best_fisher.dat", best_result["fisher"], param_names)
    write_matrix(f"{args.output_prefix}_best_covariance.dat", best_result["covariance"], param_names)

    report_payload = {
        "model": args.model,
        "instrument": getattr(args, "instrument", "LARMOR"),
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
        "best_uncertainties": {
            name: float(unc) for name, unc in zip(param_names, best_result["uncertainties"])
        },
    }
    write_design_report(args.output_prefix, report_payload)

    simulated = simulate_best_data(args.model, params, configs, best_result["seconds"], args.seed)
    header = (
        f"# Instrument: {getattr(args, 'instrument', 'LARMOR')}\n"
        "q_A^-1 I_cm^-1 dI_cm^-1 I_theory_cm^-1 incident_counts config_index"
    )
    np.savetxt(f"{args.output_prefix}_best_simulated.dat", simulated, header=header)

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
