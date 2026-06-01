#!/usr/bin/env python3
"""Sweep one SANS model parameter and compute Fisher-like sensitivity curves.

This script computes local Fisher information density versus q for a chosen
parameter using a finite-difference derivative of I(q, theta).
"""

from __future__ import annotations

import argparse
import json
from typing import Dict

import numpy as np

from simulate_nonmagnetic_sans_sasview import (
    InstrumentConfig,
    build_q_grid,
    evaluate_model,
    flux_profile,
    parse_segments,
)


def expected_incident_counts(q: np.ndarray, config: InstrumentConfig, segments_text: str) -> np.ndarray:
    """Return expected incident counts per q bin from the segment schedule."""
    segments = parse_segments(segments_text)
    shape = flux_profile(q, config)
    incident = np.zeros_like(q, dtype=float)
    for seg in segments:
        incident_rate = config.monitor_rate * seg.monitor_scale * shape
        incident += incident_rate * seg.seconds * config.transmission
    return incident


def finite_difference_step(theta: float, step_frac: float, step_abs: float) -> float:
    """Choose derivative step size with absolute fallback for small values."""
    return max(abs(theta) * step_frac, step_abs)


def model_with_param(
    model_name: str,
    q: np.ndarray,
    base_params: Dict[str, float],
    param_name: str,
    param_value: float,
) -> np.ndarray:
    """Evaluate model intensity for one selected parameter value."""
    params = dict(base_params)
    params[param_name] = float(param_value)
    return evaluate_model(model_name, q, params)


def fisher_density_poisson(incident: np.ndarray, intensity: np.ndarray, d_intensity: np.ndarray, background: float) -> np.ndarray:
    """Poisson-count Fisher density for each q point.

    For expected counts mu = incident * (I + bkg),
    Fisher density is ((dmu/dtheta)^2)/mu = incident*(dI/dtheta)^2/(I+bkg).
    """
    denom = np.maximum(intensity + background, 1e-30)
    return incident * (d_intensity**2) / denom


def sweep_values(vmin: float, vmax: float, n: int, log_space: bool) -> np.ndarray:
    """Build parameter sweep values in linear or logarithmic spacing."""
    if log_space:
        if vmin <= 0 or vmax <= 0:
            raise ValueError("Log sweep requires positive min and max values")
        return np.geomspace(vmin, vmax, n)
    return np.linspace(vmin, vmax, n)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep one model parameter and compute Fisher-like SANS sensitivity curves."
    )
    parser.add_argument("--model", default="sphere", help="sasmodels model name")
    parser.add_argument(
        "--params",
        default='{"scale": 1.0, "radius": 60.0, "sld": 3.0, "sld_solvent": 1.0, "background": 0.0}',
        help="Model parameters as JSON",
    )
    parser.add_argument("--sweep-param", default="radius", help="Parameter to sweep")
    parser.add_argument("--sweep-min", type=float, default=20.0)
    parser.add_argument("--sweep-max", type=float, default=140.0)
    parser.add_argument("--sweep-n", type=int, default=25)
    parser.add_argument("--sweep-log", action="store_true", help="Use geometric spacing for parameter sweep")

    parser.add_argument("--q-min", type=float, default=0.002)
    parser.add_argument("--q-max", type=float, default=0.3)
    parser.add_argument("--n-points", type=int, default=160)
    parser.add_argument("--monitor-rate", type=float, default=2.5e7)
    parser.add_argument("--background", type=float, default=2.0e-4)
    parser.add_argument("--dq-over-q", type=float, default=0.1)
    parser.add_argument("--transmission", type=float, default=1.0)
    parser.add_argument("--flux-shape", choices=["gaussian", "flat"], default="gaussian")
    parser.add_argument("--segments", default="900:1.0", help="Comma-separated time segments: seconds or seconds:monitor_scale")

    parser.add_argument("--diff-frac", type=float, default=1e-3, help="Relative finite-difference step")
    parser.add_argument("--diff-abs", type=float, default=1e-5, help="Absolute finite-difference floor")
    parser.add_argument("--output-prefix", default="fisher_sweep", help="Output file prefix")
    parser.add_argument("--plot", action="store_true", help="Save summary plot PNG")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    base_params = json.loads(args.params)
    if args.sweep_param not in base_params:
        raise KeyError(
            f"Sweep parameter '{args.sweep_param}' is not in provided params. "
            f"Available keys: {sorted(base_params.keys())}"
        )

    config = InstrumentConfig(
        q_min=args.q_min,
        q_max=args.q_max,
        n_points=args.n_points,
        monitor_rate=args.monitor_rate,
        background=args.background,
        dq_over_q=args.dq_over_q,
        transmission=args.transmission,
        flux_shape=args.flux_shape,
    )

    q = build_q_grid(config)
    incident = expected_incident_counts(q, config, args.segments)
    sweep = sweep_values(args.sweep_min, args.sweep_max, args.sweep_n, args.sweep_log)

    fisher_total = np.zeros_like(sweep, dtype=float)
    sensitivity_integral = np.zeros_like(sweep, dtype=float)

    rows = []
    representative_idx = len(sweep) // 2
    rep_density = None
    rep_cumulative = None
    rep_intensity = None
    rep_didtheta = None

    for i, theta in enumerate(sweep):
        i_theta = model_with_param(args.model, q, base_params, args.sweep_param, theta)

        h = finite_difference_step(theta, args.diff_frac, args.diff_abs)
        i_plus = model_with_param(args.model, q, base_params, args.sweep_param, theta + h)
        i_minus = model_with_param(args.model, q, base_params, args.sweep_param, max(theta - h, 1e-12))
        d_idtheta = (i_plus - i_minus) / ((theta + h) - max(theta - h, 1e-12))

        fisher_q = fisher_density_poisson(incident, i_theta, d_idtheta, config.background)
        fisher_total[i] = np.trapezoid(fisher_q, q)

        sigma_i = np.sqrt(np.maximum(i_theta + config.background, 1e-30) / np.maximum(incident, 1e-30))
        sensitivity_q = np.abs(d_idtheta) / np.maximum(sigma_i, 1e-30)
        sensitivity_integral[i] = np.trapezoid(sensitivity_q, q)

        rows.append([theta, fisher_total[i], sensitivity_integral[i]])

        if i == representative_idx:
            rep_density = fisher_q
            rep_cumulative = np.cumsum(fisher_q) / np.sum(fisher_q)
            rep_intensity = i_theta
            rep_didtheta = d_idtheta

    sweep_table = np.asarray(rows)
    np.savetxt(
        f"{args.output_prefix}_summary.dat",
        sweep_table,
        header=(
            f"{args.sweep_param} fisher_total sensitivity_integral"
        ),
    )

    if rep_density is not None and rep_cumulative is not None and rep_intensity is not None and rep_didtheta is not None:
        curve_table = np.column_stack([q, rep_density, rep_cumulative, rep_intensity, rep_didtheta, incident])
        np.savetxt(
            f"{args.output_prefix}_qcurve.dat",
            curve_table,
            header=(
                "q_A^-1 fisher_density cumulative_fraction "
                "I_theta_cm^-1 dI_dtheta incident_counts"
            ),
        )

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))

        ax[0].plot(sweep, fisher_total, marker="o", ms=3, lw=1.6, label="Integrated Fisher")
        ax[0].plot(sweep, sensitivity_integral, marker="s", ms=3, lw=1.2, label="Integrated sensitivity")
        ax[0].set_xlabel(args.sweep_param)
        ax[0].set_ylabel("Integrated metric (a.u.)")
        if args.sweep_log:
            ax[0].set_xscale("log")
        ax[0].legend()

        if rep_density is not None:
            ax[1].plot(q, rep_density, lw=1.8, label="Fisher density")
            ax[1].set_xscale("log")
            ax[1].set_yscale("log")
            ax[1].set_xlabel("q (A^-1)")
            ax[1].set_ylabel("Fisher density")
            ax[1].legend()

        fig.tight_layout()
        fig.savefig(f"{args.output_prefix}.png", dpi=180)

    print(f"Wrote {args.output_prefix}_summary.dat with {len(sweep)} sweep points")
    print(f"Wrote {args.output_prefix}_qcurve.dat for representative sweep point index {representative_idx}")


if __name__ == "__main__":
    main()
