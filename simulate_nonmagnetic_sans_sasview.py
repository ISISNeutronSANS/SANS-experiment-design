#!/usr/bin/env python3
"""Simulate a nonmagnetic SANS experiment using sasmodels and sasdata.

This script evaluates an analytic sasmodels model on a configurable Q grid,
applies counting statistics for one or more time segments, and writes a
SasView-friendly ASCII output file.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, Iterable, Tuple

import numpy as np
from sasdata.dataloader.data_info import Data1D

from sans_experiment_design.core.config import InstrumentConfig, TimeSegment
from sans_experiment_design.io.data_io import save_ascii_sans
from sans_experiment_design.simulation.model import (
    build_q_grid,
    evaluate_model,
    flux_profile,
    simulate_counts,
    to_data1d,
)


def save_ascii(
    output_path: str,
    q: np.ndarray,
    i_obs: np.ndarray,
    di_obs: np.ndarray,
    i_theory: np.ndarray,
    incident: np.ndarray,
) -> None:
    """Write an ASCII table that can be loaded into SasView."""
    save_ascii_sans(
        output_path=output_path,
        q=q,
        i_obs=i_obs,
        di_obs=di_obs,
        i_theory=i_theory,
        incident=incident,
    )


def parse_segments(segment_text: str) -> Tuple[TimeSegment, ...]:
    """Parse segment string such as '300:1.0,1200:0.8'."""
    segments = []
    for item in segment_text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            seconds_text, monitor_text = item.split(":", 1)
            segments.append(TimeSegment(seconds=float(seconds_text), monitor_scale=float(monitor_text)))
        else:
            segments.append(TimeSegment(seconds=float(item), monitor_scale=1.0))
    if not segments:
        raise ValueError("At least one time segment is required")
    return tuple(segments)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simulate nonmagnetic SANS data with sasmodels.")
    parser.add_argument("--model", default="sphere", help="sasmodels model name (for example sphere, cylinder, ellipsoid)")
    parser.add_argument(
        "--params",
        default='{"scale": 1.0, "radius": 60.0, "sld": 3.0, "sld_solvent": 1.0, "background": 0.0}',
        help="Model parameters as a JSON object",
    )
    parser.add_argument("--instrument", default="LARMOR", help="Instrument name (default: LARMOR)")
    parser.add_argument("--q-min", type=float, default=0.002)
    parser.add_argument("--q-max", type=float, default=0.3)
    parser.add_argument("--n-points", type=int, default=160)
    parser.add_argument("--monitor-rate", type=float, default=2.5e7)
    parser.add_argument("--background", type=float, default=2.0e-4)
    parser.add_argument("--dq-over-q", type=float, default=0.1)
    parser.add_argument("--transmission", type=float, default=1.0)
    parser.add_argument("--flux-shape", choices=["gaussian", "flat"], default="gaussian")
    parser.add_argument("--sample-thickness", type=float, default=0.1, help="Sample path length in cm (default 0.1 cm = 1 mm)")
    parser.add_argument("--sample-area", type=float, default=0.64, help="Sample illuminated area in cm^2 (default 0.64 cm^2 = 8x8 mm)")
    parser.add_argument("--detector-efficiency", type=float, default=0.9, help="Detector efficiency (default 0.9)")
    parser.add_argument("--solid-angle-pixel", type=float, default=(8.0 / 4000.0) ** 2, help="Solid angle per pixel (default: 4e-6 sr)")
    parser.add_argument("--calibration-scale", type=float, default=1.0, help="Calibration scaling factor (use 4.34e6 for legacy unscaled mode)")
    parser.add_argument("--subtract-background", action="store_true", help="Subtract instrument background from observed intensity")
    parser.add_argument("--segments", default="900:1.0", help="Comma-separated time segments: seconds or seconds:monitor_scale")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="simulated_nonmagnetic_sans.dat")
    parser.add_argument("--plot", action="store_true", help="Save a quicklook plot as simulated_nonmagnetic_sans.png")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    params = json.loads(args.params)
    config = InstrumentConfig(
        instrument_name=args.instrument,
        q_min=args.q_min,
        q_max=args.q_max,
        n_points=args.n_points,
        monitor_rate=args.monitor_rate,
        background=args.background,
        dq_over_q=args.dq_over_q,
        transmission=args.transmission,
        flux_shape=args.flux_shape,
        sample_thickness_cm=args.sample_thickness,
        sample_area_cm2=args.sample_area,
        detector_efficiency=args.detector_efficiency,
        solid_angle_per_pixel=args.solid_angle_pixel,
        calibration_scale=args.calibration_scale,
    )
    segments = parse_segments(args.segments)

    q = build_q_grid(config)
    i_theory = evaluate_model(args.model, q, params, dq_over_q=config.dq_over_q)
    i_obs, di_obs, incident = simulate_counts(
        i_theory,
        q,
        config,
        segments,
        seed=args.seed,
        subtract_background=args.subtract_background,
    )

    _ = to_data1d(q, i_obs, di_obs, config)
    metadata = {
        "model": args.model,
        "instrument": config.instrument_name,
        "params": json.dumps(params),
        "seed": args.seed,
        "calibration_factor": f"{config.calibration_factor:.6e}",
    }
    save_ascii_sans(args.output, q, i_obs, di_obs, i_theory, incident, metadata=metadata)

    if args.plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(7.0, 4.8))
        plt.errorbar(q, i_obs, yerr=di_obs, fmt="o", markersize=3, alpha=0.7, label="Simulated data")
        plt.plot(q, i_theory + config.background, linewidth=2, label="Theory + background")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("q (A^-1)")
        plt.ylabel("I(q) (cm^-1)")
        plt.legend()
        plt.tight_layout()
        plt.savefig("simulated_nonmagnetic_sans.png", dpi=180)

    print(f"Wrote {args.output} with {len(q)} points (Instrument: {config.instrument_name})")


if __name__ == "__main__":
    main()
