#!/usr/bin/env python3
"""Simulate a nonmagnetic SANS experiment using sasmodels and sasdata.

This script evaluates an analytic sasmodels model on a configurable Q grid,
applies counting statistics for one or more time segments, and writes a
SasView-friendly ASCII output file.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
from sasdata.dataloader.data_info import Data1D
from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel


@dataclass
class InstrumentConfig:
    q_min: float = 0.002
    q_max: float = 0.3
    n_points: int = 160
    monitor_rate: float = 2.5e7
    background: float = 2.0e-4
    dq_over_q: float = 0.1
    transmission: float = 1.0
    flux_shape: str = "gaussian"


@dataclass
class TimeSegment:
    seconds: float
    monitor_scale: float = 1.0


def build_q_grid(config: InstrumentConfig) -> np.ndarray:
    """Return geometric Q spacing similar to typical SANS reductions."""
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

    # Normalize so that mean(profile) = 1 and monitor_rate stays interpretable.
    return profile / np.mean(profile)


def evaluate_model(model_name: str, q: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    """Evaluate a sasmodels model directly on the q vector."""
    model = load_model(model_name)
    data = empty_data1D(q)
    calculator = DirectModel(data, model)
    intensity = calculator(**params)
    return np.asarray(intensity, dtype=float)


def simulate_counts(
    theory_i: np.ndarray,
    q: np.ndarray,
    config: InstrumentConfig,
    segments: Iterable[TimeSegment],
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Poisson counting noise for the configured time segments."""
    rng = np.random.default_rng(seed)

    flux_shape = flux_profile(q, config)
    total_incident = np.zeros_like(q, dtype=float)
    total_reflected = np.zeros_like(q, dtype=float)

    for seg in segments:
        incident_rate = config.monitor_rate * seg.monitor_scale * flux_shape
        incident = incident_rate * seg.seconds * config.transmission
        mean_counts = (theory_i + config.background) * incident
        reflected = rng.poisson(np.clip(mean_counts, a_min=0.0, a_max=None)).astype(float)

        total_incident += incident
        total_reflected += reflected

    i_obs = np.divide(
        total_reflected,
        total_incident,
        out=np.zeros_like(total_reflected),
        where=total_incident > 0,
    )
    di_obs = np.divide(
        np.sqrt(np.maximum(total_reflected, 1.0)),
        total_incident,
        out=np.zeros_like(total_reflected),
        where=total_incident > 0,
    )

    return i_obs, di_obs, total_incident


def to_data1d(q: np.ndarray, i_obs: np.ndarray, di_obs: np.ndarray, config: InstrumentConfig) -> Data1D:
    """Create a sasdata Data1D object for downstream SasView usage."""
    data = Data1D(x=q, y=i_obs, dy=di_obs)
    data.dx = q * config.dq_over_q
    data.title = "Simulated nonmagnetic SANS"
    data.filename = "simulated_nonmagnetic_sans.dat"
    return data


def save_ascii(
    output_path: str,
    q: np.ndarray,
    i_obs: np.ndarray,
    di_obs: np.ndarray,
    i_theory: np.ndarray,
    incident: np.ndarray,
) -> None:
    """Write an ASCII table that can be loaded into SasView."""
    header = "q_A^-1 I_cm^-1 dI_cm^-1 I_theory_cm^-1 incident_counts"
    table = np.column_stack([q, i_obs, di_obs, i_theory, incident])
    np.savetxt(output_path, table, header=header)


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
    parser.add_argument("--q-min", type=float, default=0.002)
    parser.add_argument("--q-max", type=float, default=0.3)
    parser.add_argument("--n-points", type=int, default=160)
    parser.add_argument("--monitor-rate", type=float, default=2.5e7)
    parser.add_argument("--background", type=float, default=2.0e-4)
    parser.add_argument("--dq-over-q", type=float, default=0.1)
    parser.add_argument("--transmission", type=float, default=1.0)
    parser.add_argument("--flux-shape", choices=["gaussian", "flat"], default="gaussian")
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
        q_min=args.q_min,
        q_max=args.q_max,
        n_points=args.n_points,
        monitor_rate=args.monitor_rate,
        background=args.background,
        dq_over_q=args.dq_over_q,
        transmission=args.transmission,
        flux_shape=args.flux_shape,
    )
    segments = parse_segments(args.segments)

    q = build_q_grid(config)
    i_theory = evaluate_model(args.model, q, params)
    i_obs, di_obs, incident = simulate_counts(i_theory, q, config, segments, seed=args.seed)

    _ = to_data1d(q, i_obs, di_obs, config)
    save_ascii(args.output, q, i_obs, di_obs, i_theory, incident)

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

    print(f"Wrote {args.output} with {len(q)} points")


if __name__ == "__main__":
    main()
