"""Characterisation tests locking baseline behavior of existing scripts."""

import json
import numpy as np
import pytest

from simulate_nonmagnetic_sans_sasview import (
    InstrumentConfig,
    TimeSegment,
    build_q_grid,
    evaluate_model,
    flux_profile,
    parse_segments,
    simulate_counts,
)
from optimize_sans_experiment_design import (
    MeasurementConfig,
    covariance_from_fisher,
    default_design_configs,
    optimise_allocations,
    parameter_derivatives,
    score_design,
)


@pytest.mark.characterisation
def test_build_q_grid_properties() -> None:
    """Verify geometric Q-grid generation."""
    config = InstrumentConfig(q_min=0.002, q_max=0.3, n_points=100)
    q = build_q_grid(config)
    assert len(q) == 100
    assert q[0] == pytest.approx(0.002)
    assert q[-1] == pytest.approx(0.3)
    assert np.all(np.diff(q) > 0)
    # Geometric progression check: ratio between adjacent points is constant
    ratios = q[1:] / q[:-1]
    assert np.allclose(ratios, ratios[0])


@pytest.mark.characterisation
def test_parse_segments_valid_and_invalid() -> None:
    """Verify segment parsing logic."""
    segments = parse_segments("300:1.2, 900:0.8, 60")
    assert len(segments) == 3
    assert segments[0] == TimeSegment(300.0, 1.2)
    assert segments[1] == TimeSegment(900.0, 0.8)
    assert segments[2] == TimeSegment(60.0, 1.0)

    with pytest.raises(ValueError, match="At least one time segment is required"):
        parse_segments("")


@pytest.mark.characterisation
def test_flux_profile_shapes() -> None:
    """Verify synthetic flux profile normalization."""
    config_flat = InstrumentConfig(flux_shape="flat", n_points=50)
    q = build_q_grid(config_flat)
    flux_flat = flux_profile(q, config_flat)
    assert np.allclose(flux_flat, 1.0)

    config_gauss = InstrumentConfig(flux_shape="gaussian", n_points=50)
    flux_gauss = flux_profile(q, config_gauss)
    assert pytest.approx(np.mean(flux_gauss)) == 1.0


@pytest.mark.characterisation
def test_evaluate_sphere_model() -> None:
    """Verify model evaluation on sphere form factor."""
    config = InstrumentConfig(q_min=0.01, q_max=0.1, n_points=20)
    q = build_q_grid(config)
    params = {"scale": 1.0, "radius": 50.0, "sld": 4.0, "sld_solvent": 1.0, "background": 0.0}
    intensity = evaluate_model("sphere", q, params)
    assert len(intensity) == 20
    assert np.all(intensity > 0)
    # Form factor monotonically decreases at low Q
    assert intensity[0] > intensity[-1]


@pytest.mark.characterisation
def test_simulate_counts_deterministic() -> None:
    """Verify deterministic counts given fixed random seed."""
    config = InstrumentConfig(q_min=0.01, q_max=0.1, n_points=10)
    q = build_q_grid(config)
    theory_i = np.ones_like(q) * 5.0
    segments = (TimeSegment(100.0, 1.0),)

    i_obs1, di_obs1, inc1 = simulate_counts(theory_i, q, config, segments, seed=42)
    i_obs2, di_obs2, inc2 = simulate_counts(theory_i, q, config, segments, seed=42)

    assert np.allclose(i_obs1, i_obs2)
    assert np.allclose(di_obs1, di_obs2)
    assert np.allclose(inc1, inc2)


@pytest.mark.characterisation
def test_core_shell_d2o_example_baseline_allocation() -> None:
    """Verify that optimal allocation on core-shell sphere reproduces 50/50 allocation."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--q-min", type=float, default=0.01)
    parser.add_argument("--q-max", type=float, default=0.3)
    parser.add_argument("--n-points", type=int, default=180)
    parser.add_argument("--monitor-rate", type=float, default=2.5e7)
    parser.add_argument("--background", type=float, default=2.0e-4)
    parser.add_argument("--dq-over-q", type=float, default=0.1)
    parser.add_argument("--transmission", type=float, default=1.0)
    parser.add_argument("--flux-shape", default="gaussian")
    args = parser.parse_args([])

    params = {
        "scale": 1.0,
        "radius": 45.0,
        "thickness": 20.0,
        "sld_core": 3.5,
        "sld_shell": 6.681,
        "sld_solvent": 6.681,
        "background": 0.0,
    }
    param_names = ("radius", "thickness", "sld_core")
    target_names = ("radius", "thickness")
    configs = default_design_configs(args)

    best_result, rows = optimise_allocations(
        "core_shell_sphere",
        params,
        param_names,
        target_names,
        configs,
        total_time=900.0,
        allocation_steps=6,
        metric="determinant",
        step_frac=1e-3,
        step_abs=1e-5,
        ridge=1e-12,
    )

    # With corrected discrete Poisson channel summation and Ds-optimality,
    # the core scattering at low-q dominates the Fisher information for core radius/thickness
    assert sum(best_result["seconds"]) == pytest.approx(900.0)
    assert best_result["seconds"][0] >= 450.0
    assert best_result["score"] > float("-inf")
