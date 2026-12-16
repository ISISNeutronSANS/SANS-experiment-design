"""Tests for Ds-optimality, robust numerical derivatives, and solvent contrast variation."""

import numpy as np
import pytest

from sans_experiment_design.core.config import (
    ContrastConfig,
    InstrumentConfig,
    MeasurementConfig,
)
from sans_experiment_design.fisher.derivatives import parameter_derivatives
from sans_experiment_design.optimization.allocations import (
    build_contrast_configurations,
    optimise_allocations,
)
from sans_experiment_design.optimization.scoring import covariance_from_fisher, score_design
from sans_experiment_design.simulation.model import build_q_grid


@pytest.mark.unit
def test_derivatives_with_negative_sld() -> None:
    """Verify that numerical derivatives handle negative SLD parameters without clamping."""
    config = InstrumentConfig(q_min=0.01, q_max=0.1, n_points=10)
    q = build_q_grid(config)

    # Negative SLD contrast (e.g. titanium or negative contrast particle)
    params = {"scale": 1.0, "radius": 40.0, "sld": -1.5, "sld_solvent": 1.0, "background": 0.0}

    intensity, derivatives = parameter_derivatives(
        "sphere",
        q,
        params,
        param_names=("sld", "sld_solvent"),
        step_frac=1e-3,
        step_abs=1e-5,
    )

    # For sphere form factor I ~ (sld - sld_solvent)^2
    # At sld = -1.5 and sld_solvent = 1.0, contrast = -2.5.
    # dI / d(sld) = 2 * (sld - sld_solvent) * P(q) < 0
    # dI / d(sld_solvent) = -2 * (sld - sld_solvent) * P(q) > 0
    assert np.all(derivatives["sld"] < 0)
    assert np.all(derivatives["sld_solvent"] > 0)
    assert np.allclose(derivatives["sld"], -derivatives["sld_solvent"], rtol=1e-3)


@pytest.mark.unit
def test_ds_optimality_schur_complement() -> None:
    """Verify that D_s-optimality properly evaluates target parameter covariance."""
    # Construct a 3x3 synthetic Fisher matrix with high correlation between target and nuisance
    # Target params: indices [0, 1]. Nuisance param: index [2].
    fisher = np.array([
        [100.0, 10.0, 40.0],
        [10.0, 80.0, 30.0],
        [40.0, 30.0, 50.0],
    ])

    score, cov = score_design(fisher, target_indices=[0, 1], metric="determinant", ridge=1e-12)

    # Target covariance is cov[0:2, 0:2]
    target_cov = cov[0:2, 0:2]
    expected_score = -float(np.linalg.slogdet(target_cov)[1])

    assert score == pytest.approx(expected_score)
    # Target covariance determinant must be strictly positive
    assert np.linalg.det(target_cov) > 0


@pytest.mark.integration
def test_contrast_variation_configuration_generation() -> None:
    """Verify generation of Cartesian product between instrument configs and contrast states."""
    inst_low = InstrumentConfig(q_min=0.002, q_max=0.03)
    inst_high = InstrumentConfig(q_min=0.03, q_max=0.3)
    base_configs = (
        MeasurementConfig(name="low_q", instrument=inst_low),
        MeasurementConfig(name="high_q", instrument=inst_high),
    )

    contrasts = (
        ContrastConfig.from_d2o_fraction(0.0, name="0_d2o"),
        ContrastConfig.from_d2o_fraction(0.5, name="50_d2o"),
        ContrastConfig.from_d2o_fraction(1.0, name="100_d2o"),
    )

    combined = build_contrast_configurations(base_configs, contrasts)
    # 2 instrument configs x 3 contrast points = 6 candidate measurement configurations
    assert len(combined) == 6
    names = [c.name for c in combined]
    assert "low_q_0_d2o" in names
    assert "low_q_100_d2o" in names
    assert "high_q_50_d2o" in names

    # Check contrast SLD values interpolated correctly
    c_100 = next(c for c in combined if c.name == "low_q_100_d2o")
    assert c_100.contrast.sld_solvent == pytest.approx(6.36)
    c_0 = next(c for c in combined if c.name == "low_q_0_d2o")
    assert c_0.contrast.sld_solvent == pytest.approx(-0.56)


@pytest.mark.integration
def test_contrast_variation_allocation_optimization() -> None:
    """Verify beamtime allocation optimization across multiple contrast states."""
    inst = InstrumentConfig(q_min=0.01, q_max=0.2, n_points=40)
    base_configs = (MeasurementConfig(name="sans", instrument=inst),)

    # Core-shell particle: core radius 40, thickness 15, sld_core=3.5, sld_shell=1.5
    # Two contrast states: D2O (6.36) and H2O (-0.56)
    contrasts = (
        ContrastConfig(name="h2o", sld_solvent=-0.56, background=0.5, transmission=0.6),
        ContrastConfig(name="d2o", sld_solvent=6.36, background=0.001, transmission=0.95),
    )
    configs = build_contrast_configurations(base_configs, contrasts)

    params = {
        "scale": 1.0,
        "radius": 40.0,
        "thickness": 15.0,
        "sld_core": 3.5,
        "sld_shell": 1.5,
        "sld_solvent": 6.36,
        "background": 0.0,
    }

    best_result, rows = optimise_allocations(
        "core_shell_sphere",
        params,
        param_names=("radius", "thickness", "sld_core"),
        target_names=("radius", "thickness"),
        configs=configs,
        total_time=600.0,
        allocation_steps=6,
        metric="determinant",
        step_frac=1e-3,
        step_abs=1e-5,
    )

    # Total allocated time must sum to total_time
    assert sum(best_result["seconds"]) == pytest.approx(600.0)
    # Both configurations should receive non-negative dwell times
    assert all(t >= 0.0 for t in best_result["seconds"])
    assert best_result["score"] > float("-inf")
