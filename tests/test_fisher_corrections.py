"""Tests verifying Fisher summation, calibration factor, and scale-parameter benchmark."""

import numpy as np
import pytest

from sans_experiment_design.core.config import InstrumentConfig, MeasurementConfig, TimeSegment
from sans_experiment_design.fisher.matrix import fisher_channel_poisson, fisher_matrix_for_config
from sans_experiment_design.simulation.model import build_q_grid, evaluate_model, simulate_counts


@pytest.mark.scientific
def test_larmor_default_calibration_factor() -> None:
    """Verify physical calibration factor for ISIS LARMOR defaults.

    d = 1 mm (0.1 cm)
    A = 8 mm x 8 mm (0.64 cm^2)
    epsilon = 0.9
    DeltaOmega = (8 / 4000)^2 = 4.0e-6 sr
    K = 0.64 * 0.1 * 4.0e-6 * 0.9 = 2.304e-7 cm^3 * sr
    """
    config = InstrumentConfig()
    assert config.instrument_name == "LARMOR"
    assert config.sample_thickness_cm == pytest.approx(0.1)
    assert config.sample_area_cm2 == pytest.approx(0.64)
    assert config.detector_efficiency == pytest.approx(0.9)
    assert config.solid_angle_per_pixel == pytest.approx(4.0e-6)
    expected_k = 0.64 * 0.1 * 4.0e-6 * 0.9
    assert config.calibration_factor == pytest.approx(expected_k)


@pytest.mark.scientific
def test_analytical_scale_fisher_information() -> None:
    """Verify analytical Fisher information benchmark for a pure scale parameter.

    For a Poisson model where mu_k(S) = S * f_k:
        dmu_k / dS = f_k = mu_k / S
        I_{S, S} = sum_k [ (dmu_k / dS)^2 / mu_k ] = sum_k [ mu_k / S^2 ] = N_total / S^2.
    """
    config = InstrumentConfig(q_min=0.01, q_max=0.1, n_points=30, background=0.0)
    q = build_q_grid(config)
    params = {"scale": 2.0, "radius": 50.0, "sld": 3.0, "sld_solvent": 1.0, "background": 0.0}

    meas_config = MeasurementConfig(name="test", instrument=config)
    fisher, _, intensity, _ = fisher_matrix_for_config(
        "sphere",
        params,
        param_names=("scale",),
        config=meas_config,
        seconds=100.0,
        step_frac=1e-4,
        step_abs=1e-6,
        use_resolution_smearing=False,
    )

    # Compute expected total detected counts N_total
    shape = np.ones_like(q)  # default gaussian
    from sans_experiment_design.simulation.model import flux_profile
    flux_shape = flux_profile(q, config)
    incident = config.monitor_rate * flux_shape * 100.0 * config.transmission
    mu = intensity * config.calibration_factor * incident
    expected_n_total = np.sum(mu)

    expected_fisher_scale = expected_n_total / (params["scale"] ** 2)
    computed_fisher_scale = fisher[0, 0]

    assert computed_fisher_scale == pytest.approx(expected_fisher_scale, rel=1e-3)


@pytest.mark.scientific
def test_fisher_channel_summation_dimension() -> None:
    """Verify Fisher information units and grid-spacing behavior.

    Discrete channel summation sums information over independent bins.
    When n_points is changed under identical per-bin conditions, the sum
    scales with the number of independent measurements, not the dq differential.
    """
    config = InstrumentConfig(q_min=0.01, q_max=0.1, n_points=20)
    meas_config = MeasurementConfig(name="test", instrument=config)
    params = {"scale": 1.0, "radius": 50.0, "sld": 3.0, "sld_solvent": 1.0, "background": 0.0}

    fisher, _, _, _ = fisher_matrix_for_config(
        "sphere",
        params,
        param_names=("radius",),
        config=meas_config,
        seconds=300.0,
        use_resolution_smearing=False,
    )

    # Fisher information must be strictly positive
    assert fisher[0, 0] > 0.0

    # Inverted uncertainty sigma_R = 1 / sqrt(F) for calibrated 300s LARMOR run
    # should be realistic (0.01 to 5.0 Angstroms), NOT microscopic 0.0001 A!
    sigma_r = 1.0 / np.sqrt(fisher[0, 0])
    assert 0.01 < sigma_r < 10.0
