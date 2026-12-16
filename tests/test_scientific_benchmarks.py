"""Scientific validation benchmarks: analytical derivatives and asymptotic physical limits."""

import numpy as np
import pytest

from sans_experiment_design.fisher.derivatives import parameter_derivatives
from sans_experiment_design.simulation.model import evaluate_model


@pytest.mark.scientific
def test_analytical_sphere_contrast_derivative() -> None:
    """Verify numerical contrast derivative against exact analytical solution.

    For a sphere form factor:
        I(q) = (4/3 pi R^3)^2 * (sld - sld_solvent)^2 * [3 j_1(qR) / (qR)]^2
    Therefore:
        dI / d(sld) = 2 / (sld - sld_solvent) * I(q).
    """
    q = np.linspace(0.01, 0.05, 15)
    params = {"scale": 1.0, "radius": 50.0, "sld": 4.0, "sld_solvent": 1.0, "background": 0.0}
    contrast = params["sld"] - params["sld_solvent"]

    intensity, derivatives = parameter_derivatives(
        "sphere",
        q,
        params,
        param_names=("sld",),
        step_frac=1e-4,
        step_abs=1e-6,
        dq_over_q=0.0,
    )

    exact_d_sld = 2.0 / contrast * intensity
    computed_d_sld = derivatives["sld"]

    # Relative difference between numerical and exact analytical derivative must be < 0.1% (1e-3)
    rel_error = np.abs(computed_d_sld - exact_d_sld) / exact_d_sld
    assert np.max(rel_error) < 1e-3


@pytest.mark.scientific
def test_guinier_asymptotic_limit() -> None:
    """Verify Guinier regime limit as q -> 0 for a homogeneous sphere.

    Guinier law:
        ln(I(q)) ~ ln(I(0)) - (R_g^2 / 3) * q^2
    For a sphere of radius R:
        R_g = sqrt(3/5) * R.
    """
    radius = 50.0
    rg_expected = np.sqrt(3.0 / 5.0) * radius  # ~ 38.73 A

    # Guinier valid for q * Rg < 1, so q < 0.025 A^-1
    q = np.linspace(0.002, 0.015, 20)
    params = {"scale": 1.0, "radius": radius, "sld": 3.0, "sld_solvent": 1.0, "background": 0.0}

    intensity = evaluate_model("sphere", q, params, dq_over_q=0.0)

    # Linear fit of ln(I) vs q^2: slope = -Rg^2 / 3
    q_sq = q**2
    ln_i = np.log(intensity)
    slope, intercept = np.polyfit(q_sq, ln_i, 1)

    rg_fitted = np.sqrt(-3.0 * slope)
    assert rg_fitted == pytest.approx(rg_expected, rel=1e-2)


@pytest.mark.scientific
def test_porod_asymptotic_power_law() -> None:
    """Verify Porod regime power law (I ~ q^-4) at high q for a sharp-interface sphere."""
    radius = 80.0
    # Porod regime q*R >> 1, choose high q range with resolution smearing to smooth oscillations
    q = np.linspace(0.15, 0.30, 30)
    params = {"scale": 1.0, "radius": radius, "sld": 4.0, "sld_solvent": 1.0, "background": 0.0}

    intensity = evaluate_model("sphere", q, params, dq_over_q=0.1)

    # Log-log slope d(ln I)/d(ln q) should be close to -4 (within -3.5 to -4.5 due to finite q)
    log_q = np.log(q)
    log_i = np.log(intensity)
    slope, _ = np.polyfit(log_q, log_i, 1)

    assert -4.5 <= slope <= -3.5
