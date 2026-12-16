"""Tests verifying instrumental resolution smearing (dq/q) in model evaluations."""

import numpy as np
import pytest

from sans_experiment_design.simulation.model import evaluate_model


@pytest.mark.scientific
def test_instrumental_resolution_smearing_broadens_minima() -> None:
    """Verify that dq/q resolution smearing broadens form factor minima.

    For an monodisperse sphere, the first form factor minimum occurs near q*R ~ 4.493.
    Un-smeared, the theoretical minimum approaches zero (or incoherent background).
    With 10% resolution smearing (dq/q = 0.1), the minimum is smeared out and significantly higher.
    """
    radius = 60.0
    # First minimum of sphere is at q = 4.4934 / 60 ~ 0.0749 A^-1
    q_min_expected = 4.4934 / radius
    q = np.linspace(q_min_expected - 0.02, q_min_expected + 0.02, 50)
    params = {"scale": 1.0, "radius": radius, "sld": 4.0, "sld_solvent": 1.0, "background": 0.0}

    # Evaluate without smearing (dq_over_q = 0.0)
    i_unsmeared = evaluate_model("sphere", q, params, dq_over_q=0.0)
    min_unsmeared = np.min(i_unsmeared)

    # Evaluate with 10% resolution smearing (dq_over_q = 0.1)
    i_smeared = evaluate_model("sphere", q, params, dq_over_q=0.1)
    min_smeared = np.min(i_smeared)

    # Smeared minimum must be significantly higher than the unsmeared minimum
    assert min_smeared > min_unsmeared * 10.0
