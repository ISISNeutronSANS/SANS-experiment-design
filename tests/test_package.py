"""Smoke tests for sans_experiment_design package."""

import sans_experiment_design


def test_package_version() -> None:
    """Verify package version is defined."""
    assert sans_experiment_design.__version__ == "0.1.0"
