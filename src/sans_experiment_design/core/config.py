"""Instrument, measurement, and contrast configuration data structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class ContrastConfig:
    """Solvent contrast configuration for SANS experiment design."""

    name: str = "d2o"
    sld_solvent: float = 6.36  # 10^-6 A^-2 (D2O SLD)
    background: float = 2.0e-4  # Incoherent scattering background (cm^-1)
    transmission: float = 1.0  # Sample transmission factor
    d2o_fraction: Optional[float] = None  # Optional D2O volume fraction [0, 1]

    @classmethod
    def from_d2o_fraction(
        cls,
        fraction: float,
        name: Optional[str] = None,
        sld_h2o: float = -0.56,
        sld_d2o: float = 6.36,
        bkg_h2o: float = 0.8,
        bkg_d2o: float = 2.0e-4,
        trans_h2o: float = 0.5,
        trans_d2o: float = 1.0,
    ) -> ContrastConfig:
        """Construct contrast config by interpolating H2O/D2O properties."""
        f = max(0.0, min(1.0, fraction))
        sld = f * sld_d2o + (1.0 - f) * sld_h2o
        bkg = f * bkg_d2o + (1.0 - f) * bkg_h2o
        trans = f * trans_d2o + (1.0 - f) * trans_h2o
        tag = name or f"d2o_{int(round(f * 100))}"
        return cls(name=tag, sld_solvent=sld, background=bkg, transmission=trans, d2o_fraction=f)


@dataclass
class InstrumentConfig:
    """Instrument and sample parameters for nonmagnetic SANS simulation.

    Default values represent the ISIS LARMOR instrument with a standard 1 mm cuvette:
    - Sample path length: 1 mm (0.1 cm)
    - Sample area: 8 mm x 8 mm (0.64 cm^2)
    - Detector efficiency: 0.9
    - Solid angle per pixel: (8mm / 4000mm)^2 = 4.0e-6 sr
    """

    instrument_name: str = "LARMOR"
    q_min: float = 0.002
    q_max: float = 0.3
    n_points: int = 160
    monitor_rate: float = 2.5e7
    background: float = 2.0e-4
    dq_over_q: float = 0.1
    transmission: float = 1.0
    flux_shape: str = "gaussian"

    # Physical calibration parameters
    sample_thickness_cm: float = 0.1  # 1 mm path length = 0.1 cm
    sample_area_cm2: float = 0.64  # 8 mm x 8 mm = 0.64 cm^2
    detector_efficiency: float = 0.9  # Detector efficiency = 0.9
    solid_angle_per_pixel: float = (8.0 / 4000.0) ** 2  # (8mm / 4000mm)^2 = 4e-6 sr
    pixels_per_q_bin: float = 1.0  # Number of detector pixels averaged per Q channel
    calibration_scale: float = 1.0  # Optional scaling multiplier

    @property
    def calibration_factor(self) -> float:
        """Physical calibration factor K = A_sample * d_sample * DeltaOmega * epsilon * scale [cm^3 * sr].

        Converts macroscopic differential cross-section I(q) in cm^-1 to scattered probability
        per incident neutron.
        """
        solid_angle = self.solid_angle_per_pixel * self.pixels_per_q_bin
        return (
            self.sample_area_cm2
            * self.sample_thickness_cm
            * solid_angle
            * self.detector_efficiency
            * self.calibration_scale
        )


@dataclass
class TimeSegment:
    """A duration of measurement with an optional monitor intensity multiplier."""

    seconds: float
    monitor_scale: float = 1.0


@dataclass(frozen=True)
class MeasurementConfig:
    """A discrete measurement setting combining instrument configuration and optional contrast."""

    name: str
    instrument: InstrumentConfig
    monitor_scale: float = 1.0
    contrast: Optional[ContrastConfig] = None
