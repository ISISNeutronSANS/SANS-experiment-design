# Architecture Assessment and System Overview

**Repository:** `SANS-experiment-design`  
**Audit Date:** December 2026  
**Auditor:** Autonomous Scientific Code Auditor & Architect  
**Status:** Read-Only Audit Complete — Pre-Implementation Baseline  

---

## 1. Executive Summary

The `SANS-experiment-design` repository provides proof-of-concept simulation and optimal experimental design tools for nonmagnetic Small-Angle Neutron Scattering (SANS). It is inspired by reflectometry experimental design frameworks (specifically the HOGBEN algorithm developed at ISIS / STFC) and leverages the SasView modeling ecosystem (`sasmodels` for theoretical scattering intensity calculation and `sasdata` for 1D dataset representation).

The current codebase consists of four standalone, monolithic Python scripts in the root directory, accompanied by generated data artifacts (`.dat`, `.png`, `.json`). Architectural directories (`docs/`, `gui/`, `reduction/`, `scientific/`, `tests/`) exist with component-level `AGENTS.md` governance files, but currently contain zero source code, zero tests, and zero configuration files.

---

## 2. Current Component Architecture

```
C:\ISIS_SAS_project\SANS-experiment-design\
├── AGENTS.md                                # Root governance & development workflow
├── REHABILITATION.md                        # Codebase audit & rehabilitation guidelines
├── ReleaseNotesGuides.md                    # Release note documentation standards
├── README.md                                # Project summary & execution examples
├── requirements.txt                         # Runtime dependencies (numpy, sasmodels, sasdata, matplotlib)
│
├── simulate_nonmagnetic_sans_sasview.py     # Component A: Core forward SANS simulator
├── simulate_sans_fisher_sweep.py            # Component B: 1D Fisher sensitivity & parameter sweep
├── optimize_sans_experiment_design.py       # Component C: Multi-configuration beamtime allocation optimizer
├── simulate_Fisherinformation_Jos_SANS.py   # Component D: Legacy reflectometry script (extraneous prototype)
│
├── docs/AGENTS.md                           # Documentation component guidelines (empty directory)
├── gui/AGENTS.md                            # GUI component guidelines (empty directory)
├── reduction/AGENTS.md                      # Reduction component guidelines (empty directory)
├── scientific/AGENTS.md                     # Scientific algorithm guidelines (empty directory)
├── tests/AGENTS.md                          # Testing & fixtures guidelines (empty directory)
│
└── [Sample Artifacts]                       # Generated ASCII .dat, PNG plots, JSON design files
```

### Component Breakdown

#### Component A: Forward SANS Simulation (`simulate_nonmagnetic_sans_sasview.py`)
- **Purpose:** Computes theoretical differential scattering cross-section $I(q)$ using `sasmodels` analytic models, applies simulated Poisson counting statistics across specified time segments, and outputs SasView-compatible ASCII data tables (`.dat`) and quicklook diagnostic plots (`.png`).
- **Interfaces & Types:**
  - `InstrumentConfig`: `@dataclass` defining $Q$ bounds, bin count, monitor rate, background, resolution, transmission, and flux profile shape.
  - `TimeSegment`: `@dataclass` defining segment duration in seconds and monitor scaling factor.
  - `build_q_grid(config)`: Generates geometric $Q$ grid via `np.geomspace`.
  - `flux_profile(q, config)`: Evaluates synthetic normalized incident flux profile (Gaussian or flat).
  - `evaluate_model(model_name, q, params)`: Instantiates `sasmodels.core.load_model` and calls `sasmodels.direct_model.DirectModel`.
  - `simulate_counts(...)`: Generates Poisson random counts given expected incident counts and $I_{theory}$.
  - `to_data1d(...)`: Packages arrays into a `sasdata.dataloader.data_info.Data1D` object.
  - `save_ascii(...)`: Serializes data table into 5-column ASCII file.

#### Component B: 1D Fisher Sensitivity Sweep (`simulate_sans_fisher_sweep.py`)
- **Purpose:** Sweeps a single structural model parameter over a specified interval, estimates local partial derivatives $\frac{\partial I(q)}{\partial \theta}$ using finite differences, and computes Fisher information density versus $Q$ alongside integrated sensitivity metrics.
- **Interfaces & Coupling:**
  - Directly imports `InstrumentConfig`, `build_q_grid`, `evaluate_model`, `flux_profile`, and `parse_segments` from `simulate_nonmagnetic_sans_sasview`.
  - Computes per-point Poisson Fisher density: $F(q) = \text{incident}(q) \cdot \frac{(\partial I / \partial \theta)^2}{I(q) + \text{bkg}}$.
  - Integrates over $Q$ via `np.trapezoid(fisher_q, q)` to produce a scalar Fisher summary curve.

#### Component C: Multi-Parameter Experiment Design Optimizer (`optimize_sans_experiment_design.py`)
- **Purpose:** Implements a discrete beamtime allocation search over a set of candidate instrument configurations (e.g., low-$Q$ vs. high-$Q$ configurations) subject to a total beamtime constraint $T_{total}$. Evaluates multi-parameter Fisher information matrices $\mathcal{I}_{ij}$ and posterior covariance matrices $\Sigma = \mathcal{I}^{-1}$, optimizing optimal design criteria (D-optimality, A-optimality, E-optimality).
- **Interfaces & Coupling:**
  - Imports simulation primitives from `simulate_nonmagnetic_sans_sasview`.
  - `MeasurementConfig`: `@dataclass(frozen=True)` encapsulating configuration name, `InstrumentConfig`, and `monitor_scale`.
  - `parameter_derivatives(...)`: Finite-difference gradient vector for arbitrary parameter lists.
  - `fisher_matrix_for_config(...)`: Computes configuration-specific Fisher matrix using finite differences and incident count rates.
  - `compositions(total, parts)`: Combinatorial generator yielding all integer partitions of discrete allocation steps.
  - `score_design(fisher, target_indices, metric, ridge)`: Inverts Fisher matrix using Moore-Penrose pseudo-inverse with Tikhonov regularization (`ridge`), scoring candidate allocations.
  - `simulate_best_data(...)`: Generates realistic multi-configuration synthetic dataset for the winning design.

#### Component D: Extraneous Reflectometry Prototype (`simulate_Fisherinformation_Jos_SANS.py`)
- **Purpose / Status:** An orphaned neutron reflectometry simulation script referencing `refnx` and `refl1d` packages, polarized spin states (`mm`, `mp`, `pm`, `pp`), and non-existent OFFSPEC direct beam files.
- **Architectural Finding:** Completely dead and foreign code in a SANS repository. It contains zero SANS logic and fails on import.

---

## 3. Data Flow and Execution Workflows

### Workflow 1: Single Forward Simulation
```
CLI Args (--model, --params, --segments, --q-min/max)
   │
   ▼
InstrumentConfig & TimeSegments
   │
   ├──▶ build_q_grid() ───────────────▶ q [np.ndarray]
   │                                      │
   ├──▶ evaluate_model() ─────────────▶ I_theory(q) [np.ndarray]
   │                                      │
   └──▶ flux_profile()                    │
          │                               ▼
          └────────────────────────▶ simulate_counts()
                                          │
                                          ├──▶ I_obs, dI_obs, incident
                                          │
                                          ▼
                                   save_ascii() ──▶ simulated_nonmagnetic_sans.dat
                                   maybe_plot() ──▶ simulated_nonmagnetic_sans.png
```

### Workflow 2: Multi-Configuration Experiment Design Optimization
```
CLI Args (--model, --params, --fisher-params, --target-params, --total-time, --configs)
   │
   ▼
Candidate MeasurementConfigs [K configs]
   │
   ▼
For each config:
   ├── parameter_derivatives() ──▶ dI/dtheta_i
   └── fisher_matrix_for_config() ──▶ F_unit (per-unit-time Fisher matrix)
   │
   ▼
compositions(allocation_steps, K)
   │
   ▼  [Search Loop]
For each candidate allocation (t_1, ..., t_K):
   ├── F_total = SUM_k (t_k * F_unit,k)
   ├── covariance = pinv(F_total + ridge * I)
   └── score = score_design(F_total, metric, target_indices)
   │
   ▼
Select Best Allocation (max score)
   │
   ├── write_summary_table() ──▶ *_allocation_summary.dat
   ├── write_matrix()         ──▶ *_best_fisher.dat, *_best_covariance.dat
   ├── write_design_report()  ──▶ *_best_design.json
   └── simulate_best_data()   ──▶ *_best_simulated.dat
```

---

## 4. Current Architectural Deficiencies

1. **No Modular Packaging:** The repository lacks `pyproject.toml`, `setup.py`, or a `src/` directory. Functions are imported across standalone CLI scripts via top-level module imports (`from simulate_nonmagnetic_sans_sasview import ...`), preventing clean installation, versioning, or library usage.
2. **Coupling of CLI and Scientific Computation:** Argument parsing, business logic, scientific evaluation, file serialization, and plotting are mingled in single files and monolithic `main()` functions.
3. **Missing Abstractions:**
   - No formal abstraction for a SANS instrument (e.g., detector geometry, wavelength spectrum, solid angle, collimation).
   - No formal abstraction for an Experiment or Sample (contrast variations, buffer subtraction, sample thickness/area).
   - No abstraction for derivative engines (finite differences are hardcoded; automatic or analytical derivatives cannot be substituted).
4. **Fragile Serialization:** Hardcoded space-delimited ASCII writer lacks metadata headers (model name, parameter values, timestamp, git commit, random seed, instrument parameters), preventing data provenance verification.
5. **No Test Harness:** Zero automated unit, integration, characterisation, or regression tests.

---

## 5. Target Architecture (Post-Rehabilitation)

To align with STFC / ISIS software standards and the repository's component guidelines (`scientific/`, `reduction/`, `docs/`, `tests/`), the architecture should transition to a modular Python package:

```
SANS-experiment-design/
├── pyproject.toml                     # Modern build & dependency specification (PEP 517/621)
├── README.md
├── requirements.txt
├── src/
│   └── sans_experiment_design/        # Primary Python package
│       ├── __init__.py
│       ├── core/                      # Data structures & contracts
│       │   ├── __init__.py
│       │   ├── config.py              # InstrumentConfig, MeasurementConfig, TimeSegment
│       │   ├── sample.py              # Sample description, contrast, thickness, transmission
│       │   └── results.py             # DesignResult, AllocationSummary, FisherResult
│       ├── simulation/                # SANS Forward modeling
│       │   ├── __init__.py
│       │   ├── sasmodels_adapter.py   # SasView direct model evaluation with resolution smearing
│       │   ├── instrument.py          # Wavelength-Q mapping, detector solid angle, flux profile
│       │   └── noise.py               # Poisson statistics, dark counts, buffer subtraction
│       ├── fisher/                    # Fisher Information Engine
│       │   ├── __init__.py
│       │   ├── derivatives.py         # Robust numerical & analytical gradients
│       │   ├── matrix.py              # Discrete Poisson channel Fisher matrix summation
│       │   └── metrics.py             # D-optimality (Schur complement), A-optimality, E-optimality
│       ├── optimization/              # Experiment design optimizers
│       │   ├── __init__.py
│       │   ├── discrete_search.py     # Grid / integer composition allocation search
│       │   └── continuous.py          # Continuous allocation & contrast search (SLSQP / Bayesian)
│       ├── io/                        # Data serialization & provenance
│       │   ├── __init__.py
│       │   ├── ascii.py               # Metadata-rich SasView-compliant ASCII tables
│       │   └── json_report.py         # Provenance-rich JSON design export
│       └── cli/                       # Command-line entry points
│           ├── __init__.py
│           ├── simulate.py            # CLI wrapper for forward simulation
│           ├── sweep.py               # CLI wrapper for parameter sensitivity sweeps
│           └── optimize.py            # CLI wrapper for experiment design optimization
└── tests/                             # Comprehensive test harness
    ├── conftest.py                    # Fixtures and test helpers
    ├── characterisation/              # Baseline preservation tests
    ├── unit/                          # Isolated module unit tests
    ├── integration/                   # Full pipeline integration tests
    └── scientific/                    # Analytical benchmarks, invariants, and limiting cases
```

This structure cleanly decouples scientific calculation from CLI and I/O concerns, restores modularity, and enables thorough automated verification.
