# Dependency Map and Interface Catalog

**Repository:** `SANS-experiment-design`  
**Audit Date:** December 2026  
**Auditor:** Autonomous Scientific Code Auditor & Architect  
**Status:** Read-Only Audit Complete — Pre-Implementation Baseline  

---

## 1. Overview

This document maps all internal module couplings, external runtime dependencies, undeclared/phantom dependencies, and build/system prerequisites across the `SANS-experiment-design` repository.

---

## 2. Internal Dependency Graph

The repository does not currently use a Python package structure (`src/` or `__init__.py`). Top-level scripts import directly from one another based on Python's working directory search path (`sys.path[0]`):

```
                        ┌─────────────────────────────────────────┐
                        │   simulate_nonmagnetic_sans_sasview.py  │
                        │    (InstrumentConfig, TimeSegment,      │
                        │     build_q_grid, evaluate_model,       │
                        │     flux_profile, simulate_counts)      │
                        └──────────────────┬──────────────────────┘
                                           │
                     ┌─────────────────────┴──────────────────────┐
                     │                                            │
                     ▼                                            ▼
   ┌───────────────────────────────────┐        ┌───────────────────────────────────┐
   │    simulate_sans_fisher_sweep.py  │        │ optimize_sans_experiment_design.py│
   │  (Imports: InstrumentConfig,      │        │  (Imports: InstrumentConfig,      │
   │   build_q_grid, evaluate_model,   │        │   TimeSegment, build_q_grid,      │
   │   flux_profile, parse_segments)   │        │   evaluate_model, simulate_counts)│
   └───────────────────────────────────┘        └───────────────────────────────────┘

   ┌───────────────────────────────────┐
   │simulate_Fisherinformation_Jos_SANS│  (Orphaned / Disconnected from SANS pipeline)
   │  (Imports: refnx, refl1d)         │
   └───────────────────────────────────┘
```

### Direct Coupling Points
1. `simulate_sans_fisher_sweep.py` (L15–21):
   ```python
   from simulate_nonmagnetic_sans_sasview import (
       InstrumentConfig,
       build_q_grid,
       evaluate_model,
       flux_profile,
       parse_segments,
   )
   ```
2. `optimize_sans_experiment_design.py` (L16–22):
   ```python
   from simulate_nonmagnetic_sans_sasview import (
       InstrumentConfig,
       TimeSegment,
       build_q_grid,
       evaluate_model,
       simulate_counts,
   )
   ```

**Architectural Risk:** Any refactoring or renaming of symbols in `simulate_nonmagnetic_sans_sasview.py` immediately breaks both downstream scripts without package boundary protections or compiler/linter warnings.

---

## 3. External Dependencies

### Declared Dependencies (`requirements.txt`)
The repository specifies four runtime dependencies:

| Package | Declared Constraint | Installed Version (Audit) | Purpose | Status |
| :--- | :--- | :--- | :--- | :--- |
| `numpy` | `>=1.24` | `2.4.6` | Array math, random sampling, linear algebra, trapezoid integration | Active |
| `sasmodels` | `>=1.0` | `1.1.0` | Core SANS analytic model library and kernel evaluation | Active |
| `sasdata` | `>=0.9` | `0.12.2` | Data1D representation and SasView I/O data structures | Active |
| `matplotlib` | `>=3.8` | `3.11.0` | Quicklook visualization and diagnostic plotting | Active |

### Undeclared / Phantom Dependencies
Found in `simulate_Fisherinformation_Jos_SANS.py`:

| Package | Referenced Symbol(s) | Status in `requirements.txt` | Impact |
| :--- | :--- | :--- | :--- |
| `refnx` | `refnx.reflect.Structure`, `refnx.reflect.ReflectModel` | **MISSING** | Script crashes on import (`ModuleNotFoundError`) if executed. |
| `refl1d` | `refl1d.model.Stack`, `refl1d.probe.QProbe`, `refl1d.experiment.Experiment` | **MISSING** | Script crashes on import (`ModuleNotFoundError`) if executed. |

### System & C-Compiler Prerequisites
- **`sasmodels` Execution Engine:** `sasmodels` compiles C form factor kernels on-the-fly using OpenCL or a host C compiler (e.g. GCC/Clang/MSVC/TinyCC). If no C compiler or OpenCL runtime is available, it falls back to pure Python execution, which carries an execution penalty of $10\times$ to $100\times$. This requirement is completely undocumented in `README.md`.
- **Platform Line Endings:** The repository files are tracked with Unix LF endings in Git, but local working copies on Windows machines are subject to CRLF modifications unless controlled by `.gitattributes`.

---

## 4. File-Based Data Dependencies & Coupling

The repository relies on loose ASCII and JSON file outputs with implicit name conventions:

| Source Script | Output File Name / Pattern | Downstream Consumer / Contract | Missing Validations |
| :--- | :--- | :--- | :--- |
| `simulate_nonmagnetic_sans_sasview.py` | `simulated_nonmagnetic_sans.dat` | External: SasView or plotting | No version/parameter metadata in ASCII header |
| `simulate_nonmagnetic_sans_sasview.py` | `cylinder_simulated.dat` | Committed reference artifact | No automated regression test verifies bitwise or numerical drift |
| `simulate_sans_fisher_sweep.py` | `<prefix>_summary.dat` | External plotting | Header column names have no units |
| `simulate_sans_fisher_sweep.py` | `<prefix>_qcurve.dat` | External plotting | 6 columns without schema definition |
| `optimize_sans_experiment_design.py` | `<prefix>_best_design.json` | Inspection / downstream scripting | Schema not enforced by JSONSchema or Pydantic |
| `optimize_sans_experiment_design.py` | `<prefix>_best_simulated.dat` | Downstream analysis | 6 columns with `config_index` float column |
| `optimize_sans_experiment_design.py` | `<prefix>_best_fisher.dat` | Downstream analysis | Plain matrix text without provenance |
| `optimize_sans_experiment_design.py` | `<prefix>_best_covariance.dat` | Downstream analysis | Plain matrix text without provenance |
| `simulate_Fisherinformation_Jos_SANS.py` | `data/directbeams/OFFSPEC_*.dat` | Expected input | **CRITICAL:** Directory `data/directbeams` does not exist in repository. |

---

## 5. Tooling and Environment Gaps

1. **No Project Configuration:** No `pyproject.toml`, `setup.cfg`, or `setup.py`. The repository cannot be installed via `pip install -e .`.
2. **No Linter or Formatter:** No configuration for `ruff`, `flake8`, `black`, or `isort`.
3. **No Static Type Checking:** No configuration for `mypy` or `pyright`. Scripts use partial type hints (`TimeSegment`, `InstrumentConfig`), but major functions lack complete type coverage.
4. **No CI/CD Pipeline:** No `.github/workflows/` directory. Commits and pull requests are not tested automatically against Python versions or operating systems.
5. **No Dependency Locking:** No lockfile (`requirements.lock`, `pixi.lock`, or `poetry.lock`) exists to guarantee reproducible scientific environments over time.
