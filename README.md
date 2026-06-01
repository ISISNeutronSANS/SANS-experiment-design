# Simulate_SANS

Small simulation project for nonmagnetic SANS experiments using the SasView ecosystem:

- `sasmodels` for model intensity calculation
- `sasdata` for standard `Data1D` data structure handling

The repository still contains the original reflectometry-oriented script:

- `simulate_Fisherinformation_Jos_SANS.py`

This project adds:

- `simulate_nonmagnetic_sans_sasview.py` for nonmagnetic SANS simulation
- `simulate_sans_fisher_sweep.py` for Fisher-like sensitivity parameter sweeps
- `requirements.txt` with the required Python dependencies

## 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 2. Run a basic simulation

```bash
python simulate_nonmagnetic_sans_sasview.py
```

This writes:

- `simulated_nonmagnetic_sans.dat` (columns: `q`, `I`, `dI`, `I_theory`, `incident_counts`)

Use `--plot` to also generate `simulated_nonmagnetic_sans.png`.

## 3. Example with custom model parameters

```bash
python simulate_nonmagnetic_sans_sasview.py \
	--model cylinder \
	--params '{"scale":1.0,"radius":40.0,"length":220.0,"sld":4.0,"sld_solvent":1.0,"background":0.0}' \
	--q-min 0.003 \
	--q-max 0.35 \
	--n-points 220 \
	--segments '300:1.0,1200:0.8' \
	--background 3e-4 \
	--seed 42 \
	--output cylinder_simulated.dat \
	--plot
```

## 4. Notes

- The simulator is nonmagnetic by design.
- Counting noise is Poisson-distributed.
- Q-grid is geometric (`np.geomspace`) to resemble common reduced SANS data spacing.
- Output `.dat` is ASCII and can be loaded in SasView.

## 5. Fisher-like Sensitivity Sweep

Sweep one model parameter (for example `radius`) and compute:

- Integrated Fisher-like metric vs swept parameter
- Per-q Fisher density curve at a representative parameter value

Example:

```bash
python simulate_sans_fisher_sweep.py \
	--model sphere \
	--params '{"scale":1.0,"radius":60.0,"sld":3.0,"sld_solvent":1.0,"background":0.0}' \
	--sweep-param radius \
	--sweep-min 20 \
	--sweep-max 140 \
	--sweep-n 30 \
	--segments '300:1.0,1200:0.8' \
	--output-prefix sphere_radius_fisher \
	--plot
```

Generated outputs:

- `sphere_radius_fisher_summary.dat`
	- columns: swept parameter, integrated Fisher metric, integrated sensitivity metric
- `sphere_radius_fisher_qcurve.dat`
	- columns: `q`, Fisher density, cumulative Fisher fraction, `I(q)`, `dI/dtheta`, incident counts
- `sphere_radius_fisher.png` if `--plot` is enabled

## 6. HOGBEN-style SANS Experiment Design

The repository now also includes a multi-parameter Fisher-matrix workflow that is closer to the reflectometry/HOGBEN approach:

- define a set of candidate SANS measurement configurations
- allocate a fixed total beam time across those configurations
- rank the allocations with a Fisher-information objective
- generate realistic Poisson-limited synthetic data for the selected design

Example:

```bash
python optimize_sans_experiment_design.py \
	--model sphere \
	--params '{"scale":1.0,"radius":60.0,"sld":3.0,"sld_solvent":1.0,"background":0.0}' \
	--fisher-params radius,sld \
	--target-params radius,sld \
	--total-time 1800 \
	--allocation-steps 12 \
	--metric determinant \
	--output-prefix sphere_design \
	--plot
```

By default the script searches over a simple two-configuration design space split into low-q and high-q coverage. You can override that with `--design-configs` and a JSON list, for example:

```bash
python optimize_sans_experiment_design.py \
	--design-configs '[
	  {"name":"low_q","q_min":0.002,"q_max":0.02,"n_points":80,"monitor_scale":1.2},
	  {"name":"mid_q","q_min":0.02,"q_max":0.08,"n_points":80,"monitor_scale":1.0},
	  {"name":"high_q","q_min":0.08,"q_max":0.3,"n_points":100,"monitor_scale":0.7}
	]'
```

Generated outputs:

- `sphere_design_allocation_summary.dat`
	- score, tested dwell times for each configuration, and estimated parameter uncertainties
- `sphere_design_best_fisher.dat`
	- Fisher matrix for the chosen design
- `sphere_design_best_covariance.dat`
	- regularized covariance estimate from the Fisher matrix
- `sphere_design_best_simulated.dat`
	- realistic synthetic SANS data with columns `q`, `I`, `dI`, `I_theory`, incident counts, and configuration index
- `sphere_design_best_design.json`
	- machine-readable summary of the chosen design
- `sphere_design.png` if `--plot` is enabled

### Example: core-shell sphere contrast-matched to D2O

The following example uses a `core_shell_sphere` model over `q = 0.01-0.3 A^-1` and fixes the shell contrast to the D2O scattering length density, `6.681 x 10^-6 A^-2`.

```bash
python optimize_sans_experiment_design.py \
	--model core_shell_sphere \
	--params '{"scale":1.0,"radius":45.0,"thickness":20.0,"sld_core":3.5,"sld_shell":6.681,"sld_solvent":6.681,"background":0.0}' \
	--fisher-params radius,thickness,sld_core \
	--target-params radius,thickness \
	--q-min 0.01 \
	--q-max 0.3 \
	--n-points 180 \
	--total-time 900 \
	--allocation-steps 6 \
	--output-prefix core_shell_d2o_example
```

In this setup, `sld_shell = sld_solvent = 6.681`, so the shell is contrast-matched to the D2O solvent and contributes minimally to the measured scattering. That makes this a useful design-study case when the experimental objective is to recover the remaining structural parameters of the particle, here the core radius and shell thickness, under contrast-matched conditions.

For the validated example above, the optimizer selected an even split between the default low-q and high-q measurement configurations:

- `low_q = 450 s`
- `high_q = 450 s`

The run writes:

- `core_shell_d2o_example_allocation_summary.dat`
- `core_shell_d2o_example_best_fisher.dat`
- `core_shell_d2o_example_best_covariance.dat`
- `core_shell_d2o_example_best_simulated.dat`
- `core_shell_d2o_example_best_design.json`

This example optimizes the experiment design for a D2O-matched sample. It does not yet optimize the sample composition itself to find the match point; instead it assumes the match point is already known and uses the Fisher matrix to allocate beam time efficiently.
