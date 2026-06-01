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
