# Scientific Models, Assumptions, and Validation

**Repository:** `SANS-experiment-design`  
**Audit Date:** December 2026  
**Auditor:** Autonomous Scientific Code Auditor & Architect  
**Status:** Read-Only Audit Complete — Pre-Implementation Baseline  

---

## 1. Physical and Mathematical Foundations

### 1.1 Macroscopic Small-Angle Neutron Scattering (SANS)
In an elastic neutron scattering experiment, the observable quantity is the macroscopic differential scattering cross-section per unit sample volume:

$$\frac{d\Sigma}{d\Omega}(\mathbf{q}) = \frac{1}{V} \frac{d\sigma}{d\Omega}(\mathbf{q}) \quad [\text{units: } \text{cm}^{-1}]$$

For an isotropic, monodisperse, centrosymmetric particulate system without interparticle correlations (dilute regime), the scattering cross-section simplifies to:

$$I(q) = \frac{d\Sigma}{d\Omega}(q) = \phi \cdot V_p \cdot (\Delta\rho)^2 \cdot P(q) + B_{incoh}$$

where:
- $q = \frac{4\pi}{\lambda}\sin(\theta/2)$ is the magnitude of the scattering vector [$\text{\AA}^{-1}$].
- $\phi$ is the particle volume fraction [dimensionless].
- $V_p$ is the particle volume [$\text{cm}^3$ or $\text{\AA}^3$].
- $\Delta\rho = \rho_p - \rho_{solvent}$ is the scattering length density (SLD) contrast [$10^{-6}\text{\AA}^{-2}$ or $\text{cm}^{-2}$].
- $P(q)$ is the single-particle form factor normalized such that $P(0) = 1$ [dimensionless].
- $B_{incoh}$ is the flat incoherent background [$\text{cm}^{-1}$].

### 1.2 Neutron Detection and Poisson Statistics
In a discrete detector channel or radially averaged annular bin $k$ corresponding to momentum transfer $q_k$, the expected number of detected neutrons $\mu_k$ during counting time $t$ is:

$$\mu_k(\boldsymbol{\theta}) = t \cdot \Phi(q_k) \cdot A_{sample} \cdot d_{sample} \cdot T \cdot \Delta\Omega(q_k) \cdot \epsilon(q_k) \cdot \left[ I(q_k; \boldsymbol{\theta}) + I_{bkg} \right] + N_{dark, k}$$

where:
- $\Phi(q_k)$ is the incident neutron flux on the sample per unit area [$\text{n}\cdot\text{cm}^{-2}\cdot\text{s}^{-1}$].
- $A_{sample}$ is the illuminated beam area on the sample [$\text{cm}^2$].
- $d_{sample}$ is the sample path length/thickness [$\text{cm}$].
- $T = \exp(-\mu_{total} d)$ is the sample transmission factor [dimensionless].
- $\Delta\Omega(q_k)$ is the detector solid angle subtended by bin $k$ [$\text{steradians}$].
- $\epsilon(q_k)$ is the detector efficiency [dimensionless].
- $N_{dark, k}$ is the instrument dark current / ambient background counts.

Neutron detection is a Poisson arrival process. For independent counting channels $k = 1, \dots, N_q$, the joint likelihood of observing count counts $\mathbf{n} = (n_1, \dots, n_{N_q})$ given model parameters $\boldsymbol{\theta}$ is:

$$\mathcal{L}(\mathbf{n} \mid \boldsymbol{\theta}) = \prod_{k=1}^{N_q} \frac{\mu_k(\boldsymbol{\theta})^{n_k} e^{-\mu_k(\boldsymbol{\theta})}}{n_k!}$$

The log-likelihood function is:

$$\ln \mathcal{L}(\boldsymbol{\theta}) = \sum_{k=1}^{N_q} \left[ n_k \ln \mu_k(\boldsymbol{\theta}) - \mu_k(\boldsymbol{\theta}) - \ln(n_k!) \right]$$

---

## 2. Fisher Information and Optimal Experiment Design

### 2.1 The Fisher Information Matrix
The Fisher Information Matrix (FIM) $\mathcal{I}(\boldsymbol{\theta}) \in \mathbb{R}^{P \times P}$ measures the expected amount of information that observable data carries about unknown parameters $\boldsymbol{\theta}$:

$$\mathcal{I}_{ij}(\boldsymbol{\theta}) = \mathbb{E} \left[ -\frac{\partial^2 \ln \mathcal{L}}{\partial \theta_i \partial \theta_j} \right] = \sum_{k=1}^{N_q} \frac{1}{\mu_k(\boldsymbol{\theta})} \frac{\partial \mu_k(\boldsymbol{\theta})}{\partial \theta_i} \frac{\partial \mu_k(\boldsymbol{\theta})}{\partial \theta_j}$$

For parameters that enter only through the theoretical intensity $I(q_k; \boldsymbol{\theta})$, and defining the channel sensitivity rate $K_k = t \Phi_k A d T \Delta\Omega \epsilon$, this simplifies to:

$$\mathcal{I}_{ij}(\boldsymbol{\theta}) = \sum_{k=1}^{N_q} \frac{K_k^2}{\mu_k(\boldsymbol{\theta})} \frac{\partial I(q_k)}{\partial \theta_i} \frac{\partial I(q_k)}{\partial \theta_j} = \sum_{k=1}^{N_q} \frac{K_k}{I(q_k) + I_{bkg}} \frac{\partial I(q_k)}{\partial \theta_i} \frac{\partial I(q_k)}{\partial \theta_j}$$

Notice fundamental properties:
1. **Discrete Summation:** The Fisher information of independent counting bins is the **sum** over bins $k=1, \dots, N_q$.
2. **Additivity over Time:** For independent time allocations $t_1, \dots, t_M$ across configurations $m = 1, \dots, M$, the total Fisher information is strictly additive:
   $$\mathcal{I}_{total} = \sum_{m=1}^M t_m \mathcal{I}_{unit, m}$$
3. **Cramér-Rao Lower Bound (CRLB):** For any unbiased estimator $\hat{\boldsymbol{\theta}}$, the parameter covariance matrix satisfies:
   $$\operatorname{Cov}(\hat{\boldsymbol{\theta}}) \succeq \mathcal{I}^{-1}(\boldsymbol{\theta})$$
   The diagonal elements $\sigma_i = \sqrt{[\mathcal{I}^{-1}]_{ii}}$ provide the theoretical minimum standard errors on parameter estimates.

### 2.2 Optimal Design Criteria
When allocating beamtime to minimize parameter uncertainties:
- **A-Optimality:** Minimizes the average variance of target parameters:
  $$\Psi_A = \operatorname{Tr}\left(\Sigma_{target}\right) = \sum_{i \in \text{target}} \sigma_i^2$$
- **D-Optimality:** Minimizes the volume of the confidence ellipsoid. For the full parameter set:
  $$\Psi_D = \ln \det \left(\mathcal{I}\right)$$
- **$D_s$-Optimality (Subset D-Optimality):** When parameters are partitioned into targets $\boldsymbol{\theta}_1$ and nuisance parameters $\boldsymbol{\theta}_2$:
  $$\boldsymbol{\theta} = \begin{pmatrix} \boldsymbol{\theta}_1 \\ \boldsymbol{\theta}_2 \end{pmatrix}, \quad \mathcal{I} = \begin{pmatrix} \mathcal{I}_{11} & \mathcal{I}_{12} \\ \mathcal{I}_{21} & \mathcal{I}_{22} \end{pmatrix}, \quad \Sigma = \mathcal{I}^{-1} = \begin{pmatrix} \Sigma_{11} & \Sigma_{12} \\ \Sigma_{21} & \Sigma_{22} \end{pmatrix}$$
  The covariance of the target parameters is the Schur complement inverse:
  $$\Sigma_{11} = \left( \mathcal{I}_{11} - \mathcal{I}_{12} \mathcal{I}_{22}^{-1} \mathcal{I}_{21} \right)^{-1}$$
  Therefore, $D_s$-optimality must maximize:
  $$\Psi_{D_s} = -\ln \det(\Sigma_{11}) = \ln \det\left(\mathcal{I}_{11} - \mathcal{I}_{12} \mathcal{I}_{22}^{-1} \mathcal{I}_{21}\right) = \ln \det(\mathcal{I}) - \ln \det(\mathcal{I}_{22})$$

---

## 3. Evidence-Based Analysis of Codebase Deficiencies

Detailed audit of the equations and implementations in `simulate_nonmagnetic_sans_sasview.py`, `simulate_sans_fisher_sweep.py`, and `optimize_sans_experiment_design.py` reveals the following critical scientific defects:

---

### Defect 1: Trapezoidal Integration Instead of Channel Summation in FIM
- **Affected Files:**
  - `simulate_sans_fisher_sweep.py`, line 140:
    ```python
    fisher_total[i] = np.trapezoid(fisher_q, q)
    ```
  - `optimize_sans_experiment_design.py`, line 178:
    ```python
    fisher = np.trapezoid(fisher_density, q, axis=2)
    ```
- **Classification:** `FACT` / `DEFECTIVE` (Confidence: `HIGH`).
- **Mathematical Failure:**
  The implementation integrates the discrete Fisher information across $Q$:
  $$\mathcal{I}_{\text{code}} = \int_{q_{min}}^{q_{max}} \mathcal{F}(q)\, dq \approx \sum_{k=1}^{N_q-1} \frac{\mathcal{F}(q_k) + \mathcal{F}(q_{k+1})}{2} \Delta q_k$$
  In an experiment with discrete detector channels, the log-likelihood is a sum of independent Poisson variables, and the total information is the **discrete sum**:
  $$\mathcal{I}_{\text{correct}} = \sum_{k=1}^{N_q} \mathcal{F}_k$$
- **Consequences:**
  1. **Dimensional Error:** The resulting Fisher matrix is multiplied by $[q] = \text{\AA}^{-1}$. The inverted covariance matrix $\Sigma = \mathcal{I}^{-1}$ is multiplied by $\text{\AA}$, which is dimensionally incorrect.
  2. **Grid-Spacing Dependency:** If a user increases $N_q$ from 80 to 160 points without altering the total flux, $\Delta q_k$ halves. The integral $\int \mathcal{F}(q) dq$ remains roughly constant, but the discrete information has actually doubled because there are twice as many independent measurements! The current code reports an unphysical, grid-dependent uncertainty.

---

### Defect 2: Missing Solid Angle and Sample Volume Prefactors ($K \equiv 1\ \text{cm}$)
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`, lines 78–82:
    ```python
    incident_rate = config.monitor_rate * seg.monitor_scale * flux_shape
    incident = incident_rate * seg.seconds * config.transmission
    mean_counts = (theory_i + config.background) * incident
    ```
  - `optimize_sans_experiment_design.py`, lines 167–172.
- **Classification:** `FACT` / `DEFECTIVE` (Confidence: `HIGH`).
- **Physical Failure:**
  `theory_i` is returned by SasView in units of macroscopic cross-section $\text{cm}^{-1}$. `incident` is calculated as $\text{monitor\_rate} \times t$, yielding a dimensionless count. The product:
  $$\text{mean\_counts} = I(q) \cdot \text{incident}$$
  has units of $\text{cm}^{-1}$! The missing physical prefactor is:
  $$K(q) = A_{sample} \cdot d_{sample} \cdot \Delta\Omega(q) \cdot \epsilon(q) \quad [\text{units: } \text{cm} \cdot \text{sr}]$$
  For a typical SANS experiment:
  - $A_{sample} \approx 1\ \text{cm}^2$
  - $d_{sample} \approx 0.1\ \text{cm}$ (1 mm quartz cuvette)
  - $\Delta\Omega(q) \approx \frac{\Delta x \Delta y}{L_{SD}^2} \approx \frac{(0.005\ \text{m})^2}{(4\ \text{m})^2} \approx 1.5 \times 10^{-6}\ \text{sr}$
  - Product $K \approx 1\ \text{cm}^2 \times 0.1\ \text{cm} \times 1.5 \times 10^{-6}\ \text{sr} \approx 1.5 \times 10^{-7}\ \text{cm}\cdot\text{sr}$.
- **Consequences:**
  By omitting $K$, the code implicitly sets $K = 1\ \text{cm}$, overstating expected counts by approximately **$10^6$ to $10^7$**.
  In `core_shell_d2o_example_best_simulated.dat`, `incident_counts` is recorded as $6.65 \times 10^9$ per bin, and simulated intensity $I \approx 123\ \text{cm}^{-1}$ produces $\approx 8 \times 10^{11}$ detected neutrons in 450 seconds. This results in the absurdly tiny posterior standard error $\sigma_R = 1.03 \times 10^{-4}\ \text{\AA}$ ($0.01\ \text{pm}$, smaller than an atomic nucleus!).

---

### Defect 3: Violation of $D_s$-Optimality for Target Parameter Subsets
- **Affected Files:**
  - `optimize_sans_experiment_design.py`, lines 213–219:
    ```python
    target_fisher = fisher[np.ix_(target_indices, target_indices)]
    if metric == "determinant":
        sign, logdet = np.linalg.slogdet(target_fisher + ridge * np.eye(len(target_indices)))
        score = float(logdet) if sign > 0 else float("-inf")
    ```
- **Classification:** `FACT` / `DEFECTIVE` (Confidence: `HIGH`).
- **Mathematical Failure:**
  The score is computed as $\ln \det( \mathcal{I}_{target, target} )$.
  According to statistical theory of experimental design ($D_s$-optimality), the determinant of the target submatrix of $\mathcal{I}$ assumes that nuisance parameters are **fixed and known with infinite precision**. When nuisance parameters must be estimated simultaneously, the covariance of the target parameters is $\Sigma_{target} = [\mathcal{I}^{-1}]_{target, target}$.
  To maximize information on the target parameters while marginalizing nuisance parameters, the score must be:
  $$\text{Score} = -\ln \det\left( \Sigma_{target} \right) = \ln \det\left( \mathcal{I}_{11} - \mathcal{I}_{12}\mathcal{I}_{22}^{-1}\mathcal{I}_{21} \right)$$
- **Consequences:**
  In the README example:
  `--fisher-params radius,thickness,sld_core --target-params radius,thickness`
  The current code evaluates $\ln \det(\mathcal{I}_{radius, thickness})$, completely ignoring cross-correlation with `sld_core`. The resulting optimal design is mathematically invalid for simultaneous parameter fitting.

---

### Defect 4: Finite-Difference Gradient Clamping at $10^{-12}$
- **Affected Files:**
  - `simulate_sans_fisher_sweep.py`, line 137:
    ```python
    i_minus = model_with_param(..., max(theta - h, 1e-12))
    ```
  - `optimize_sans_experiment_design.py`, lines 145–148:
    ```python
    params_minus[param_name] = max(value - step, 1e-12)
    denominator = (value + step) - max(value - step, 1e-12)
    ```
- **Classification:** `FACT` / `DEFECTIVE` (Confidence: `HIGH`).
- **Mathematical Failure:**
  Clamping the backward step `value - step` to $10^{-12}$ assumes all model parameters are strictly positive and well above $10^{-12}$.
  In SANS models:
  - Scattering length densities (SLD) can be negative (e.g. titanium $\rho = -1.95 \times 10^{-6}\text{\AA}^{-2}$, manganese, hydrogen $\rho = -0.56 \times 10^{-6}\text{\AA}^{-2}$).
  - Relative contrast differences $\Delta\rho = \rho_{core} - \rho_{solvent}$ frequently pass through zero and become negative.
  - Background parameters can be zero.
- **Consequences:**
  When `value <= 0`, `value + step` is evaluated, but `params_minus` is clamped to $+10^{-12}$, creating a distorted forward/asymmetric difference stencil that yields incorrect derivatives and corrupts the Fisher matrix.

---

### Defect 5: Omission of Instrumental Resolution Smearing
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`, lines 58–63:
    ```python
    model = load_model(model_name)
    data = empty_data1D(q)
    calculator = DirectModel(data, model)
    intensity = calculator(**params)
    ```
- **Classification:** `FACT` / `PARTIAL` (Confidence: `HIGH`).
- **Physical Failure:**
  `InstrumentConfig` defines `dq_over_q: float = 0.1` (10% resolution, standard in SANS). However, `empty_data1D(q)` constructs a `Data1D` object without setting `dx`. Consequently, `DirectModel` computes an un-smeared, infinite-resolution theoretical cross-section.
- **Consequences:**
  Real SANS instruments exhibit significant resolution smearing arising from finite aperture collimation and polychromatic wavelength spread ($\Delta\lambda/\lambda$). Sharp form-factor minima (such as the zeros of a spherical form factor) are smoothed out in real measurements. By simulating un-smeared intensities, gradients near form factor extrema are artificially sharp, resulting in unphysically high Fisher information.

---

### Defect 6: Toy Flux Profile with Grid-Density Biased Normalization
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`, lines 46–54:
    ```python
    profile = np.exp(-0.5 * ((q - center) / sigma) ** 2)
    return profile / np.mean(profile)
    ```
- **Classification:** `FACT` / `DEFECTIVE` (Confidence: `HIGH`).
- **Physical Failure:**
  In a time-of-flight SANS instrument (e.g., ISIS SANS2D or LOQ), incident flux as a function of wavelength $\Phi(\lambda)$ is determined by the cold moderator spectrum. For a reactor instrument, flux is monochromatic at selected $\lambda_0$.
  Modeling flux as a Gaussian directly in $Q$-space is unphysical. Furthermore, normalizing by `np.mean(profile)` calculates the discrete average over geometrically spaced indices ($q_k = q_0 \alpha^k$), which places disproportionate density and weight on low-$Q$ channels.

---

## 4. Independent Scientific Verification Strategy

To establish scientific validity independently of existing implementation outputs, the following analytical benchmarks and limiting cases must be incorporated into the test suite:

### 4.1 Analytical Form Factor Benchmarks
For a homogeneous sphere of radius $R$ and uniform contrast $\Delta\rho$:
$$P(q) = \left[ \frac{3(\sin(qR) - qR\cos(qR))}{(qR)^3} \right]^2 = \left[ \frac{3 j_1(qR)}{qR} \right]^2$$
The exact analytical derivatives are:
$$\frac{\partial I(q)}{\partial (\Delta\rho)} = 2 \phi V_p \Delta\rho P(q) = \frac{2}{\Delta\rho} I(q)$$
$$\frac{\partial I(q)}{\partial R} = \phi (\Delta\rho)^2 \left[ \frac{\partial V_p}{\partial R} P(q) + V_p \frac{\partial P(q)}{\partial R} \right] = I(q) \left[ \frac{3}{R} + \frac{1}{P(q)}\frac{\partial P(q)}{\partial R} \right]$$
where $\frac{\partial P(q)}{\partial R} = 2 \frac{3 j_1(qR)}{qR} \cdot \frac{3}{qR} \left[ j_0(qR) - \frac{2 j_1(qR)}{qR} \right] q$.

**Verification Action:** Compare numerical finite-difference gradients from `parameter_derivatives` against exact analytical derivatives. The relative error must satisfy $\epsilon_{rel} < 10^{-4}$ across all $q$.

### 4.2 Analytical Fisher Information for Scale Factor
For a pure scale parameter $S$ where $\mu_k = S \cdot f_k$, the derivative is $\frac{\partial \mu_k}{\partial S} = f_k = \frac{\mu_k}{S}$.
The exact Fisher information is:
$$\mathcal{I}_{S, S} = \sum_{k=1}^{N_q} \frac{1}{\mu_k} \left( \frac{\mu_k}{S} \right)^2 = \frac{1}{S^2} \sum_{k=1}^{N_q} \mu_k = \frac{N_{detected}}{S^2}$$
**Verification Action:** Compute the numerical Fisher information for a model scale parameter and verify exact equality with $N_{detected} / S^2$.

### 4.3 Limiting Physical Invariants
1. **Guinier Regime ($qR \ll 1$):**
   $$I(q) \approx I(0) \left( 1 - \frac{q^2 R_g^2}{3} \right) \approx I(0) \exp\left(-\frac{q^2 R_g^2}{3}\right)$$
   For a sphere, $R_g = \sqrt{3/5} R$. Numerical model output must match the Guinier approximation to within $0.1\%$ for $q R_g < 0.5$.
2. **Porod Regime ($qR \gg 1$):**
   $$I(q) \to 2\pi (\Delta\rho)^2 \frac{S_p}{V_p} q^{-4}$$
   For a smooth interface, $I(q) q^4$ must converge to a constant at high $Q$.
