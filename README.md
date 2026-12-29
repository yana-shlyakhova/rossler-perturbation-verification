# Rössler Attractor Perturbation & RK4 Verification

Standalone verification repository for analyzing boundedness, local Jacobian spectra, qualitative phase-portrait stability, and explicit fourth-order Runge--Kutta (RK4) numerical reliability of the Rössler attractor under bounded perturbations.

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25747309-blue.svg)](https://doi.org/10.5281/zenodo.25747309)

## Baseline Parameters & Integration Settings

* **Rössler parameters:** $a = 0.2$, $b = 0.2$, $c = 5.7$ ($\lambda_1 \approx +0.071 > 0$)
* **Bounded mismatch signal:** $\boldsymbol{\delta}(t) = \tanh\!\left(\mathbf{A}_{\mathrm{align}}\mathbf{x}_{\mathrm{proj}}(t) - \mathbf{x}_{\mathrm{ref}}(t)\right) \in (-1, 1)^3$
* **Perturbed system:** $\dot{\mathbf{x}}(t) = \mathbf{f}_{\mathrm{R\ddot{o}ssler}}(\mathbf{x}(t)) + \varepsilon\,\boldsymbol{\delta}(t)$
* **Explicit RK4 time step:** $\Delta\tau = 0.04$

## Repository Layout

* `verify_all.py` — automated checks for equilibrium points $E_1$ and $E_2$, local Jacobian eigenvalues $\mu_{1,2,3}$ and trace $\mathrm{tr}\mathbf{J} = a + x - c$, $\tanh$ boundedness ($\Vert{}\boldsymbol{\delta}\Vert{}_\infty < 1$, $\Vert{}\boldsymbol{\delta}\Vert{}_2 < \sqrt{3}$), and RK4 step-refinement convergence at $\Delta\tau = 0.04$.
* `compare_rossler_lorenz_rk4.py` — comparative RK4 benchmark between the Rössler attractor and the Lorenz system ($\sigma = 10$, $\rho = 28$, $\beta = 8/3$) at $\Delta\tau = 0.04$, generating `figures/rossler_vs_lorenz_rk4.png`.
* `generate_stability_breakdown.py` — generates paired $(x, y)$ and $(x, z)$ phase-space breakdown plots (with threshold $x \approx c$ and an $(x, y)$ inset zoom) for excessive perturbation scale $\varepsilon$, unidirectional bias shift, and high-frequency modulation at $\Delta\tau = 0.04$, saving `figures/rossler_stability_breakdown_xy_xz.png`.
* `paper/` — PDF manuscript and modular subsections.
* `figures/` — generated phase-space and stability comparison figures (`rossler_vs_lorenz_rk4.png`, `rossler_stability_breakdown_xy_xz.png`).

## Quick Start

```bash
pip install -r requirements.txt
python verify_all.py
python compare_rossler_lorenz_rk4.py
python generate_stability_breakdown.py
```

## Author

* **Author:** Yana Shlyakhova — Independent Researcher, Dnipro, Ukraine
* **ORCID:** `0009-0004-7915-5853` (`https://orcid.org/0009-0004-7915-5853`)
