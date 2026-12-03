# Singular Self-Similar Profiles of the Generalized Constantin--Lax--Majda Model

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24791594.svg)](https://doi.org/10.5281/zenodo.24791594)

**Preprint.**

Companion code, figure-generation scripts, and auxiliary Lean 4 scalar verification for:

> **Bryan Sanchez**, *Linear Stability, Exact Mellin Conjugation, and Nonlinear Stability of Singular Self-Similar Profiles in the Generalized Constantin--Lax--Majda Model*, preprint (2026).  
> Independent Researcher · `bryansanchez.bas@gmail.com` · ORCID [`0009-0000-6080-5407`](https://orcid.org/0009-0000-6080-5407)  
> Release: [`v1.0.1`](https://github.com/Brsanch/gclm-singular-stability/releases/tag/v1.0.1) · Code: MIT (`LICENSE`) · Text and figures: CC BY 4.0 (`LICENSE-TEXT`)  
> DOI: [10.5281/zenodo.24791594](https://doi.org/10.5281/zenodo.24791594) (concept, always the latest version); this version [10.5281/zenodo.24791595](https://doi.org/10.5281/zenodo.24791595) (v1.0.3)

---

## Overview

This repository reproduces all numerical computations, figures, and auxiliary algebraic checks accompanying the manuscript on the generalized Constantin--Lax--Majda (gCLM) equation
$$\omega_t + a\,u\,\omega_x = u_x\,\omega, \qquad u_x = H(\omega), \qquad u(0,t) = 0, \qquad a < 0,$$
near singular half-line self-similar profiles supported on $X > 1$:

- **Two exact singular self-similar families and transcritical crossing at $a = -1$:** Branch I of Huang, Tong, and Wang ($\bar\Omega_{\mathrm{I},a}(X) = -\sin(\pi\mu)(X-1)^{-\mu}\mathbf{1}_{\{X>1\}}$, $\mu = (1-a)^{-1}$) and the fixed-exponent $\beta = \frac{1}{2}$ family Branch II ($\bar\Omega_{\mathrm{II},a}(X) = a^{-1}(X-1)^{-1/2}\mathbf{1}_{\{X>1\}}$, $\gamma_{\mathrm{II}} = 2$), which intersect transcritically at $a = -1$ and exchange exact partner eigenmodes $\lambda_{\mathrm{I},*}(a) = -(1+a)$ and $\lambda_{\mathrm{II},*}(a) = 1+a$.
- **Linear stability spectra across $a < 0$:** Singularity-adapted logarithmic ($z = \ln(X-1)$) and exact characteristic ($\zeta = \ln(1 + (X-1)^\mu/|\cos\pi\mu|)$) discretizations with panel-exact Hilbert quadrature and second-order upwind differencing, mesh-refinement convergence checks, and weighted semigroup norm estimates on $\ker L_0$.
- **Exact two-Gamma Mellin conjugation and weighted Sobolev coercivity:** Numerical cross-checks of the explicit two-Gamma conjugation $\mathcal{N}_{L,\mathrm{II}} M_c \mathcal{N}_{L,\mathrm{II}}^{-1} = -2\partial_z - e^{-z/2}$ on slit-plane Hardy spaces $\mathcal{H}_{\sigma,a}$ ($a \in (-3, 0)$), exact rational-arithmetic verification of the weighted $H^2_{\sigma_-} \cap H^3_{5/8}$ Plancherel coercivity bounds for Branch II ($a \in [-2, 0)$) and weighted $H^1_{\sigma_-} \cap H^1_{\sigma_+}$ coercivity bounds for Branch I ($a \in [-1, 0)$), and nonlinear edge-pinning evolution from non-analytic $C^{3,1}$ initial data.
- **Nonlinear dynamic-rescaling simulations and $L^2_{\mathrm{loc}}$-criticality selection:** WENO5 / SSP-RK3 simulations with exact logarithmic-kernel quadrature demonstrating convergence to Branch I from smooth and regularized data for $a < -1$ and fixed-cutoff locking onto Branch II across $-1 < a < 0$.

---

## Requirements

- **Python 3.10+** with `numpy`, `scipy`, and `matplotlib`
- **LaTeX** (`pdflatex` with `amsmath`, `amssymb`, `amsthm`, `booktabs`, `graphicx`, `hyperref`, `microtype`, `natbib`) to compile the manuscript
- **Lean 4.29 / Mathlib** (optional) to typecheck the auxiliary scalar algebraic inequalities in `lean/GclmSingularBackbone.lean`

---

## Reproducing the Numerical Results and Figures

### 1. Numerical Verification Scripts
Run the standalone Python scripts from the repository root:

```bash
python3 validate/gclm_verify_singular_steady.py   # Steady-state residuals, Hilbert quadrature, Mellin symbol
python3 validate/gclm_linear_stability.py         # Linearized operators, spectra, refinement sweeps, semigroup decay
python3 validate/gclm_spec_conv_table.py          # Exact Table 1 (tab:spec_conv) mesh-refinement convergence reproducer
python3 validate/gclm_branch2_and_dns.py          # Branch II conjugation, WENO5/SSP-RK3 DNS, L^2_loc criticality
python3 validate/gclm_sobolev_closure.py          # Rational coercivity checks, nonlinear edge-pinning evolution, Branch I H^1 check
```

### 2. Regenerating Manuscript Figures
```bash
python3 paper/scripts/make_gclm_figures.py
```
This regenerates the three vector PDF figures in `paper/figures_gclm/`:
- `fig1_gclm_branches_and_spectra.pdf` — Transcritical exchange of Branches I and II and leading Branch I eigenvalues across $a \in [-2.5, -0.1]$.
- `fig2_gclm_coercivity_and_closure.pdf` — Plancherel coercivity symbols and nonlinear decay in the uniform weighted Sobolev norm $\mathcal{E}_{3/8}(\tau)$ from non-analytic $C^{3,1}$ data.
- `fig3_gclm_dns_selection.pdf` — Convergence to Branch I at $a = -2.0$ and $L^2_{\mathrm{loc}}$-criticality branch selection across $a = -1$.

### 3. Compiling the Manuscript
```bash
cd paper
pdflatex stability_spectra_singular_gclm.tex
pdflatex stability_spectra_singular_gclm.tex
pdflatex stability_spectra_singular_gclm.tex
```

### 4. Auxiliary Lean 4 Scalar Verification (Optional)
All PDE, Plancherel, Muckenhoupt, semigroup, and vanishing-viscosity arguments are proved analytically in the manuscript. The finite scalar algebraic identities, rational polynomial positivity bounds, and weight-splitting inequalities are checked in `lean/GclmSingularBackbone.lean`:

```bash
cd lean
lake env lean GclmSingularBackbone.lean
```

---

## Repository Structure

```text
paper/
  stability_spectra_singular_gclm.tex             Manuscript source
  stability_spectra_singular_gclm.pdf             Compiled manuscript
  figures_gclm/                                   Vector PDF figures (Figs. 1–3)
  scripts/make_gclm_figures.py                    Figure generation script
src/gclm_singular/
  profiles.py                                     Exact Branch I & II profiles, Hilbert quadrature, Mellin symbols
  operator.py                                     Linearized operators on z- and zeta-grids
  dns.py                                          WENO5 / SSP-RK3 dynamic-rescaling solver with exact log-kernel J(v)
validate/
  gclm_verify_singular_steady.py                  Steady-state and Mellin symbol checks
  gclm_linear_stability.py                        Spectral stability, Nyquist diagnostics, and semigroup checks
  gclm_spec_conv_table.py                         Exact Table 1 (tab:spec_conv) mesh-refinement convergence reproducer
  gclm_branch2_and_dns.py                         Branch II properties and nonlinear dynamic-rescaling simulations
  gclm_sobolev_closure.py                         Rational coercivity bounds and nonlinear Sobolev decay checks
lean/
  GclmSingularBackbone.lean                       Auxiliary Lean 4 / Mathlib verification of scalar inequalities
  lakefile.toml  lake-manifest.json  lean-toolchain
CITATION.cff  .zenodo.json  RELEASE_NOTES.md  SHA256SUMS  LICENSE  LICENSE-TEXT
```

Verify file integrity with `shasum -a 256 -c SHA256SUMS`.

---

## Related Work

A companion preprint treats the singular self-similar profile of the 1D Hou--Luo model: [Brsanch/singular-blowup-1d](https://github.com/Brsanch/singular-blowup-1d).

---

## License

Code and scripts (`src/`, `validate/`, `paper/scripts/`, `lean/`) are released under the MIT License (see [`LICENSE`](LICENSE)). The manuscript text and figures (`paper/*.tex`, `paper/*.pdf`, `paper/figures_gclm/`) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see [`LICENSE-TEXT`](LICENSE-TEXT)). © 2026 Bryan Sanchez.
