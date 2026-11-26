#!/usr/bin/env python3
"""
Generate publication-quality vector PDF figures for the singular gCLM manuscript:
  paper/figures_gclm/fig1_gclm_branches_and_spectra.pdf
  paper/figures_gclm/fig2_gclm_coercivity_and_closure.pdf
  paper/figures_gclm/fig3_gclm_dns_selection.pdf

All data are computed directly from the src/gclm_singular/ library.
"""

import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gclm_singular.profiles import (  # noqa: E402
    mu_of_a,
    omega_bar,
    advection_bar,
    interior_stagnation_point,
    branch2_omega_bar,
    branch2_mellin_symbol_hl,
    mellin_symbol_c,
)
from gclm_singular.operator import (  # noqa: E402
    build_operator_z,
    build_operator_zeta,
    spectrum,
    _d1_upwind2,
    hilbert_support_nonuniform,
)
from gclm_singular.dns import run_case22_dns  # noqa: E402

OUT_DIR = os.path.join(ROOT, "paper", "figures_gclm")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 1.6,
        "figure.dpi": 150,
    }
)


def make_fig1():
    print("Generating fig1_gclm_branches_and_spectra.pdf ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Left panel: Two-branch phase diagram & transcritical exchange at a = -1
    a_line = np.linspace(-2.5, -0.05, 300)
    lam_I = -(1.0 + a_line)
    lam_II = 1.0 + a_line
    ax1.axvspan(-2.5, -1.0, color="#e8f1fa", alpha=0.55)
    ax1.axvspan(-1.0, 0.0, color="#fdf2e9", alpha=0.55)
    ax1.axhline(0.0, color="k", lw=0.8, ls="-")
    ax1.axvline(-1.0, color="k", lw=0.9, ls=":")
    ax1.plot(a_line, lam_I, color="#1f5aa6", lw=2.0, label=r"Branch I: $\lambda_{\mathrm{I},*}(a)=-(1+a)$")
    ax1.plot(a_line, lam_II, color="#c0392b", lw=2.0, ls="--", label=r"Branch II: $\lambda_{\mathrm{II},*}(a)=1+a$")
    ax1.scatter([-1.0], [0.0], color="k", s=45, zorder=5)
    # Mark the a = -2 pole cancellation on the Branch II curve
    ax1.scatter(
        [-2.0],
        [-1.0],
        facecolors="white",
        edgecolors="#c0392b",
        s=55,
        linewidths=1.8,
        zorder=6,
    )
    ax1.annotate(
        r"Transcritical crossing ($a=-1$)" + "\n" + r"$\bar\Omega_{\mathrm{I},-1}=\bar\Omega_{\mathrm{II},-1}$",
        xy=(-1.0, 0.04),
        xytext=(-0.82, 1.15),
        ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.9, color="k", shrinkA=2, shrinkB=3),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.94),
    )
    ax1.annotate(
        r"$a=-2$: pole cancellation" + "\n" + r"(scaling switch)",
        xy=(-2.0, -0.96),
        xytext=(-1.98, -0.34),
        ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#c0392b", shrinkA=2, shrinkB=3),
        fontsize=7.8,
        color="#8b1e16",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d9a39e", alpha=0.94),
    )
    ax1.text(-2.43, 0.20, r"$a<-1$:" + "\n" + r"Branch I ($L^2_{\mathrm{loc}}$)", fontsize=7.6, color="#1b4f8a")
    ax1.text(-0.34, 0.08, r"$-1<a<0$:" + "\n" + r"Branch II ($\beta=\frac{1}{2}$)", fontsize=7.5, color="#8b3a1e", ha="center", va="bottom")
    ax1.set_xlim(-2.5, 0.0)
    ax1.set_ylim(-1.72, 1.62)
    ax1.set_xlabel(r"Advection parameter $a$")
    ax1.set_ylabel(r"Exact partner eigenvalue $\lambda_*(a)$")
    ax1.set_title(r"(a) Transcritical exchange of Branches I and II")
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    # Right panel: Computed linear stability spectrum lambda(a) in edge-stagnation and unit-slope scalings
    a_list = [-2.5, -2.0, -1.5, -1.25, -1.1, -1.0, -0.9, -0.75, -0.5, -0.25, -0.1]
    lam0_a = []
    lam1_b = []
    for a in a_list:
        if a <= -1.0:
            ops_a = build_operator_z(a, N=500, zmin=-14.0, zmax=10.0, gauge="a", advection_scheme="upwind2")
            ops_b = build_operator_z(a, N=500, zmin=-14.0, zmax=10.0, gauge="b", advection_scheme="upwind2")
        else:
            ops_a = build_operator_zeta(a, N=500, zetamax=14.0, gauge="a", advection_scheme="upwind2")
            ops_b = build_operator_zeta(a, N=500, zetamax=14.0, gauge="b", advection_scheme="upwind2")
        ev_a, _ = spectrum(ops_a["M"])
        ev_b, _ = spectrum(ops_b["M"])
        lam0_a.append(float(np.real(ev_a[0])))
        # First non-zero mode in unit-slope scaling (skip projected lambda=0 mode)
        nz = [float(np.real(e)) for e in ev_b if abs(e) > 0.05]
        lam1_b.append(nz[0] if nz else float(np.real(ev_b[0])))

    a_arr = np.array(a_list)
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.axvline(-1.0, color="k", lw=0.9, ls=":")
    a_right = np.linspace(-1.0, -0.05, 100)
    ax2.plot(a_right, -(1.0 + a_right), color="#1f5aa6", lw=1.4, ls="--", label=r"Exact $\lambda_{\mathrm{I},*}(a)=-(1+a)$")
    ax2.plot(a_arr, lam0_a, "o-", color="#1f5aa6", ms=4.8, label=r"Edge-stagnation $\operatorname{Re}\lambda_0(a)$")
    ax2.plot(a_arr, lam1_b, "s-", color="#d35400", ms=4.6, label=r"Unit-slope gap $\operatorname{Re}\lambda_1(a)$")
    ax2.set_xlim(-2.6, 0.0)
    ax2.set_ylim(-1.88, 0.22)
    ax2.set_xlabel(r"Advection parameter $a$")
    ax2.set_ylabel(r"Leading eigenvalue real part $\operatorname{Re}\lambda$")
    ax2.set_title(r"(b) Leading eigenvalues of Branch I")
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig1_gclm_branches_and_spectra.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def make_fig2():
    print("Generating fig2_gclm_coercivity_and_closure.pdf ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Left panel: Plancherel coercivity symbols (Theorems 2 and 4)
    xi = np.linspace(0.0, 4.0, 600)
    r58 = 0.625 + 1j * xi
    for a, col, ls in [(-1.0, "#1f5aa6", "-"), (-2.0, "#c0392b", "--")]:
        tc = branch2_mellin_symbol_hl(r58, a)
        for k, alpha in [(0, 1.0), (2, 0.65)]:
            sym = np.real(((r58 - 0.5) ** k) * (np.conj(r58) ** k) * tc) / ((1.0 + xi ** 2) ** k)
            lbl = rf"Branch II, $a={a:g}$, $\sigma_1=\frac{{5}}{{8}}$, $k={k}$"
            ax1.plot(xi, sym, color=col, ls=ls, alpha=alpha, lw=1.6 if k == 0 else 1.2, label=lbl)

    a_b1 = -0.5
    mu_b1 = mu_of_a(a_b1)
    r_b1 = (mu_b1 + 0.25) + 1j * xi
    ca = mellin_symbol_c(mu_b1 - r_b1, a_b1)
    ax1.plot(xi, np.real(ca), color="#1e8449", lw=1.8, ls="-.", label=r"Branch I, $a=-\frac{1}{2}$, $\theta=\frac{1}{4}$, $k=0$")
    ax1.plot(
        xi,
        np.real((r_b1 - mu_b1) * np.conj(r_b1) * ca) / (1.0 + xi ** 2),
        color="#1e8449",
        lw=1.3,
        ls=":",
        label=r"Branch I, $a=-\frac{1}{2}$, $\theta=\frac{1}{4}$, $k=1$",
    )
    ax1.axhline(0.0, color="k", lw=0.8)
    ax1.set_xlim(0.0, 4.0)
    ax1.set_ylim(-2.2, 0.15)
    ax1.set_xlabel(r"Mellin frequency $\xi$")
    ax1.set_ylabel(r"Normalized $\operatorname{Re}[\mathrm{symbol}]/(1+\xi^2)^k$")
    ax1.set_title(r"(a) Plancherel coercivity symbols")
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    # Right panel: Nonlinear edge-pinning evolution on non-analytic C^{3,1} compact bump
    # ALL four values of a are evaluated in the SAME Theorem 3 norm E_{3/8}(tau) (sigma_- = 3/8).
    N = 500
    z = np.linspace(-12.0, 14.0, N)
    dz = z[1] - z[0]
    v = np.exp(z)
    Hv = hilbert_support_nonuniform(v, v, dz, v_left=0.0, v_right=v[-1] + 0.5 * (v[-1] - v[-2]), grid_support=True)
    Ht0_op = (v[:, None] * Hv) * (v ** -1.5)[None, :]
    EA = np.zeros((N, N))
    for i in range(1, N):
        tw = np.full(i + 1, dz)
        tw[0] *= 0.5
        tw[i] *= 0.5
        EA[i, : i + 1] = np.exp(z[: i + 1] - z[i]) * tw
    EA[:, 0] += 0.5 * np.exp(z[0] - z)
    Qt0_op = EA @ Ht0_op
    w_z = np.full(N, dz)
    w_z[0] *= 0.5
    w_z[-1] *= 0.5
    ht1_row = -(1.0 / np.pi) * np.exp(-0.5 * z) * w_z
    vg_row = -(1.0 / np.pi) * np.exp(0.5 * z) * np.log1p(np.exp(-z)) * w_z
    Dz = _d1_upwind2(N, dz, np.full(N, 2.0))
    w38 = np.exp(-0.75 * z)
    w58 = np.exp(-1.25 * z)
    m_int = z >= -10.0

    ax_ins = ax2.inset_axes([0.56, 0.62, 0.41, 0.33])
    colors = {-0.5: "#8e44ad", -1.0: "#1f5aa6", -1.5: "#d35400", -2.0: "#c0392b"}
    e0_ref = None
    for a, dt in [(-0.5, 0.001), (-1.0, 0.002), (-1.5, 0.004), (-2.0, 0.004)]:
        G = 0.2 * np.maximum(0.0, 1.0 - (0.5 * z) ** 2) ** 4
        G[0] = 0.0

        def rhs(g):
            Ht0 = Ht0_op @ g
            Qt0 = Qt0_op @ g
            ht1 = float(ht1_row @ g)
            Vg = float(vg_row @ g)
            r = -(2.0 + Qt0 + ht1 - Vg) * (Dz @ g) + ((1.0 / a) * Ht0 + 0.5 * Qt0) * (1.0 + g)
            r[0] = 0.0
            cl = 2.0 - Vg
            cw = -0.5 * cl - (1.0 / a + 0.5) * ht1
            return r, cl, cw

        T_end = 4.0
        nsteps = int(round(T_end / dt))
        samp = max(1, int(round(0.1 / dt)))
        ts, Es, perrs = [], [], []
        for st in range(nsteps + 1):
            if st % samp == 0:
                f1 = np.gradient(G, dz)
                f2 = np.gradient(f1, dz)
                f3 = np.gradient(f2, dz)
                E_val = float(
                    np.sum(w38[m_int] * (G[m_int] ** 2 + f1[m_int] ** 2 + f2[m_int] ** 2)) * dz
                    + np.sum(w58[m_int] * (G[m_int] ** 2 + f1[m_int] ** 2 + f2[m_int] ** 2 + f3[m_int] ** 2)) * dz
                )
                _, cl, cw = rhs(G)
                ts.append(st * dt)
                Es.append(E_val)
                perrs.append(abs(cl - 2.0) + abs(cw + 1.0))
            if st < nsteps:
                k1, *_ = rhs(G)
                k2, *_ = rhs(G + 0.5 * dt * k1)
                k3, *_ = rhs(G + 0.5 * dt * k2)
                k4, *_ = rhs(G + dt * k3)
                G = G + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                G[0] = 0.0
        if e0_ref is None:
            e0_ref = Es[0]
        print(f"    Fig2b (sigma_-=3/8) a={a:+.1f}: E(0)={Es[0]:.3e} -> E(4)={Es[-1]:.3e}, mono={all(Es[i+1]<=Es[i] for i in range(len(Es)-1))}")
        ax2.semilogy(ts, Es, color=colors[a], lw=1.7, label=rf"$a={a:g}$ (Branch I at $a=-1$)" if a == -1.0 else rf"$a={a:g}$")
        ax_ins.semilogy(ts, perrs, color=colors[a], lw=1.2)

    t_ref = np.linspace(0.0, 4.0, 50)
    ax2.semilogy(t_ref, e0_ref * np.exp(-1.5 * t_ref), "k--", lw=1.1, alpha=0.65, label=r"linear ref. $e^{-1.5\tau}$")
    ax2.set_xlim(-0.1, 4.15)
    ax2.set_ylim(3e-5, 3.0e2)
    ax2.set_xlabel(r"Rescaled time $\tau$")
    ax2.set_ylabel(r"Weighted Sobolev energy $\mathcal{E}_{3/8}(\tau)$")
    ax2.set_title(r"(b) Nonlinear decay from non-analytic $C^{3,1}$ data")
    ax2.legend(loc="lower left", fontsize=7.6, framealpha=0.94)
    ax_ins.set_title(r"$|c_l-2|+|c_\omega+1|$", fontsize=7.5, pad=2)
    ax_ins.tick_params(labelsize=6.8)
    ax_ins.set_xlim(0.0, 4.0)
    ax_ins.set_ylim(8e-4, 4e-1)
    ax_ins.set_facecolor("white")

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig2_gclm_coercivity_and_closure.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def make_fig3():
    print("Generating fig3_gclm_dns_selection.pdf ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Left panel: Universal convergence at a = -2.0 to Branch I vs Branch II
    res_exp = run_case22_dns(-2.0, init_type="exp_inv", N=450, c_stretch=1e-4, rhomax=29.0, T_end=25.0)
    res_b2 = run_case22_dns(-2.0, init_type="branch2", N=450, c_stretch=1e-4, rhomax=29.0, T_end=25.0)
    v = res_exp["v"]
    X = res_exp["X"]
    m = (v >= 5e-3) & (v <= 5e2)
    Om_I = np.abs(omega_bar(X[m], -2.0))
    Om_II = np.abs(branch2_omega_bar(X[m], -2.0, unit_H0=True))

    ax1.loglog(v[m], Om_I, "k-", lw=2.2, label=r"Exact Branch I $|\bar\Omega_{\mathrm{I},-2}|$ ($\beta=\frac{1}{3}$)")
    ax1.loglog(v[m], Om_II, color="#c0392b", lw=1.6, ls="--", label=r"Branch II, unit $H(0)=1$ ($\beta=\frac{1}{2}$)")
    ax1.loglog(v[m], np.abs(res_exp["Om"][m]), color="#1f5aa6", lw=1.8, ls=":", label=r"DNS from $-X^{-3}e^{-1/(X-1)}$")
    ax1.loglog(v[m], np.abs(res_b2["Om"][m]), color="#1e8449", lw=1.4, ls="-.", label=r"DNS from regularized Branch II")
    ax1.axvline(0.125, color="0.4", lw=0.9, ls=":")
    ax1.annotate(
        r"$v_*=X_*-1=\frac{1}{8}$",
        xy=(0.125, 1.5),
        xytext=(0.40, 3.2),
        arrowprops=dict(arrowstyle="->", lw=0.8, color="0.3"),
        fontsize=8.0,
    )
    ax1.set_xlabel(r"Distance from edge $v = X - 1$")
    ax1.set_ylabel(r"Profile magnitude $|\Omega(1+v)|$")
    ax1.set_title(r"(a) Convergence to Branch I ($a=-2.0$)")
    ax1.legend(loc="lower left", fontsize=7.6, framealpha=0.94)

    # Right panel: Selected shrinking exponent gamma(a) across a = -1
    res_15 = run_case22_dns(-1.5, init_type="exp_inv", N=450, c_stretch=1e-4, rhomax=29.0, T_end=25.0)
    res_25 = run_case22_dns(-2.5, init_type="exp_inv", N=450, c_stretch=1e-4, rhomax=29.0, T_end=25.0)
    res_075 = run_case22_dns(-0.75, init_type="exp_inv", N=450, c_stretch=1e-4, rhomax=29.0, T_end=15.0)
    res_05 = run_case22_dns(-0.5, init_type="exp_inv", N=450, c_stretch=1e-4, rhomax=29.0, T_end=15.0)
    res_025 = run_case22_dns(-0.25, init_type="exp_inv", N=450, c_stretch=1e-4, rhomax=29.0, T_end=15.0)

    a_dense = np.linspace(-2.6, -0.05, 200)
    ax2.plot(a_dense, 1.0 - a_dense, color="#1f5aa6", lw=2.0, label=r"Branch I exact $\gamma_{\mathrm{I}}(a)=1-a$")
    ax2.plot(a_dense, np.full_like(a_dense, 2.0), color="#c0392b", lw=1.8, ls="--", label=r"Branch II exact $\gamma_{\mathrm{II}}(a)=2$")
    ax2.axvline(-1.0, color="k", lw=0.9, ls=":")
    ax2.axvspan(-2.6, -1.0, color="#e8f1fa", alpha=0.45)
    ax2.axvspan(-1.0, 0.0, color="#fdf2e9", alpha=0.45)

    pts_b1 = [(-2.5, res_25["gamma"]), (-2.0, res_exp["gamma"]), (-1.5, res_15["gamma"])]
    pts_b2 = [(-0.75, res_075["gamma"]), (-0.5, res_05["gamma"]), (-0.25, res_025["gamma"])]
    ax2.scatter(
        [p[0] for p in pts_b1],
        [p[1] for p in pts_b1],
        color="#1f5aa6",
        edgecolor="white",
        s=65,
        zorder=6,
        label=r"Unit-slope DNS ($a<-1 \to$ Branch I)",
    )
    ax2.scatter(
        [p[0] for p in pts_b2],
        [p[1] for p in pts_b2],
        color="#c0392b",
        marker="D",
        edgecolor="white",
        s=58,
        zorder=6,
        label=r"Fixed-cutoff DNS ($-1<a<0 \to$ Branch II)",
    )
    ax2.annotate(
        r"$\gamma \in [1.96, 2.00]$" + "\n" + r"$\beta \in [0.50, 0.51]$",
        xy=(-0.50, res_05["gamma"] + 0.04),
        xytext=(-0.52, 2.58),
        ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.85, color="#c0392b"),
        fontsize=7.9,
        color="#922b21",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d9a39e", alpha=0.92),
    )
    ax2.set_xlim(-2.6, -0.05)
    ax2.set_ylim(1.0, 3.85)
    ax2.set_xlabel(r"Advection parameter $a$")
    ax2.set_ylabel(r"Selected shrinking exponent $\gamma = -c_l/c_\omega$")
    ax2.set_title(r"(b) $L^2_{\mathrm{loc}}$-criticality selection across $a=-1$")
    ax2.legend(loc="upper right", fontsize=7.4, framealpha=0.94)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig3_gclm_dns_selection.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("All 3 gCLM figures generated successfully.")
