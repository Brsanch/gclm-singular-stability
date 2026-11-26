#!/usr/bin/env python3
"""
Reproducer script for Table 1 (tab:spec_conv) in the manuscript:
Mesh-refinement convergence of the leading Branch I eigenvalues across
a in {-2.00, -1.50, -1.00, -0.75, -0.50, -0.25} and N in {200, 350, 500}
for both edge-stagnation (gauge='a') and unit-slope (gauge='b') scalings
using second-order upwind differencing, together with the domain-depth
cutoff check at a = -1.00 (N = 500).
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gclm_singular.operator import (  # noqa: E402
    build_operator_z,
    build_operator_zeta,
    spectrum,
)

# Expected Table 1 values (rounded to 4 decimal places) from tab:spec_conv
TABLE1_EXPECTED = {
    -2.00: {
        "a": {200: -0.0143, 350: -0.0143, 500: -0.0143},
        "b": {200: -1.6714, 350: -1.6704, 500: -1.6693},
    },
    -1.50: {
        "a": {200: -0.0235, 350: -0.0244, 500: -0.0248},
        "b": {200: -1.5091, 350: -1.5049, 500: -1.5028},
    },
    -1.00: {
        "a": {200: -0.1104, 350: -0.1153, 500: -0.1174},
        "b": {200: -1.2739, 350: -1.2708, 500: -1.2696},
    },
    -0.75: {
        "a": {200: -0.1684, 350: -0.1578, 500: -0.2148},
        "b": {200: -1.0117, 350: -1.1036, 500: -1.0912},
    },
    -0.50: {
        "a": {200: -0.4335, 350: -0.4818, 500: -0.4959},
        "b": {200: -1.0369, 350: -1.0330, 500: -1.0300},
    },
    -0.25: {
        "a": {200: -0.7411, 350: -0.7476, 500: -0.7508},
        "b": {200: -1.0233, 350: -1.0240, 500: -1.0242},
    },
}

DOMAIN_CHECK_EXPECTED = [
    (-10.0, 8.0, -0.1620),
    (-14.0, 10.0, -0.1174),
    (-18.0, 12.0, -0.0913),
]


def _leading_eigs(a: float, N: int):
    """Return (Re lam_0 [gauge a], Re lam_1 [gauge b], npos_a, npos_b)."""
    if a <= -1.0:
        ops_a = build_operator_z(a, N=N, zmin=-14.0, zmax=10.0, gauge="a", advection_scheme="upwind2")
        ops_b = build_operator_z(a, N=N, zmin=-14.0, zmax=10.0, gauge="b", advection_scheme="upwind2")
    else:
        ops_a = build_operator_zeta(a, N=N, zetamax=14.0, gauge="a", advection_scheme="upwind2")
        ops_b = build_operator_zeta(a, N=N, zetamax=14.0, gauge="b", advection_scheme="upwind2")

    va, _ = spectrum(ops_a["M"])
    vb, _ = spectrum(ops_b["M"])
    npos_a = int((va.real > 1e-4).sum())
    npos_b = int((vb.real > 1e-4).sum())

    lam0_a = float(va[0].real)
    # First nontrivial eigenvalue in unit-slope scaling (skipping projected lambda = 0 mode,
    # which is shifted by O(1/N) ~ -0.005..-0.010 at a = -1 due to the Dirichlet inflow cutoff;
    # threshold |ev| > 0.05 matches paper/scripts/make_gclm_figures.py)
    nz_b = [float(ev.real) for ev in vb if abs(ev) > 0.05]
    lam1_b = nz_b[0]
    return lam0_a, lam1_b, npos_a, npos_b


def main():
    print("=" * 84)
    print("  TABLE 1 (tab:spec_conv) REPRODUCER: BRANCH I MESH-REFINEMENT CONVERGENCE")
    print("=" * 84)
    header = (
        f"  {'a':>6s}  {'Grid':<14s}  "
        f"{'N=200':>8s} {'N=350':>8s} {'N=500':>8s}   "
        f"{'N=200':>8s} {'N=350':>8s} {'N=500':>8s}"
    )
    print("  " + " " * 24 + "Edge-stagnation Re(lam_0)      Unit-slope gap Re(lam_1)")
    print(header)
    print("  " + "-" * 80)

    a_values = [-2.00, -1.50, -1.00, -0.75, -0.50, -0.25]
    N_values = [200, 350, 500]
    all_stable = True
    all_match = True
    n_checked = 0

    for a in a_values:
        grid_lbl = "z in [-14,10]" if a <= -1.0 else "zeta in [0,14]"
        row_a = []
        row_b = []
        for N in N_values:
            l0, l1, npa, npb = _leading_eigs(a, N)
            all_stable = all_stable and (npa == 0) and (npb == 0)
            row_a.append(l0)
            row_b.append(l1)

            exp_a = TABLE1_EXPECTED[a]["a"][N]
            exp_b = TABLE1_EXPECTED[a]["b"][N]
            ok_a = round(l0, 4) == exp_a
            ok_b = round(l1, 4) == exp_b
            if not ok_a:
                print(f"    MISMATCH a={a:+.2f} N={N} gauge=a: got {l0:.6f} (round {round(l0, 4):+.4f}), expected {exp_a:+.4f}")
            if not ok_b:
                print(f"    MISMATCH a={a:+.2f} N={N} gauge=b: got {l1:.6f} (round {round(l1, 4):+.4f}), expected {exp_b:+.4f}")
            all_match = all_match and ok_a and ok_b
            n_checked += 2

        print(
            f"  {a:+6.2f}  {grid_lbl:<14s}  "
            f"{row_a[0]:+8.4f} {row_a[1]:+8.4f} {row_a[2]:+8.4f}   "
            f"{row_b[0]:+8.4f} {row_b[1]:+8.4f} {row_b[2]:+8.4f}"
        )

    print("\n  Domain-depth cutoff check at a = -1.00, N = 500 (edge-stagnation Re(lam_0)):")
    domain_ok = True
    for zmin, zmax, exp_val in DOMAIN_CHECK_EXPECTED:
        ops = build_operator_z(-1.0, N=500, zmin=zmin, zmax=zmax, gauge="a", advection_scheme="upwind2")
        va, _ = spectrum(ops["M"])
        val = float(va[0].real)
        ok_d = (round(val, 4) == exp_val) and (int((va.real > 1e-4).sum()) == 0)
        domain_ok = domain_ok and ok_d
        print(f"    z in [{zmin:+.0f}, {zmax:+.0f}]: Re(lam_0) = {val:+.6f} (table text: {exp_val:+.4f}, ok={ok_d})")

    verdict = all_stable and all_match and domain_ok
    print("\n" + "-" * 84)
    print(f"  Table 1 entries matched: {n_checked}/36 = {all_match} | #Re>1e-4 == 0: {all_stable} | Domain check: {domain_ok}")
    print("\n  VERDICT:", "ALL CHECKS PASSED" if verdict else "FAIL")
    print("=" * 84)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
