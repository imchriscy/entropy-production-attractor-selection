"""Where the amplitude prediction actually loses its accuracy.

The prediction has been scattering by 0.1 between consecutive polynomial degrees on a
quantity measured at 0.022, and the obvious suspect -- the fitted quasipotential's
second derivatives -- was measured component by component and found to be off by 5e-3
in the middle of the instanton.  That is the wrong measurement.  Hess I enters the
amplitude only through Tr(Q Hess I), and a trace averages; the error that matters may
be far smaller than the worst component, or it may not be, and which of those is true
decides whether a polynomial fit can work at all.

This separates the two error sources that have been confounded.  Fixing one path and
varying only the field that supplies the curvature isolates the Hessian; letting each
degree generate its own path isolates the rest.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scipy.integrate import solve_ivp

from toggle import Toggle, JUMPS_2D
from instanton import JumpHamiltonian
from amplitude_pde import focused_points, solve_hj_newton, local_hamiltonian_data

MEASURED = -0.021983
MEASURED_ERR = 0.001356
DEGREES = (7, 8, 9, 10, 11, 12)


def launch_direction(ham, saddle, well):
    B = ham.jac_drift(saddle)
    Q0 = ham.Q0(saddle)
    ev, evec = np.linalg.eig(np.block([[B, Q0], [np.zeros((2, 2)), -B.T]]))
    mu_u = float(np.max(np.linalg.eigvals(B).real))
    v = evec[:, int(np.argmin(np.abs(ev + mu_u)))].real
    v = v[:2] / np.linalg.norm(v[:2])
    return -v if v @ (well - saddle) < 0 else v


def trace_path(jumps, rates, grad_I, saddle, well, v, eps=1e-4, s_max=200.0):
    def rhs(s, c):
        return -local_hamiltonian_data(jumps, rates, c, grad_I(c))[0]

    def hit(s, c):
        return float(np.linalg.norm(c - well) - 2e-4)

    hit.terminal = True
    hit.direction = -1
    return solve_ivp(rhs, (0.0, s_max), saddle + eps * v, method="DOP853",
                     rtol=1e-9, atol=1e-11, events=hit, dense_output=True)


def integrate_along(jumps, rates, field, coef, path, n=2001):
    """Simpson quadrature of the amplitude integrand along a fixed path."""
    s = np.linspace(0.0, float(path.t[-1]), n)
    pts = path.sol(s).T
    g = field.grad(coef, pts)
    hess = field.hess(coef, pts)
    vals = np.empty(n)
    for i in range(n):
        _, Q, Hpc, _ = local_hamiltonian_data(jumps, rates, pts[i], g[i])
        vals[i] = -(np.trace(Hpc) + 0.5 * np.trace(Q @ hess[i]))
    w = np.ones(n)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    return float(-(s[1] - s[0]) / 3.0 * (w @ vals)), s, vals


def main():
    tog = Toggle(1.960931, 2.0, 2.0, 3.0)
    lo, saddle, hi = tog.classify()
    rates = tog.rate_list()
    jumps = np.asarray(JUMPS_2D, float)
    ham = JumpHamiltonian(jumps, rates)
    branches = {"lo": (lo, hi), "hi": (hi, lo)}

    print(f"measured phi_lo - phi_hi = {MEASURED:+.6f} +- {MEASURED_ERR:.6f}")
    print()
    print("fitting the quasipotential")
    fits = {}
    for tag, (well, other) in branches.items():
        pts = focused_points(tog, ham, well, saddle, other, n_grid=46, depth=0.7)
        for deg in DEGREES:
            t0 = time.time()
            field, coef, info = solve_hj_newton(tog, well, saddle, other, degree=deg,
                                                pts=pts, pin_saddle=True, w_grad=0.0)
            fits[(deg, tag)] = (field, coef)
            print(f"  {tag} degree {deg:2d}: barrier {info['barrier'] if 'barrier' in info else float(field.value(coef, saddle[None, :])[0]):.6f}"
                  f"  HJ residual {info['hj_rms_relative']:.1e}"
                  f"  {info['n_iter']} iterations  [{time.time() - t0:.1f}s]", flush=True)

    print()
    print("paths, one per branch, from the degree-10 field")
    paths = {}
    for tag, (well, _) in branches.items():
        field, coef = fits[(10, tag)]
        v = launch_direction(ham, saddle, well)
        paths[tag] = trace_path(jumps, rates, lambda c, f=field, k=coef:
                                f.grad(k, c[None, :])[0], saddle, well, v)
        print(f"  {tag}: reached in s = {paths[tag].t[-1]:.1f}", flush=True)

    print()
    print("A. one fixed path, curvature from each degree -- isolates Hess I")
    print(f"  {'degree':>7} {'d_phi lo':>12} {'d_phi hi':>12} {'difference':>12}")
    for deg in DEGREES:
        d = {}
        for tag in branches:
            field, coef = fits[(deg, tag)]
            d[tag] = integrate_along(jumps, rates, field, coef, paths[tag])[0]
        print(f"  {deg:7d} {d['lo']:+12.6f} {d['hi']:+12.6f} "
              f"{d['hi'] - d['lo']:+12.6f}", flush=True)

    print()
    print("B. each degree with its own path -- the full prediction")
    print(f"  {'degree':>7} {'d_phi lo':>12} {'d_phi hi':>12} {'difference':>12}")
    for deg in DEGREES:
        d = {}
        for tag, (well, _) in branches.items():
            field, coef = fits[(deg, tag)]
            v = launch_direction(ham, saddle, well)
            p = trace_path(jumps, rates, lambda c, f=field, k=coef:
                           f.grad(k, c[None, :])[0], saddle, well, v)
            d[tag] = integrate_along(jumps, rates, field, coef, p)[0]
        print(f"  {deg:7d} {d['lo']:+12.6f} {d['hi']:+12.6f} "
              f"{d['hi'] - d['lo']:+12.6f}", flush=True)


if __name__ == "__main__":
    main()
