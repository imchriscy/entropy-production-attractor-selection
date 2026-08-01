"""Predict the amplitude from instantons alone, with no lattice solve.

The transport equation of `transport` can be rewritten. Using

    div b = Tr(H_pc) + Tr(Q Hess I),      b_i = H_{p_i}(c, grad I(c)),

the right-hand side -Tr(H_pc) - (1/2) Tr(Q Hess I) collapses to

    dphi/dt = -(1/2) [ div b + Tr(H_pc) ]   along  dc/dt = b(c),

so that, with M(t) the Jacobi matrix d c(t) / d c(0) of the instanton flow,

    e^{phi} = (det M)^{-1/2} exp( -(1/2) integral Tr(H_pc) dt ).

The first factor is the Van Vleck determinant, i.e. the Gaussian fluctuation
determinant of the Freidlin-Wentzell action about its minimiser.  Read that way,
the amplitude is not governed by some further extremal principle: it is the
second-order term of the *same* variational problem whose first-order term is the
quasipotential.

This script tests that reading in the sharpest available place.  In the untilted
potential the two wells are exactly degenerate, so the exponential asymptotics
cannot choose between them and the whole population imbalance is amplitude.  The
imbalance is predicted here from local data plus one ODE along each instanton --
no stationary distribution, no lattice, nothing that knows the answer -- and
compared with the lattice measurement log(N_hi/N_lo) = -0.39082 at lambda = 0.4.

Instantons are traced backwards from the saddle: under the instanton field b the
saddle is reached along its stable eigendirection, so integrating -b from a small
displacement along that direction runs back down to a well and is numerically
stable, needing no shooting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent / "."))

from gauge_jump import JUMPS_2D, TiltedQuartic, gauge_rates
from transport import hessian_of, instanton_field


def make_fields(pot, lam):
    rates = gauge_rates(pot, lam)

    def b_of(c):
        b, _ = instanton_field(JUMPS_2D, rates, pot.grad(c), c)
        return b

    def integrand(c):
        """-Tr(H_pc) - (1/2) Tr(Q Hess I), the growth rate of phi along b."""
        c = np.atleast_2d(c)
        g = pot.grad(c)
        _, Q = instanton_field(JUMPS_2D, rates, g, c)
        tr_hpc = np.zeros(c.shape[0])
        h = 1e-6
        for nu, rate in zip(JUMPS_2D, rates):
            nuf = np.asarray(nu, float)
            tilt = np.exp(g @ nuf)
            # nu . grad w_r, by central differences along nu
            cp, cm = c + h * nuf, c - h * nuf
            tr_hpc += tilt * (np.asarray(rate(cp), float) - np.asarray(rate(cm), float)) / (2 * h)
        return -tr_hpc - 0.5 * np.einsum("nij,nij->n", Q, hessian_of(pot, c))

    def div_b(c, h=1e-6):
        c = np.atleast_2d(c)
        out = np.zeros(c.shape[0])
        for k in range(2):
            cp, cm = c.copy(), c.copy()
            cp[:, k] += h
            cm[:, k] -= h
            out += (b_of(cp)[:, k] - b_of(cm)[:, k]) / (2 * h)
        return out

    return b_of, integrand, div_b


def jac_b(b_of, c0, h=1e-6):
    J = np.zeros((2, 2))
    for k in range(2):
        cp, cm = np.array(c0, float), np.array(c0, float)
        cp[k] += h
        cm[k] -= h
        J[:, k] = (b_of(cp[None, :])[0] - b_of(cm[None, :])[0]) / (2 * h)
    return J


def trace_instanton(pot, lam, saddle, well, eps=1e-4, t_max=400.0):
    """Integrate -b back from the saddle to a well; return phi(saddle) - phi(well)."""
    b_of, integrand, _ = make_fields(pot, lam)
    B = jac_b(b_of, saddle)
    ev, evec = np.linalg.eig(B)
    k = int(np.argmin(ev.real))            # the direction along which b reaches the saddle
    v = np.real(evec[:, k])
    v = v / np.linalg.norm(v)
    if np.dot(v, well - saddle) < 0:
        v = -v                             # aim at the requested well

    def rhs(t, z):
        c = z[:2][None, :]
        return np.concatenate([-b_of(c)[0], -integrand(c)])

    def reached(t, z):
        return np.linalg.norm(z[:2] - well) - 5e-4

    reached.terminal = True
    sol = solve_ivp(rhs, [0.0, t_max], np.concatenate([saddle + eps * v, [0.0]]),
                    rtol=1e-10, atol=1e-12, events=reached, dense_output=True)
    end = sol.y[:2, -1]
    # phi accumulates along +b, i.e. from well up to saddle, so the backward
    # integral returns phi(well) - phi(saddle) and must be negated
    return -float(sol.y[2, -1]), float(np.linalg.norm(end - well)), sol.t[-1], sol.status


def main():
    print("=== amplitude from instantons only, no lattice ===")
    print()
    pot0 = TiltedQuartic(t=0.0)
    lo, hi, saddle = pot0.wells_and_saddle()
    print(f"untilted: wells x = {lo[0]:.4f} / {hi[0]:.4f}, saddle x = {saddle[0]:.4f}; "
          f"barriers {pot0.barriers()[0]:.8f} / {pot0.barriers()[1]:.8f} (equal)")
    print()
    print("  lambda | dphi(sd,lo) | dphi(sd,hi) | predicted phi_hi - phi_lo | lattice log(N_hi/N_lo)")
    lattice = {0.0: -0.00000, 0.2: -0.22341, 0.4: -0.39082}
    for lam in (0.0, 0.2, 0.4):
        d_lo, r1, t1, s1 = trace_instanton(pot0, lam, saddle, lo)
        d_hi, r2, t2, s2 = trace_instanton(pot0, lam, saddle, hi)
        pred = d_lo - d_hi              # (phi_S - phi_lo) - (phi_S - phi_hi)
        print(f"  {lam:6.2f} | {d_lo:11.6f} | {d_hi:11.6f} | {pred:25.6f} | {lattice[lam]:21.6f}")
        if s1 != 1 or s2 != 1:
            print(f"         (warning: instanton did not reach a well; residuals "
                  f"{r1:.1e}/{r2:.1e}, times {t1:.0f}/{t2:.0f})")

    print()
    print("=== identity check: div b == Tr(H_pc) + Tr(Q Hess I) ===")
    rng = np.random.default_rng(0)
    c = np.stack([rng.uniform(0.2, 1.8, 400), rng.uniform(0.7, 1.3, 400)], axis=1)
    for lam in (0.0, 0.4):
        b_of, integrand, div_b = make_fields(pot0, lam)
        _, Q = instanton_field(JUMPS_2D, gauge_rates(pot0, lam), pot0.grad(c), c)
        tr_qh = np.einsum("nij,nij->n", Q, hessian_of(pot0, c))
        tr_hpc = -integrand(c) - 0.5 * tr_qh
        err = np.abs(div_b(c) - (tr_hpc + tr_qh)).max()
        print(f"  lambda = {lam:.2f}   max error = {err:.2e}")


if __name__ == "__main__":
    main()
