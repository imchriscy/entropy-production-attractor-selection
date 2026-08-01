"""Jump processes with a *prescribed* quasipotential and tunable circulation.

The measurement problem.  To see whether the escape-rate prefactor of a
multidimensional jump process carries an irreversible correction, the
exponential part has to be divided out.  Doing that by computing the barrier
separately is brutal: an absolute error d in the barrier enters the prefactor as
e^{V d}, so at V = 400 the quasipotential would be needed to about 1e-6 -- far
beyond what gMAM delivers on a problem with no closed-form solution.  Combined
with the fact that exact linear solves are only conditioned while V dI <~ 20,
that route has almost no margin.

The way around.  Build a *family* of processes sharing one quasipotential
exactly, differing only in how much circulation they carry.  Then the ratio of
their mean first passage times has the exponential cancel identically,

    T_lambda(V) / T_0(V) = A_0(V) / A_lambda(V),

and the dominant error source is gone: no barrier is needed, and I is known in
closed form because it is chosen rather than solved for.

The construction.  For a jump process the quasipotential obeys the stationary
Hamilton-Jacobi equation H(c, grad I) = 0 with

    H(c, p) = sum_r w_r(c) (exp(nu_r . p) - 1).

That is a single scalar constraint on the rate functions, so there is a lot of
freedom.  With jumps +-e_1, +-e_2 the obvious solution makes each direction
balance on its own, w_{-i} = w_{+i} exp(d_i I), which is the reversible family.
To keep the same I while breaking reversibility, let the two directions fail to
balance individually and cancel against each other instead:

    w_{+1} = u_1,   w_{-1} = u_1 exp(d_1 I) + lambda (exp(-d_2 I) - 1)
    w_{+2} = u_2,   w_{-2} = u_2 exp(d_2 I) - lambda (exp(-d_1 I) - 1)

Direction 1 then contributes lambda (exp(-d_2 I) - 1)(exp(-d_1 I) - 1) to H and
direction 2 contributes minus the same thing, so H(c, grad I) = 0 holds for
*every* scalar field lambda(c) and every positive u_1, u_2.  Two consequences
matter:

  * I is unchanged, hence so are the barriers and the Arrhenius exponent;
  * at a critical point of I both correction terms vanish, so the deterministic
    fixed points are unchanged as well.

This is the jump-process counterpart of the circulation gauge used in project
08, repurposed: there it was the statement being proved, here it is the
instrument that makes the prefactor measurable.

Positivity is the only real constraint -- lambda has to stay small enough that
w_{-1} and w_{-2} remain positive throughout the box, which `check_positivity`
verifies rather than assumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

JUMPS_2D = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])


@dataclass(frozen=True)
class TiltedQuartic:
    """I(x, y) = A[(x-m)^4/4 - w^2 (x-m)^2/2 + t (x-m)] + B (y - y0)^2 / 2.

    A quartic in x supplies the two wells and the saddle; the tilt t makes the
    two barriers unequal so the escape direction is unambiguous; the quadratic in
    y confines the second coordinate.  Note that separability of I does *not*
    make the dynamics one dimensional once lambda is switched on: at y = y0 the
    drift acquires a component along y proportional to lambda, so both the
    relaxation and the escape path leave the axis.
    """

    A: float = 1.0
    m: float = 1.0
    w: float = 0.6
    t: float = 0.02
    B: float = 1.0
    y0: float = 1.0

    def I(self, c: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(np.asarray(c, dtype=float))
        u = c[:, 0] - self.m
        v = c[:, 1] - self.y0
        return (self.A * (u ** 4 / 4.0 - self.w ** 2 * u ** 2 / 2.0 + self.t * u)
                + self.B * v ** 2 / 2.0)

    def grad(self, c: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(np.asarray(c, dtype=float))
        u = c[:, 0] - self.m
        v = c[:, 1] - self.y0
        return np.stack([self.A * (u ** 3 - self.w ** 2 * u + self.t), self.B * v], axis=1)

    def critical_points(self) -> list[np.ndarray]:
        """The three critical points, ordered by x: well, saddle, well."""
        roots = np.roots([1.0, 0.0, -self.w ** 2, self.t])
        real = np.sort(roots[np.abs(roots.imag) < 1e-09].real)
        if real.size != 3:
            raise ValueError(f"tilt t={self.t} is outside the bistable range")
        return [np.array([self.m + r, self.y0]) for r in real]

    def wells_and_saddle(self):
        lo, mid, hi = self.critical_points()
        return lo, hi, mid

    def barriers(self) -> tuple[float, float]:
        lo, hi, saddle = self.wells_and_saddle()
        return (float(self.I(saddle)[0] - self.I(lo)[0]),
                float(self.I(saddle)[0] - self.I(hi)[0]))


def as_lambda_field(lam) -> Callable[[np.ndarray], np.ndarray]:
    """Accept either a constant or a field lambda(c); return the field form.

    Position dependence is not a convenience.  Letting lambda vary makes it
    possible to move the two suspected contributions to the prefactor
    independently: a lambda vanishing at the saddle leaves the drift Jacobian
    there untouched while still deforming the instanton, which turns the
    decomposition into a falsifiable prediction rather than a fitted split.
    """
    if callable(lam):
        return lam
    value = float(lam)
    return lambda c: np.full(np.atleast_2d(c).shape[0], value)


def gauge_rates(pot: TiltedQuartic, lam, u1: float = 1.0, u2: float = 1.0):
    """The four rate functions of the family described in the module docstring."""
    lam_f = as_lambda_field(lam)

    def w_p1(c):
        return np.full(np.atleast_2d(c).shape[0], float(u1))

    def w_m1(c):
        g = pot.grad(c)
        return u1 * np.exp(g[:, 0]) + lam_f(c) * (np.exp(-g[:, 1]) - 1.0)

    def w_p2(c):
        return np.full(np.atleast_2d(c).shape[0], float(u2))

    def w_m2(c):
        g = pot.grad(c)
        return u2 * np.exp(g[:, 1]) - lam_f(c) * (np.exp(-g[:, 0]) - 1.0)

    return [w_p1, w_m1, w_p2, w_m2]


def drift_jacobian(pot: TiltedQuartic, lam, c0: np.ndarray,
                   u1: float = 1.0, u2: float = 1.0, h: float = 1e-06) -> np.ndarray:
    """Jacobian of the macroscopic drift at one point, by central differences."""
    c0 = np.asarray(c0, dtype=float)
    J = np.zeros((2, 2))
    for k in range(2):
        cp, cm = c0.copy(), c0.copy()
        cp[k] += h
        cm[k] -= h
        J[:, k] = (drift(pot, lam, cp[None, :], u1, u2)[0]
                   - drift(pot, lam, cm[None, :], u1, u2)[0]) / (2 * h)
    return J


def unstable_eigenvalue(pot: TiltedQuartic, lam, c0: np.ndarray,
                        u1: float = 1.0, u2: float = 1.0) -> float:
    """The single positive eigenvalue of the drift Jacobian at a saddle.

    This plays the role of |U''| in the one-dimensional Kramers formula and of
    Langer's unstable eigenvalue in several dimensions.  Because the whole gauge
    family shares one quasipotential, every Hessian factor of an Eyring-Kramers
    formula is lambda-independent, so this eigenvalue is the only place the
    saddle geometry can respond to circulation.
    """
    ev = np.linalg.eigvals(drift_jacobian(pot, lam, c0, u1, u2))
    pos = ev[ev.real > 0].real
    if pos.size != 1:
        raise ValueError(f"expected exactly one unstable direction, got {ev}")
    return float(pos[0])


def hamiltonian_at_gradI(pot: TiltedQuartic, lam: float, c: np.ndarray,
                         u1: float = 1.0, u2: float = 1.0) -> np.ndarray:
    """H(c, grad I) evaluated on a set of points; must vanish identically."""
    rates = gauge_rates(pot, lam, u1, u2)
    p = pot.grad(c)
    total = np.zeros(np.atleast_2d(c).shape[0])
    for nu, rate in zip(JUMPS_2D, rates):
        total += np.asarray(rate(c), dtype=float) * (np.exp(p @ nu.astype(float)) - 1.0)
    return total


def drift(pot: TiltedQuartic, lam: float, c: np.ndarray,
          u1: float = 1.0, u2: float = 1.0) -> np.ndarray:
    """Macroscopic drift F = sum_r nu_r w_r(c)."""
    rates = gauge_rates(pot, lam, u1, u2)
    out = np.zeros((np.atleast_2d(c).shape[0], 2))
    for nu, rate in zip(JUMPS_2D, rates):
        out += np.outer(np.asarray(rate(c), dtype=float), nu.astype(float))
    return out


def check_positivity(pot: TiltedQuartic, lam: float, box_c: np.ndarray,
                     n_grid: int = 240, u1: float = 1.0, u2: float = 1.0):
    """Smallest rate over a grid covering the box, per reaction."""
    xs = np.linspace(0.0, box_c[0], n_grid)
    ys = np.linspace(0.0, box_c[1], n_grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    c = np.stack([X.ravel(), Y.ravel()], axis=1)
    return [float(np.min(rate(c))) for rate in gauge_rates(pot, lam, u1, u2)]


def circulation_measure(pot: TiltedQuartic, lam: float, c: np.ndarray,
                        u1: float = 1.0, u2: float = 1.0) -> np.ndarray:
    """Per-direction imbalance of the stationary flux, zero iff reversible.

    Direction i is individually balanced when w_{+i} exp(d_i I) = w_{-i}; the
    residual of that identity is what lambda switches on.
    """
    g = pot.grad(c)
    rates = gauge_rates(pot, lam, u1, u2)
    res1 = rates[0](c) * np.exp(g[:, 0]) - rates[1](c)
    res2 = rates[2](c) * np.exp(g[:, 1]) - rates[3](c)
    return np.stack([res1, res2], axis=1)
