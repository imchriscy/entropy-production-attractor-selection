"""The genetic toggle switch: a real network, with no quasipotential put in by hand.

Everything measured so far lives on the gauge family of `gauge_jump`, where the
quasipotential is *prescribed* and the rates are built around it.  That family is
the right instrument -- it is what makes the prefactor measurable without knowing
the barrier -- but it cannot answer the first question a referee will ask: does
any of this happen in a network nobody designed for the purpose?

The toggle switch is the standard answer.  Two species repress each other,

    +e_x at rate  a1 / (1 + y^beta)        -e_x at rate  x
    +e_y at rate  a2 / (1 + x^gamma)       -e_y at rate  y

so the macroscopic drift is F = (a1/(1+y^b) - x, a2/(1+x^g) - y).  It is bistable
over a wedge of (a1, a2), and it is genuinely non-gradient whenever beta != gamma,
because then

    d F_x / dy = -a1 b y^{b-1}/(1+y^b)^2  !=  d F_y / dx = -a2 g x^{g-1}/(1+x^g)^2

at the fixed points, so the drift Jacobian is not symmetric and the flow carries
vorticity.  Nothing about the quasipotential is known in closed form.

Why beta != gamma matters twice over.  With beta = gamma and a1 = a2 the system is
symmetric under swapping the species, which forces the two barriers to be equal
*and* the two amplitudes to be equal -- degenerate but useless, since every
quantity coincides for a trivial reason.  Taking beta != gamma destroys the
symmetry, and then equal barriers have to be arranged by tuning a1, which lands
on a Maxwell point where nothing else is forced to agree.  That is the
configuration in which the amplitude has to do the deciding on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq

JUMPS_2D = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])


@dataclass(frozen=True)
class Toggle:

    a1: float
    a2: float
    beta: float = 2.0
    gamma: float = 3.0

    def rate_list(self):
        """Four callables in the order of JUMPS_2D, each c-array -> rate array."""
        a1, a2, b, g = self.a1, self.a2, self.beta, self.gamma

        def wx_p(c):
            c = np.atleast_2d(c)
            return a1 / (1.0 + np.maximum(c[:, 1], 0.0) ** b)

        def wx_m(c):
            c = np.atleast_2d(c)
            return np.maximum(c[:, 0], 0.0)

        def wy_p(c):
            c = np.atleast_2d(c)
            return a2 / (1.0 + np.maximum(c[:, 0], 0.0) ** g)

        def wy_m(c):
            c = np.atleast_2d(c)
            return np.maximum(c[:, 1], 0.0)

        return [wx_p, wx_m, wy_p, wy_m]

    def drift(self, c) -> np.ndarray:
        c = np.atleast_2d(np.asarray(c, float))
        r = self.rate_list()
        out = np.zeros_like(c)
        for nu, rate in zip(JUMPS_2D, r):
            out += np.asarray(rate(c), float)[:, None] * np.asarray(nu, float)
        return out

    def diffusion(self, c) -> np.ndarray:
        """Q(c) = sum_r nu_r nu_r^T w_r(c), the local jump covariance rate."""
        c = np.atleast_2d(np.asarray(c, float))
        r = self.rate_list()
        Q = np.zeros((c.shape[0], 2, 2))
        for nu, rate in zip(JUMPS_2D, r):
            nuf = np.asarray(nu, float)
            Q += np.asarray(rate(c), float)[:, None, None] * np.outer(nuf, nuf)
        return Q

    def _nullcline_residual(self, x: float) -> float:
        """x - a1/(1 + y(x)^beta) with y(x) = a2/(1 + x^gamma)."""
        y = self.a2 / (1.0 + max(x, 0.0) ** self.gamma)
        return x - self.a1 / (1.0 + y ** self.beta)

    def fixed_points(self, n_scan: int = 4001) -> np.ndarray:
        """All fixed points, sorted by x."""
        hi = 1.05 * max(self.a1, 1.0)
        xs = np.linspace(1e-9, hi, n_scan)
        vals = np.array([self._nullcline_residual(x) for x in xs])
        roots = []
        for i in range(len(xs) - 1):
            if vals[i] == 0.0:
                roots.append(xs[i])
            elif vals[i] * vals[i + 1] < 0.0:
                roots.append(brentq(self._nullcline_residual, xs[i], xs[i + 1], xtol=1e-14))
        out = []
        for x in roots:
            y = self.a2 / (1.0 + x ** self.gamma)
            out.append([x, y])
        return np.array(sorted(out, key=lambda p: p[0])) if out else np.zeros((0, 2))

    def jacobian(self, c, h: float = 1e-07) -> np.ndarray:
        c = np.asarray(c, float)
        J = np.zeros((2, 2))
        for k in range(2):
            cp, cm = c.copy(), c.copy()
            cp[k] += h
            cm[k] -= h
            J[:, k] = (self.drift(cp)[0] - self.drift(cm)[0]) / (2 * h)
        return J

    def classify(self):
        """(lower_well, saddle, upper_well) if bistable, else None.

        'lower' and 'upper' refer to the x coordinate: the low-x / high-y state and
        the high-x / low-y state, i.e. the two competing commitments of the switch.
        """
        fps = self.fixed_points()
        if len(fps) != 3:
            return None
        kinds = []
        for p in fps:
            ev = np.linalg.eigvals(self.jacobian(p))
            kinds.append("stable" if np.all(ev.real < 0) else "unstable")
        if kinds != ["stable", "unstable", "stable"]:
            return None
        return fps[0], fps[1], fps[2]

    def vorticity(self, c) -> float:
        J = self.jacobian(np.asarray(c, float))
        return float(J[1, 0] - J[0, 1])

    def unstable_eigenvalue(self, saddle) -> float:
        ev = np.linalg.eigvals(self.jacobian(np.asarray(saddle, float)))
        pos = ev.real[ev.real > 0]
        if len(pos) != 1:
            raise ValueError(f"expected one unstable direction, got {ev}")
        return float(pos[0])

    def covariance(self, well) -> np.ndarray:
        """Linear-noise covariance Sigma at a well: B Sigma + Sigma B^T + Q = 0.

        In the WKB scaling pi ~ exp(-V I + phi) the local expansion of I about a
        well has Hessian Sigma^{-1}, so this is exactly the local Gaussian factor
        that must be divided out of a measured mass ratio before anything can be
        attributed to the amplitude.
        """
        well = np.asarray(well, float)
        B = self.jacobian(well)
        Q = self.diffusion(well)[0]
        return solve_continuous_lyapunov(B, -Q)

    def gaussian_log_ratio(self, well_a, well_b) -> float:
        """log of the ratio of Gaussian volumes, (1/2) log(det Sigma_a / det Sigma_b).

        This is the part of a measured log mass ratio that is explained by purely
        local data at the two wells.  Whatever is left over is the amplitude.
        """
        sa = np.linalg.det(self.covariance(well_a))
        sb = np.linalg.det(self.covariance(well_b))
        return 0.5 * float(np.log(sa / sb))


def bistable_window_a1(a2: float, beta: float, gamma: float,
                       lo: float = 0.5, hi: float = 40.0, n: int = 2000):
    """The interval of a1 over which the switch is bistable, or None."""
    grid = np.linspace(lo, hi, n)
    flags = [Toggle(a1, a2, beta, gamma).classify() is not None for a1 in grid]
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return None
    return float(grid[idx[0]]), float(grid[idx[-1]])
