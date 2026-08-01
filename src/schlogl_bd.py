"""Schloegl birth-death chain: exact quasipotential and exact mean first passage time.

Conventions follow Falasco & Esposito, Rev. Mod. Phys. 97 (2025) 015002
(arXiv:2307.12406), Sec. VII.1.1, so that their closed-form quasipotential can be
used as an independent check on everything computed here.

The network is

    2X + A <-> 3X        (rates k_{+1}, k_{-1})
    B <-> X              (rates k_{+2}, k_{-2})

with A and B chemostatted.  Choosing units so that k_{+1} a = k_{+2} b = 1 and
parametrising k_{-1} = k_{-2} e^{-dmu} in terms of the single cycle affinity
dmu = ln(a k_1 k_{-2} / b k_{-1} k_2), the mesoscopic rates at volume V are

    R_+(n) = n(n-1)/V + V
    R_-(n) = (k2 e^{-dmu}/V^2) n(n-1)(n-2) + k2 n

(the paper's Eq. (239) prints R_2 = k_{+2} b without the factor V; that has to
be a typo, since extensivity and its own macroscopic limit r_2 = k_{+2} b both
require R_2 = V k_{+2} b, which is what is used here).  Dividing by V and
setting c = n/V gives the macroscopic rates of their Eq. (240).

Why a birth-death chain is the right place to start.  A one-step process in one
dimension has an *exactly* solvable stationary distribution and an exactly
solvable mean first passage time -- closed-form sums, no simulation and no
asymptotics.  That makes the escape rate available to machine precision, so the
prefactor can be isolated by dividing out the exponential:

    kappa ~ A(V) exp(-V dI),   A(V) := exp(V dI) / T_mfpt(V).

Any candidate prefactor formula can then be tested against A(V) with no
statistical error at all, which is a much sharper instrument than Gillespie.
Everything is done in log space because pi_n and T span thousands of decades.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


@dataclass(frozen=True)
class Schlogl:
    """Schloegl model at cycle affinity `dmu` and reverse rate constant `k2`."""

    dmu: float
    k2: float

    # -- macroscopic level -----------------------------------------------------

    @property
    def k1(self) -> float:
        """k_{-1} = k_{-2} e^{-dmu}, the parametrisation forced by the affinity."""
        return self.k2 * np.exp(-self.dmu)

    @property
    def c_eq(self) -> float:
        """Equilibrium fixed point 1/k_{-2}, reached at dmu = 0."""
        return 1.0 / self.k2

    def r_plus(self, c):
        """Lumped forward rate r_1 + r_2 = c^2 + 1."""
        c = np.asarray(c, dtype=float)
        return c ** 2 + 1.0

    def r_minus(self, c):
        """Lumped backward rate r_{-1} + r_{-2} = k2 (e^{-dmu} c^3 + c)."""
        c = np.asarray(c, dtype=float)
        return self.k2 * (np.exp(-self.dmu) * c ** 3 + c)

    def drift(self, c):
        return self.r_plus(c) - self.r_minus(c)

    def fixed_points(self) -> np.ndarray:
        """Real positive roots of the drift, sorted increasingly."""

        roots = np.roots([-self.k1, 1.0, -self.k2, 1.0])
        real = roots[np.abs(roots.imag) < 1e-09 * max(1.0, np.abs(roots).max())].real
        return np.sort(real[real > 0.0])

    def is_bistable(self) -> bool:
        return self.fixed_points().size == 3

    def wells_and_saddle(self):
        fps = self.fixed_points()
        if fps.size != 3:
            raise ValueError(f"not bistable at dmu={self.dmu}, k2={self.k2}")
        return fps[0], fps[2], fps[1]

    # -- quasipotential --------------------------------------------------------

    def dI(self, c):
        """I'(c) = ln(r_-/r_+), the exact one-step quasipotential slope."""
        return np.log(self.r_minus(c) / self.r_plus(c))

    def I_closed_form(self, c):
        """Eq. (243) of Falasco & Esposito, up to the additive constant.

        Differentiating it reproduces `dI` identically; `tests/` pins that, which
        is what makes this an independent check rather than a restatement.
        """
        c = np.asarray(c, dtype=float)
        e = np.exp(-self.dmu)
        return (
            c * np.log(c * (1.0 + e * c ** 2) / (self.c_eq * (1.0 + c ** 2)))
            - c
            + 2.0 * np.exp(self.dmu / 2.0) * np.arctan(np.exp(-self.dmu / 2.0) * c)
            - 2.0 * np.arctan(c)
        )

    def barrier(self, well: str = "lo") -> float:
        """Quasipotential barrier I(saddle) - I(well), from the closed form."""
        lo, hi, saddle = self.wells_and_saddle()
        target = lo if well == "lo" else hi
        return float(self.I_closed_form(saddle) - self.I_closed_form(target))

    # -- mesoscopic chain ------------------------------------------------------

    def birth(self, n: np.ndarray, V: float) -> np.ndarray:
        """R_+(n) = n(n-1)/V + V."""
        n = np.asarray(n, dtype=float)
        return n * (n - 1.0) / V + V

    def death(self, n: np.ndarray, V: float) -> np.ndarray:
        """R_-(n) = (k1/V^2) n(n-1)(n-2) + k2 n."""
        n = np.asarray(n, dtype=float)
        return (self.k1 / V ** 2) * n * (n - 1.0) * (n - 2.0) + self.k2 * n

    def log_pi(self, V: float, n_max: int) -> np.ndarray:
        """Unnormalised log stationary distribution of the chain, n = 0..n_max.

        pi_n / pi_{n-1} = R_+(n-1) / R_-(n), which telescopes into a cumulative
        sum of logs.  Note R_-(0) = 0, so the recursion starts at n = 1.
        """
        n = np.arange(n_max + 1, dtype=float)
        ratio = np.empty(n_max + 1)
        ratio[0] = 0.0
        ratio[1:] = np.log(self.birth(n[:-1], V)) - np.log(self.death(n[1:], V))
        return np.cumsum(ratio)

    def log_mfpt(self, V: float, n_from: int, n_to: int, n_max: int | None = None) -> float:
        """log of the exact MFPT from n_from up to n_to > n_from.

        For a birth-death chain the mean hitting time to the right is the exact
        double sum

            T(a->b) = sum_{n=a}^{b-1} (1 / (R_+(n) pi_n)) sum_{m=0}^{n} pi_m,

        with pi unnormalised (the normalisation cancels).  Evaluated with
        logsumexp so that V of order 10^3 -- where pi spans thousands of decades
        -- stays representable.
        """
        if n_to <= n_from:
            raise ValueError("this formula is for hitting a state to the right")
        n_max = n_to if n_max is None else max(n_max, n_to)
        lp = self.log_pi(V, n_max)
        cum = np.logaddexp.accumulate(lp)

        idx = np.arange(n_from, n_to)
        terms = cum[idx] - lp[idx] - np.log(self.birth(idx.astype(float), V))
        return float(logsumexp(terms))

    # -- prefactor extraction --------------------------------------------------

    def log_prefactor(self, V: float, direction: str = "lo->hi") -> float:
        """log A(V) with kappa = 1/T and A(V) := exp(V dI) / T.

        Isolates whatever the true subexponential factor is, with the leading
        Arrhenius behaviour divided out.  If the large deviation statement is
        right, log A(V) grows only logarithmically in V.
        """
        lo, hi, saddle = self.wells_and_saddle()
        if direction == "lo->hi":
            n_from, n_to, dI = int(round(lo * V)), int(round(saddle * V)), self.barrier("lo")
        else:
            raise ValueError("only the uphill direction has a closed-form sum here")
        n_max = int(round(hi * V * 1.6)) + 50
        return V * dI - self.log_mfpt(V, n_from, n_to, n_max)


def bistability_window(k2: float, dmu_lo: float = 0.1, dmu_hi: float = 30.0):
    """Range of affinities where the model is bistable at fixed k2."""

    def count(dmu):
        return Schlogl(dmu, k2).fixed_points().size

    if count(dmu_hi) != 3:
        raise ValueError(f"no bistability at k2={k2} up to dmu={dmu_hi}")
    lo = brentq(lambda d: count(d) - 2.5, dmu_lo, dmu_hi, xtol=1e-10)
    return lo, dmu_hi
