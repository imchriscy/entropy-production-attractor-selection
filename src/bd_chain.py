"""One-step chains in one dimension: exact hitting times and their WKB asymptotics.

Purpose.  Before touching the genuinely open multidimensional problem, the
machinery has to be calibrated where the answer is exactly computable.  A
birth-death chain is that place: its stationary measure and its mean first
passage times are closed-form sums, so the escape rate is available to machine
precision and any candidate prefactor formula can be tested with zero
statistical error.

Two chains are provided, and the distinction matters more than it looks.

`ScaledChain` sets R_pm(n) = V r_pm(n/V) exactly.  This is a legitimate one-step
process with the prescribed macroscopic limit, and it isolates the WKB structure
from everything else.

`MassActionChain` uses the combinatorial rates that real mass-action kinetics
gives, e.g. n(n-1)(n-2)/V^2 rather than V (n/V)^3.  Both have the *same*
macroscopic rates, but they do not have the same prefactor: expanding
ln(R_+/R_-) in 1/V leaves an O(1/V) term which, integrated over the O(V) steps
between the well and the saddle, contributes a finite multiplicative factor to
pi_n.  So the subexponential prefactor is not a functional of the macroscopic
rate functions alone -- it remembers the mesoscopic combinatorics.  That is
worth stating explicitly, because it means "the prefactor for a CRN" is only
well posed once the mesoscopic model is fixed, not merely its scaling limit.

The WKB asymptotics being tested.  Summing the exact ratio
pi_n/pi_{n-1} = R_+(n-1)/R_-(n) with Euler-Maclaurin gives

    ln pi_n = int_0^n ln(R_+/R_-) dn' - (1/2) ln(R_+(n) R_-(n)) + const,

so the amplitude carries a 1/sqrt(R_+ R_-) that is easy to miss.  Feeding this
into the exact double sum and evaluating both sums by Laplace gives

    T(well -> beyond the saddle) ~ 2 pi exp(V dI) / (r_+(x_w) sqrt(I''(x_w) |I''(x_s)|)),

with an extra factor 1/2 if the target is the saddle itself rather than a point
past it, since then only half of the saddle peak is summed.  Note the rate
enters at the *well*, not at the saddle: the saddle contribution of the
amplitude cancels against the R_+ in the denominator of the outer sum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class Chain:
    """A one-step chain specified by its mesoscopic birth and death rates."""

    birth: Callable[[np.ndarray, float], np.ndarray]
    death: Callable[[np.ndarray, float], np.ndarray]
    r_plus: Callable[[np.ndarray], np.ndarray]
    r_minus: Callable[[np.ndarray], np.ndarray]

    # -- macroscopic quantities ------------------------------------------------

    def drift(self, c):
        return self.r_plus(c) - self.r_minus(c)

    def dI(self, c):
        """I'(c) = ln(r_-/r_+); zero exactly at the fixed points."""
        return np.log(self.r_minus(c) / self.r_plus(c))

    def d2I(self, c, h: float = 1e-06) -> float:
        return float((self.dI(c + h) - self.dI(c - h)) / (2.0 * h))

    def barrier(self, c_from: float, c_to: float, n_quad: int = 200001) -> float:
        """int_{c_from}^{c_to} I'(c) dc by high-order quadrature."""
        grid = np.linspace(c_from, c_to, n_quad)
        return float(np.trapezoid(self.dI(grid), grid))

    # -- exact lattice quantities ----------------------------------------------

    def log_pi(self, V: float, n_max: int) -> np.ndarray:
        """Unnormalised log stationary measure, exact, from the detailed-balance
        recursion pi_n / pi_{n-1} = R_+(n-1) / R_-(n).

        A chain on a line always satisfies detailed balance with respect to its
        own stationary measure -- there is no cycle in state space to carry a
        current.  This is why one dimension cannot exhibit the irreversible
        correction to the prefactor, and why the open problem is genuinely
        multidimensional.
        """
        n = np.arange(n_max + 1, dtype=float)
        step = np.empty(n_max + 1)
        step[0] = 0.0
        step[1:] = np.log(self.birth(n[:-1], V)) - np.log(self.death(n[1:], V))
        return np.cumsum(step)

    def log_mfpt(self, V: float, n_from: int, n_to: int,
                 n_max: int | None = None) -> float:
        """log of the exact mean hitting time of n_to > n_from.

        T(a->b) = sum_{n=a}^{b-1} (1 / (R_+(n) pi_n)) sum_{m<=n} pi_m,
        with pi unnormalised since the normalisation cancels.
        """
        if n_to <= n_from:
            raise ValueError("closed form is for hitting a state to the right")
        n_max = n_to if n_max is None else max(n_max, n_to)
        lp = self.log_pi(V, n_max)
        cum = np.logaddexp.accumulate(lp)
        idx = np.arange(n_from, n_to)
        return float(logsumexp(cum[idx] - lp[idx]
                               - np.log(self.birth(idx.astype(float), V))))

    def log_mfpt_down(self, V: float, n_from: int, n_to: int,
                      n_max: int) -> float:
        """log of the exact mean hitting time of n_to < n_from.

        Mirror of the upward formula: reversing the lattice swaps the roles of
        the birth and death rates and turns the partial sum below n into the
        partial sum above it,

            T(a->b) = sum_{n=b+1}^{a} (1 / (R_-(n) pi_n)) sum_{m>=n} pi_m.

        Needed because near a bifurcation it is the *upper* well that develops a
        small barrier, and a small barrier is what keeps the sparse linear
        solves conditioned (see `jump_process`).
        """
        if n_to >= n_from:
            raise ValueError("this formula is for hitting a state to the left")
        lp = self.log_pi(V, n_max)
        tail = np.logaddexp.accumulate(lp[::-1])[::-1]
        idx = np.arange(n_to + 1, n_from + 1)
        terms = tail[idx] - lp[idx] - np.log(self.death(idx.astype(float), V))
        return float(logsumexp(terms))

    # -- WKB predictions -------------------------------------------------------

    def log_pi_wkb(self, V: float, c: np.ndarray, c_ref: float) -> np.ndarray:
        """WKB form of ln pi, normalised to vanish at c_ref.

        -V I(c) - (1/2) ln(R_+ R_-), with I measured from c_ref.
        """
        c = np.asarray(c, dtype=float)
        out = np.empty_like(c)
        for i, ci in enumerate(c):
            out[i] = -V * self.barrier(c_ref, float(ci))
        amp = -0.5 * np.log(self.birth(c * V, V) * self.death(c * V, V))
        amp_ref = -0.5 * np.log(
            self.birth(np.array([c_ref * V]), V)
            * self.death(np.array([c_ref * V]), V))
        return out + amp - amp_ref

    def prefactor_prediction(self, c_well: float, c_saddle: float,
                             to_saddle: bool) -> float:
        """A_inf with kappa = A_inf exp(-V dI); see the module docstring."""
        curv = self.d2I(c_well) * abs(self.d2I(c_saddle))
        A = float(self.r_plus(c_well)) * np.sqrt(curv) / (2.0 * np.pi)
        return 2.0 * A if to_saddle else A

    def log_prefactor(self, V: float, n_from: int, n_to: int, dI: float,
                      n_max: int | None = None) -> float:
        """log A(V) = V dI - log T(V), the exact subexponential content."""
        return V * dI - self.log_mfpt(V, n_from, n_to, n_max)


def schlogl_rates(dmu: float, k2: float):
    """Lumped macroscopic rates of the Schloegl model, Falasco-Esposito Eq. (240)."""
    k1 = k2 * np.exp(-dmu)

    def r_plus(c):
        c = np.asarray(c, dtype=float)
        return c ** 2 + 1.0

    def r_minus(c):
        c = np.asarray(c, dtype=float)
        return k1 * c ** 3 + k2 * c

    return r_plus, r_minus, k1


def scaled_chain(dmu: float, k2: float) -> Chain:
    """R_pm(n) = V r_pm(n/V) exactly: no mass-action discreteness."""
    r_plus, r_minus, _ = schlogl_rates(dmu, k2)
    return Chain(
        birth=lambda n, V: V * r_plus(np.asarray(n, dtype=float) / V),
        death=lambda n, V: V * r_minus(np.asarray(n, dtype=float) / V),
        r_plus=r_plus,
        r_minus=r_minus)


def mass_action_chain(dmu: float, k2: float) -> Chain:
    """Combinatorial rates: n(n-1)/V + V and (k1/V^2) n(n-1)(n-2) + k2 n."""
    r_plus, r_minus, k1 = schlogl_rates(dmu, k2)

    def birth(n, V):
        n = np.asarray(n, dtype=float)
        return n * (n - 1.0) / V + V

    def death(n, V):
        n = np.asarray(n, dtype=float)
        return k1 / V ** 2 * n * (n - 1.0) * (n - 2.0) + k2 * n

    return Chain(birth=birth, death=death, r_plus=r_plus, r_minus=r_minus)


def fixed_points(dmu: float, k2: float) -> np.ndarray:
    r_plus, r_minus, k1 = schlogl_rates(dmu, k2)
    roots = np.roots([-k1, 1.0, -k2, 1.0])
    real = roots[np.abs(roots.imag) < 1e-09 * max(1.0, float(np.abs(roots).max()))].real
    return np.sort(real[real > 0.0])
