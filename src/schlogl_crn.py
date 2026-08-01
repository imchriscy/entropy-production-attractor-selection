"""Schlogl bistability as an explicit open chemical reaction network.

Two things are built here.

First, a genuine open CRN rather than a phenomenological rate law: elementary
reversible reactions, mass action kinetics, chemostatted species, chemical
potentials, and local detailed balance verified rather than asserted.  This
matters because the weakest point of a gauge argument is the reply that
splitting a rate changes the physical network and that entropy production was
never a function of the observed process alone.  The reply is answered by
exhibiting networks that are physically legitimate one at a time.

Second, the Maxwell point, where the argument is sharpest.  Away from it the
quasipotential decides by an exponential and every criterion correlated with the
quasipotential looks right.  At it the exponential cancels and whatever remains
is doing the deciding.  For one species everything at that point is available in
closed form, with no lattice, no fitting and no extrapolation.

The network.  One internal species X in volume V and several chemostatted
species.  A class-p reaction is

    Y_p + p X  <=>  (p+1) X,

with mass-action propensities k_+ c^p forward and k_- c^(p+1) backward, so a
class-p channel is at equilibrium at the concentration c* = k_+/k_-.  Using
classes 0 and 2,

    R1:  A  + 2X  <=>  3X          R3:  B   <=>  X
    R2:  A' + 2X  <=>  3X          R4:  B'  <=>  X

R1 and R2 are the same transformation of X driven by two different fuels, which
is ordinary chemistry and not a relabelling: one reaction driven by ATP and the
same one driven by GTP.  An observer counting X sees only the class totals

    W+(c) = F_0 + F_2 c^2,    W-(c) = B_0 c + B_2 c^3,

so the generator, the quasipotential, the stationary law and the occupations
depend on the totals alone.  Entropy production does not, being a sum over
thermodynamically distinct reactions.

Fixing the totals by the macroscopic rate law.  Requiring
W+ - W- = -k (c-r1)(c-r2)(c-r3) with r1 < r2 < r3 gives

    F_0 = k S3,   B_0 = k S2,   F_2 = k S1,   B_2 = k,

with S1, S2, S3 the elementary symmetric polynomials of the roots.  Two
consequences are worth noticing, because they are what makes the one-species
case rigid.  The class-0 total sits at equilibrium at u = S3/S2, which is the
harmonic-type mean of the roots and is therefore below r1; the class-2 total
sits at v = S1, which is above r3.  Both wells are thus on the same side of each
class's equilibrium, and every channel is driven in the same direction at both
wells.  That is why circulation cannot reverse the ranking of sigma here, and
why the refutation below has to be made by getting the answer wrong rather than
by making it ambiguous.

Closed forms at the Maxwell point.  For a birth-death chain the exact stationary
law is a product, and Euler-Maclaurin turns it into

    log pi(cV) = -V I(c) + phi(c) + O(1/V),
    I(c) = -int log(W+/W-) dc,      phi(c) = -(1/2) log(W+ W-),

so the amplitude is local and explicit in one dimension.  The Maxwell point is
where I(r1) = I(r3), that is where the integral of log(W+/W-) across the two
wells vanishes; note that W+/W- does not depend on k, so neither does the
Maxwell point.  There, with Gaussian widths from I'' = |F'|/W at each well,

    P_lo/P_hi = sqrt[ W(r3) |F'(r3)| / ( W(r1) |F'(r1)| ) ],

which is again independent of k.  `check_closed_form` compares this with the
exact chain instead of trusting the derivation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def symmetric(roots) -> tuple[float, float, float]:
    r1, r2, r3 = roots
    return r1 + r2 + r3, r1 * r2 + r1 * r3 + r2 * r3, r1 * r2 * r3


@dataclass(frozen=True)
class Schlogl:
    """The projected process: three roots of the drift and an overall rate scale."""

    roots: tuple[float, float, float] = (1.0, 2.0, 3.0)
    k: float = 1.0

    def __post_init__(self):
        r1, r2, r3 = self.roots
        if not 0.0 < r1 < r2 < r3:
            raise ValueError(f"roots must be positive and ordered, got {self.roots}")

    @property
    def totals(self) -> dict[str, float]:
        S1, S2, S3 = symmetric(self.roots)
        return {"F0": self.k * S3, "B0": self.k * S2,
                "F2": self.k * S1, "B2": self.k}

    def birth_death(self, c):
        c = np.asarray(c, float)
        t = self.totals
        return t["F0"] + t["F2"] * c ** 2, t["B0"] * c + t["B2"] * c ** 3

    def drift(self, c):
        wp, wm = self.birth_death(c)
        return wp - wm

    def drift_slope(self, c) -> float:
        """F'(c), by the factored form; negative at the two stable states."""
        r1, r2, r3 = self.roots
        c = float(c)
        return -self.k * ((c - r2) * (c - r3) + (c - r1) * (c - r3)
                          + (c - r1) * (c - r2))

    def log_rate_ratio(self, c):
        wp, wm = self.birth_death(c)
        return np.log(wp / wm)

    def depth_difference(self) -> float:
        """I(r1) - I(r3), zero exactly at the Maxwell point.  Free of k."""
        r1, _, r3 = self.roots
        return quad(lambda c: self.log_rate_ratio(c), r1, r3, limit=200)[0]

    def occupation_ratio(self) -> float:
        """P_lo/P_hi from the amplitude and the two Gaussian widths.

        Only meaningful at the Maxwell point, where the exponential cancels.
        """
        r1, r2, r3 = self.roots
        w_lo, _ = self.birth_death(r1)
        w_hi, _ = self.birth_death(r3)
        return float(np.sqrt(w_hi * abs(self.drift_slope(r3))
                             / (w_lo * abs(self.drift_slope(r1)))))

    def stationary_law(self, V: float):
        """Exact stationary law of the chain; the product formula, in logs."""
        r3 = self.roots[2]
        n = np.arange(int(round(3.0 * r3 * V)) + 1)
        c = n / V
        wp, wm = self.birth_death(c)
        with np.errstate(divide="ignore"):
            step = np.log(V * wp[:-1]) - np.log(V * wm[1:])
        log_pi = np.concatenate([[0.0], np.cumsum(step)])
        log_pi -= log_pi.max()
        pi = np.exp(log_pi)
        return n, pi / pi.sum()

    def exact_occupation_ratio(self, V: float) -> float:
        n, pi = self.stationary_law(V)
        split = self.roots[1] * V
        return float(pi[n < split].sum() / pi[n >= split].sum())

    def check_closed_form(self, Vs=(200.0, 400.0, 800.0, 1600.0, 3200.0)):
        """Relative gap between the closed form and the extrapolated exact chain."""
        Vs = np.asarray(Vs, float)
        vals = np.array([self.exact_occupation_ratio(V) for V in Vs])
        A = np.stack([np.ones_like(Vs), 1.0 / Vs], axis=1)
        coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
        cf = self.occupation_ratio()
        return float(abs(coef[0] - cf) / cf), float(coef[0]), cf


def maxwell_point(frac: float, r1: float = 1.0, k: float = 1.0,
                  span=(1.02, 400.0)) -> Schlogl:
    """The member whose two wells are exactly equally deep.

    `frac` places the saddle between the wells, r2 = r1 + frac (r3 - r1); the
    map c -> lambda c is a symmetry of the whole construction, so `frac` is the
    only parameter that matters and r1 merely sets the scale.
    """
    def residual(r3: float) -> float:
        return Schlogl((r1, r1 + frac * (r3 - r1), r3), k).depth_difference()

    lo, hi = r1 * span[0], r1 + span[1]
    grid = np.geomspace(lo, hi, 400)
    vals = np.array([residual(x) for x in grid])
    sign_change = np.flatnonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)
    if sign_change.size == 0:
        raise ValueError(f"no Maxwell point for frac={frac}")
    i = sign_change[0]
    r3 = brentq(residual, grid[i], grid[i + 1], xtol=1e-13)
    return Schlogl((r1, r1 + frac * (r3 - r1), r3), k)


@dataclass(frozen=True)
class SchloglCRN:
    """One thermodynamically distinct realisation of a given projected process.

    Each class total is divided between two fuels; the shares are the fraction
    carried by the first of the pair.  Any value strictly inside (0, 1) is a
    legitimate network and none of them changes anything an observer of X can
    measure.
    """

    process: Schlogl = field(default_factory=Schlogl)
    f_F0: float = 0.5
    f_B0: float = 0.5
    f_F2: float = 0.5
    f_B2: float = 0.5

    def channels(self) -> list[tuple[float, float, int]]:
        """(forward coefficient, backward coefficient, class) for each reaction."""
        t = self.process.totals
        return [
            (t["F2"] * self.f_F2, t["B2"] * self.f_B2, 2),
            (t["F2"] * (1 - self.f_F2), t["B2"] * (1 - self.f_B2), 2),
            (t["F0"] * self.f_F0, t["B0"] * self.f_B0, 0),
            (t["F0"] * (1 - self.f_F0), t["B0"] * (1 - self.f_B0), 0),
        ]

    def entropy_production(self, c) -> float:
        """sum over reactions of current times affinity; each term non-negative."""
        c = float(c)
        s = 0.0
        for kf, kb, p in self.channels():
            wp, wm = kf * c ** p, kb * c ** (p + 1)
            s += (wp - wm) * np.log(wp / wm)
        return float(s)

    def chemical_potentials(self) -> dict[str, float]:
        """Reservoir potentials relative to mu_X0, forced by local detailed balance."""
        names = ["A", "A'", "B", "B'"]
        return {n: float(np.log(kf / kb)) for n, (kf, kb, _) in
                zip(names, self.channels())}

    def check_local_detailed_balance(self, cs=None) -> float:
        """Largest violation of log(w+/w-) = mu_fuel - mu_X(c), over a range of c.

        Every class-p reaction consumes one fuel molecule and produces one X, so
        the right-hand side is the same function of c for all of them; what
        differs is the constant, which is the reservoir's potential.
        """
        if cs is None:
            cs = np.linspace(0.2, 5.0, 97) * self.process.roots[2] / 3.0
        cs = np.asarray(cs, float)
        worst = 0.0
        for (kf, kb, p), mu in zip(self.channels(),
                                   self.chemical_potentials().values()):
            affinity = np.log((kf * cs ** p) / (kb * cs ** (p + 1)))
            worst = max(worst, float(np.abs(affinity - (mu - np.log(cs))).max()))
        return worst

    def cycle_affinities(self) -> dict[str, float]:
        """Affinities of the independent cycles: differences of fuel potentials.

        With one internal species and four reactions there are three of them.
        All zero means equilibrium and sigma = 0 everywhere.
        """
        mu = self.chemical_potentials()
        return {"A -> A'": mu["A"] - mu["A'"],
                "B -> B'": mu["B"] - mu["B'"],
                "A -> B": mu["A"] - mu["B"]}
