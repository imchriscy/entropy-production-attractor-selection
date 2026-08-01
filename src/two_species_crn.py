"""A bistable two-species open CRN, built from a reaction list rather than a rate law.

Why this exists.  The strongest form of the gauge argument needs a network in
which the achievable interval of sigma_lo/sigma_hi straddles unity, and so far
that has only been exhibited on the genetic toggle switch, whose rates are an
effective law rather than a reaction list.  The toggle cannot be repaired.  Local
detailed balance forces

    log( w+_rho / w-_rho ) = mu_rho - log x

with mu_rho constant, so for a reaction that changes X by one the ratio of the
two directions can depend on the internal state only through log x.  A repressor
acting through promoter occupancy is a catalyst: it multiplies both directions
and cancels in that ratio.  There is therefore no way to put the Hill factor
1/(1+y^beta) into the birth rate of X and leave the death rate proportional to x
alone.  Hill birth with linear death is the infinitely driven limit of a real
network, not a real network, and asking for its entropy production is asking for
the finite part of an infinity.

So the reaction list comes first here and whatever drift it produces is the
model.  Every reaction is elementary, reversible and mass action, every fuel is
chemostatted, and local detailed balance then holds by construction and is
checked anyway.

The reactions.  A reaction is indexed by the species it moves, and by the powers
(p, q) of X and Y appearing on its left.  For a reaction moving X,

    Z_rho + p X + q Y  <=>  (p+1) X + q Y,

with mass-action rates k+ x^p y^q forward and k- x^(p+1) y^q backward, so Y is a
catalyst and the affinity is log(k+/k-) - log x, a function of x alone.  Reactions
moving Y are the mirror image.

Every rate is a monomial with a non-negative coefficient, so the drift is a pair
of polynomials, and bistability has to be arranged rather than assumed; the
default constants below do arrange it.

The gauge.  Each reaction is divided between two fuels carrying fractions theta
of the forward and psi of the backward rate.  The totals in each jump direction
are preserved exactly, so the generator, the quasipotential and every occupation
are untouched, while the reaction pairs are thermodynamically distinct and their
entropy production is not.  Since the affinity of an X-reaction depends only on x
and that of a Y-reaction only on y, and the two wells are ordered oppositely in
the two coordinates, loading the asymmetry onto X or onto Y points sigma at
opposite wells.  That is the ingredient the one-species case cannot supply.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import fsolve


@dataclass(frozen=True)
class Reaction:
    """One reversible elementary reaction, in the notation of the module docstring."""

    kf: float
    kb: float
    species: str          # 'x' or 'y', the species this reaction moves by one
    p: int = 0            # power of x on the left
    q: int = 0            # power of y on the left

    def __post_init__(self):
        if self.species not in ("x", "y"):
            raise ValueError(f"species must be 'x' or 'y', got {self.species!r}")
        if self.kf <= 0.0 or self.kb <= 0.0:
            raise ValueError("both directions must have positive rate constants: "
                             "a one-way reaction has infinite affinity")

    def forward(self, x, y):
        return self.kf * x ** self.p * y ** self.q

    def backward(self, x, y):
        if self.species == "x":
            return self.kb * x ** (self.p + 1) * y ** self.q
        return self.kb * x ** self.p * y ** (self.q + 1)

    @property
    def jump(self) -> np.ndarray:
        return np.array([1, 0]) if self.species == "x" else np.array([0, 1])

    @property
    def mu(self) -> float:
        """Reservoir potential of this reaction's fuel, forced by local detailed
        balance: log(w+/w-) = mu - log(internal species moved)."""
        return float(np.log(self.kf / self.kb))


#: The network the argument is made on.  Six reversible mass-action reactions,
#: three moving each species,
#:
#:     A  + 2X <=> 3X        A' + 2Y <=> 3Y
#:     B  <=> X              B' <=> Y
#:     C  + Y  <=> X + Y     C' + X  <=> Y + X
#:
#: so the mutual repression is carried by each species accelerating the other's
#: removal, which is an ordinary bimolecular reaction and needs no promoter.  The
#: constants come from minimising the affinity it costs to move sigma's verdict
#: from one well to the other (`scripts/design_two_species_crn.py`), subject to
#: the wells sitting off the axes inside a small box, a slow saddle so that V
#: times the barrier stays small enough to resolve both wells on a lattice, and
#: wells that are not too stiff to integrate.  Nothing else about them is
#: special: local detailed balance holds for any positive constants.
SWITCH_REACTIONS: tuple[Reaction, ...] = (
    Reaction(kf=15.618563894411386, kb=11.17900728479349, species="x", p=2),
    Reaction(kf=0.08781693279057781, kb=4.301009556505064, species="x"),
    Reaction(kf=0.5994738620446499, kb=1.6519122059998317, species="x", q=1),
    Reaction(kf=8.640672713331254, kb=2.4040782979687982, species="y", q=2),
    Reaction(kf=4.441281106725754, kb=8.15954110795312, species="y"),
    Reaction(kf=0.21185067645428468, kb=3.5978733651602117, species="y", p=1),
)

#: Wells and saddle of `SWITCH_REACTIONS`, for seeding solves that should not
#: have to rediscover them.  The wells are 2.07 times apart in x and 2.94 in y,
#: in opposite senses, which is what lets the two species' reactions rank them
#: oppositely; the saddle's unstable rate is 0.18, so the barrier is shallow.
SWITCH_WELLS = (np.array([0.44499863337944334, 2.076486225135723]),
                np.array([0.5505039339984016, 1.8984434376556003]),
                np.array([0.9190632111179751, 0.706586117853388]))


@dataclass(frozen=True)
class TwoSpeciesCRN:

    reactions: tuple[Reaction, ...] = SWITCH_REACTIONS

    # ---- the process an observer of (X, Y) sees -------------------------------

    def totals(self, x, y):
        """(W+x, W-x, W+y, W-y): the four jump rates, summed over reactions."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = [np.zeros_like(x * y) for _ in range(4)]
        for r in self.reactions:
            i = 0 if r.species == "x" else 2
            out[i] = out[i] + r.forward(x, y)
            out[i + 1] = out[i + 1] + r.backward(x, y)
        return tuple(out)

    def drift(self, c):
        c = np.asarray(c, float)
        wxp, wxm, wyp, wym = self.totals(c[..., 0], c[..., 1])
        return np.stack([wxp - wxm, wyp - wym], axis=-1)

    def jacobian(self, c, h: float = 1e-6) -> np.ndarray:
        c = np.asarray(c, float)
        J = np.empty((2, 2))
        for j in range(2):
            e = np.zeros(2)
            e[j] = h
            J[:, j] = (self.drift(c + e) - self.drift(c - e)) / (2 * h)
        return J

    def diffusion(self, c) -> np.ndarray:
        """sum_r w_r nu_r nu_r^T, the bare noise matrix; diagonal for these jumps."""
        c = np.asarray(c, float)
        wxp, wxm, wyp, wym = self.totals(c[0], c[1])
        return np.diag([float(wxp + wxm), float(wyp + wym)])

    def fixed_points(self, grid=None) -> list[np.ndarray]:
        """All positive zeros of the drift, found from a grid of starts."""
        if grid is None:
            grid = np.linspace(0.05, 4.0, 13)
        found: list[np.ndarray] = []
        for x0 in grid:
            for y0 in grid:
                sol, _, ok, _ = fsolve(self.drift, [x0, y0], full_output=True)
                if ok != 1 or np.any(sol <= 0.0):
                    continue
                if np.max(np.abs(self.drift(sol))) > 1e-10:
                    continue
                if not any(np.allclose(sol, f, atol=1e-7) for f in found):
                    found.append(sol)
        return sorted(found, key=lambda c: c[0])

    def wells_and_saddle(self, grid=None):
        """(low-x well, saddle, high-x well); raises unless there are exactly three."""
        pts = self.fixed_points(grid)
        if len(pts) != 3:
            raise ValueError(f"expected three fixed points, found {len(pts)}")
        kinds = [np.linalg.eigvals(self.jacobian(c)).real.max() for c in pts]
        if not (kinds[0] < 0 < kinds[1] and kinds[2] < 0):
            raise ValueError(f"not a bistable arrangement: max eigenvalues {kinds}")
        return pts[0], pts[1], pts[2]

    def vorticity(self, c) -> float:
        """Antisymmetric part of the drift Jacobian; zero would make it a gradient."""
        J = self.jacobian(c)
        return float(J[0, 1] - J[1, 0])

    # ---- thermodynamics --------------------------------------------------------

    def entropy_production(self, c) -> float:
        """sum over reactions of current times affinity, each term non-negative."""
        x, y = float(c[0]), float(c[1])
        s = 0.0
        for r in self.reactions:
            wp, wm = r.forward(x, y), r.backward(x, y)
            s += (wp - wm) * np.log(wp / wm)
        return float(s)

    def check_local_detailed_balance(self, pts=None) -> float:
        """Largest violation of log(w+/w-) = mu_rho - log(species moved).

        This is the statement that each reaction exchanges one molecule with a
        reservoir at a fixed potential, and it is what makes the entropy
        production of the split network mean anything.
        """
        if pts is None:
            g = np.linspace(0.2, 3.5, 23)
            pts = [(a, b) for a in g for b in g]
        worst = 0.0
        for x, y in pts:
            for r in self.reactions:
                lhs = np.log(r.forward(x, y) / r.backward(x, y))
                internal = np.log(x if r.species == "x" else y)
                worst = max(worst, abs(lhs - (r.mu - internal)))
        return float(worst)

    def cycle_affinities(self) -> dict[str, float]:
        """Differences of fuel potentials within each species' group.

        Reactions moving the same species and differing only in fuel close a
        cycle whose affinity is the difference of the two potentials; all of
        them zero would mean equilibrium and sigma identically zero.
        """
        out: dict[str, float] = {}
        for s in ("x", "y"):
            group = [r for r in self.reactions if r.species == s]
            for i, r in enumerate(group[1:], start=1):
                out[f"{s}: fuel {i} vs 0"] = r.mu - group[0].mu
        return out

    # ---- the gauge -------------------------------------------------------------

    def split(self, shares) -> "TwoSpeciesCRN":
        """Divide every reaction between two fuels, preserving the totals exactly.

        `shares` is one (theta, psi) pair per reaction: theta of the forward rate
        and psi of the backward rate go to the first fuel, the rest to the
        second.  theta = psi restores a thermodynamically trivial split.
        """
        shares = list(shares)
        if len(shares) != len(self.reactions):
            raise ValueError(f"need {len(self.reactions)} share pairs, "
                             f"got {len(shares)}")
        out: list[Reaction] = []
        for r, (th, ps) in zip(self.reactions, shares):
            if not (0.0 < th < 1.0 and 0.0 < ps < 1.0):
                raise ValueError("shares must lie strictly inside (0, 1)")
            out.append(replace(r, kf=r.kf * th, kb=r.kb * ps))
            out.append(replace(r, kf=r.kf * (1 - th), kb=r.kb * (1 - ps)))
        return TwoSpeciesCRN(tuple(out))

    def totals_differ_from(self, other: "TwoSpeciesCRN", pts=None) -> float:
        """Largest disagreement between two networks' four jump rates."""
        if pts is None:
            g = np.linspace(0.2, 3.5, 23)
            pts = [(a, b) for a in g for b in g]
        worst = 0.0
        for x, y in pts:
            for u, v in zip(self.totals(x, y), other.totals(x, y)):
                worst = max(worst, abs(float(u) - float(v)))
        return float(worst)


def loaded_on(crn: TwoSpeciesCRN, species: str, theta: float = 0.5,
              psi: float = 0.02) -> TwoSpeciesCRN:
    """Split asymmetrically on one species' reactions and trivially on the other.

    Putting the whole thermodynamic asymmetry on the X reactions makes sigma a
    function of x alone, and on the Y reactions a function of y alone.  Because
    the two wells are ordered oppositely in x and y, these two choices rank the
    wells oppositely, and mixtures sweep the interval between.
    """
    shares = [(theta, psi) if r.species == species else (0.5, 0.5)
              for r in crn.reactions]
    return crn.split(shares)
