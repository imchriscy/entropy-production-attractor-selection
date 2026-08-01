"""Exact stationary law of the toggle switch, on a sublattice chosen by bootstrap.

The chicken-and-egg problem.  Keeping the linear solve conditioned needs the
sublattice { V (I - I_min) <= depth }, which needs I; getting I needs a solve.  The
way through is that the sublattice only needs I to within a fraction of a barrier,
while the *answer* needs it to 1e-3.  So a coarse solve at small V, where the
dynamic range is harmless, supplies a good enough map of I to carve the domain for
a solve at large V, whose own I is then better still.

The estimate used is I ~ -(log pi)/V, whose error is the amplitude, O(1/V).  On the
seed grid that shifts the depth contour by O(1) sites, which is irrelevant for a
cutoff whose only job is to discard states holding e^{-22} of the mass.

Every solve reports the number of nonpositive entries returned by the sparse
solver.  That count is the honest indicator of conditioning failure: on a
rectangular box at V = 130 it runs to ninety thousand, and the stationary law is
then noise formatted as a distribution.  It must be zero.

The bootstrap interpolates the seed estimate of I onto the candidate sites of the
target lattice.  Interpolation, not reuse of site indices: a seed taken at V_seed
lives on integers n = c V_seed, and using those integers at another V puts the kept
set in the wrong place -- with the wells outside it -- without any error being
raised.  That bug was hit once here and cost a run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))

from masked_lattice import MaskedLattice, rectangular_sites, sites_within_depth
from toggle import JUMPS_2D, Toggle

DEPTH = 22.0
V_SEED = 40.0
SEED_MARGIN = 1.35
BIG = 1000000.0


class Seed:
    """A coarse map of the quasipotential, interpolatable at any concentration."""

    def __init__(self, tog: Toggle, V_seed: float = V_SEED, margin: float = SEED_MARGIN):
        fps = tog.fixed_points()
        top = margin * float(fps.max())
        n_top = int(np.ceil(top * V_seed))
        sites = rectangular_sites([0, 0], [n_top, n_top])
        proc = MaskedLattice(jumps=JUMPS_2D, rates=tog.rate_list(), sites=sites)
        pi, edge, n_bad = proc.stationary(V_seed)
        with np.errstate(divide="ignore"):
            I = -np.log(pi) / V_seed
        grid = np.arange(n_top + 1) / V_seed
        field = np.where(np.isfinite(I), I, BIG).reshape(n_top + 1, n_top + 1)
        self.V_seed = V_seed
        self.c_lo = np.array([0.0, 0.0])
        self.c_hi = np.array([top, top])
        self.edge_mass = edge
        self.n_nonpositive = n_bad
        self._interp = RegularGridInterpolator((grid, grid), field,
                                               bounds_error=False, fill_value=BIG)

    def __call__(self, c) -> np.ndarray:
        return self._interp(np.atleast_2d(np.asarray(c, float)))

    def at(self, p) -> float:
        return float(self(np.atleast_2d(p))[0])


def required_depth(tog: Toggle, seed: Seed, V: float,
                   margin: float = 7.0, cap: float = 30.0) -> float:
    """Depth that certainly keeps the saddle, hence keeps the two wells connected.

    This is the one place where the carving can fail silently.  If depth drops below
    V * barrier the saddle is discarded, the kept set splits into two components,
    and `_largest_component` quietly returns one well's basin alone -- a perfectly
    well-conditioned solve of the wrong problem.  So the depth is set from the
    estimated barrier rather than fixed, and `solve_at` additionally asserts that
    both wells and the saddle survived.
    """
    lo, saddle, hi = tog.classify()
    barrier = max(seed.at(saddle) - seed.at(lo), seed.at(saddle) - seed.at(hi))
    return float(min(cap, max(DEPTH, V * barrier + margin)))


def _contains(sites: np.ndarray, c, V: float, radius: int = 4) -> bool:
    n = np.asarray(c, float) * V
    return bool(np.any(np.all(np.abs(sites - n) <= radius, axis=1)))


def solve_at(tog: Toggle, V: float, seed: Seed,
             depth: float | None = None, passes: int = 2):
    """Stationary law at V on the depth-carved sublattice, refining I each pass."""
    cls = tog.classify()
    if cls is None:
        raise ValueError("not bistable")
    lo, saddle, hi = cls
    if depth is None:
        depth = required_depth(tog, seed, V)
    field, c_lo, c_hi = seed, seed.c_lo, seed.c_hi
    seed_c = lo if seed.at(lo) <= seed.at(hi) else hi

    info = None
    for _ in range(passes):
        kept = sites_within_depth(field, c_lo, c_hi, V, depth, seed_c)
        for name, p in (("lower well", lo), ("saddle", saddle), ("upper well", hi)):
            if not _contains(kept, p, V):
                raise ValueError(
                    f"the carved sublattice lost the {name} at V={V}, depth={depth:.1f}"
                    ": the domain has split and the solve would be of the wrong problem")
        proc = MaskedLattice(jumps=JUMPS_2D, rates=tog.rate_list(), sites=kept)
        pi, edge, n_bad = proc.stationary(V)
        with np.errstate(divide="ignore"):
            I = -np.log(pi) / V
        info = {"n_states": proc.n_states, "edge_mass": edge, "n_nonpositive": n_bad,
                "depth": float(depth)}
        field = _scatter_field(kept, I, V)
        c_lo = kept.min(axis=0) / V
        c_hi = kept.max(axis=0) / V
    return proc, pi, kept, I, info


def _scatter_field(sites: np.ndarray, I: np.ndarray, V: float):
    """Wrap a value-per-site array as a callable on concentrations (nearest site)."""
    lo = sites.min(axis=0)
    span = sites.max(axis=0) - lo + 1
    grid = np.full(tuple(span), BIG)
    vals = np.where(np.isfinite(I), I, BIG)
    grid[tuple((sites - lo).T)] = vals

    def f(c):
        n = np.round(np.atleast_2d(np.asarray(c, float)) * V).astype(int) - lo
        inside = np.all((n >= 0) & (n < span), axis=1)
        out = np.full(n.shape[0], BIG)
        if inside.any():
            out[inside] = grid[tuple(n[inside].T)]
        return out

    return f


def log_pi_at(sites: np.ndarray, log_pi: np.ndarray, V: float,
              c_star, radius: int = 4) -> float:
    """Quadratic fit of log pi near c_star, evaluated at c_star exactly.

    The wells do not sit on lattice sites.  Reading a single nearest site instead
    leaves an O(1/V) systematic that differs between the two wells, which is the
    same order as the amplitude being measured.
    """
    n_star = np.asarray(c_star, float) * V
    near = np.all(np.abs(sites - n_star) <= radius, axis=1)
    d = (sites[near] - n_star) / V
    y = log_pi[near]
    ok = np.isfinite(y)
    d, y = d[ok], y[ok]
    if len(d) < 6:
        raise ValueError(f"only {len(d)} usable sites near {np.asarray(c_star)}")
    A = np.stack([np.ones(len(d)), d[:, 0], d[:, 1],
                  d[:, 0] ** 2, d[:, 0] * d[:, 1], d[:, 1] ** 2], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0])


def barrier_estimate(tog: Toggle, V_seed: float = V_SEED):
    """Rough barriers and well-depth difference from one coarse solve.

    Used only to choose parameters: the aim is to find a corner of parameter space
    where V * barrier stays under about 20 at a V large enough for the asymptotics.
    """
    if tog.classify() is None:
        return None
    lo, sd, hi = tog.classify()
    seed = Seed(tog, V_seed)
    i_lo, i_sd, i_hi = seed.at(lo), seed.at(sd), seed.at(hi)
    if max(i_lo, i_sd, i_hi) >= BIG / 2:
        return None
    return {"barrier_lo": i_sd - i_lo, "barrier_hi": i_sd - i_hi,
            "dI_wells": i_lo - i_hi,
            "n_nonpositive": seed.n_nonpositive, "edge_mass": seed.edge_mass}
