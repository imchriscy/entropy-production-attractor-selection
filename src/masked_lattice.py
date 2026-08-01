"""A jump process on an irregular sublattice, so the linear solve stays conditioned.

Why this exists.  `jump_process.LatticeJumpProcess` works on a rectangular box.
For the gauge family that was fine, because the quasipotential was known and the
box could be chosen to end exactly where the mass did.  For a real network the
quasipotential is not known in advance, and a merely geometric box is fatal: on the
toggle switch a box reaching 1.3 times the largest fixed point carries a dynamic
range of exp(V (I_max - I_min)) with V (I_max - I_min) ~ 400 to 740, so the
stationary solve returns tens of thousands of nonpositive entries and the answer is
noise dressed as a distribution.

The cure is to keep only the states that carry appreciable mass.  Since

    -log pi = V I + O(1),

a first solve at small V furnishes an estimate of I good to O(1/V) -- far better
than needed to decide which states matter -- and the sublattice
{ V (I - I_min) <= depth } then has dynamic range e^{depth} by construction.  With
depth ~ 22 that is 1e-10, comfortably inside double precision, and the state count
drops by a large factor as a bonus.

Boundary handling.  Jumps that would leave the kept set are dropped, which makes
the boundary reflecting, exactly as in the rectangular case.  `stationary` reports
the mass sitting on states that have at least one dropped jump, so the assumption
that the truncation is harmless is checked rather than trusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class MaskedLattice:
    """Jumps m -> m + nu_i at rate V r_i(m/V), restricted to a kept set of sites."""

    jumps: np.ndarray
    rates: Sequence[Callable[[np.ndarray], np.ndarray]]
    sites: np.ndarray
    _lookup: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.jumps = np.asarray(self.jumps, dtype=int)
        self.sites = np.asarray(self.sites, dtype=int)
        if len(self.rates) != self.jumps.shape[0]:
            raise ValueError("one rate function per jump vector")
        self.dim = self.jumps.shape[1]
        self.n_states = self.sites.shape[0]
        self._lo = self.sites.min(axis=0)
        self._span = (self.sites.max(axis=0) - self._lo) + 1
        self._key = self._encode(self.sites)
        order = np.argsort(self._key)
        self._key_sorted = self._key[order]
        self._index_of_sorted = order

    def _encode(self, m: np.ndarray) -> np.ndarray:
        m = np.atleast_2d(m)
        out = np.zeros(m.shape[0], dtype=np.int64)
        for k in range(self.dim):
            out = out * self._span[k] + (m[:, k] - self._lo[k])
        return out

    def index(self, m: np.ndarray) -> np.ndarray:
        """Row index of each site; -1 where the site is not kept."""
        m = np.atleast_2d(np.asarray(m, dtype=int))
        inside = np.all((m >= self._lo) & (m < self._lo + self._span), axis=1)
        key = np.full(m.shape[0], -1, dtype=np.int64)
        key[inside] = self._encode(m[inside])
        pos = np.searchsorted(self._key_sorted, key)
        pos = np.clip(pos, 0, self.n_states - 1)
        hit = inside & (self._key_sorted[pos] == key)
        out = np.where(hit, self._index_of_sorted[pos], -1)
        return out

    def coords(self) -> np.ndarray:
        return self.sites

    def generator(self, V: float) -> sp.csr_matrix:
        m = self.sites
        c = m / V
        src, dst, val = [], [], []
        diag = np.zeros(self.n_states)
        for nu, rate in zip(self.jumps, self.rates):
            R = V * np.asarray(rate(c), dtype=float)
            R = np.where(np.isfinite(R) & (R > 0.0), R, 0.0)
            j = self.index(m + nu)
            take = (j >= 0) & (R > 0)
            i = np.flatnonzero(take)
            src.append(i)
            dst.append(j[i])
            val.append(R[i])
            diag[i] -= R[i]
        src = np.concatenate(src + [np.arange(self.n_states)])
        dst = np.concatenate(dst + [np.arange(self.n_states)])
        val = np.concatenate(val + [diag])
        return sp.csr_matrix((val, (src, dst)), shape=(self.n_states, self.n_states))

    def truncation_mask(self) -> np.ndarray:
        """States from which at least one jump was dropped."""
        out = np.zeros(self.n_states, dtype=bool)
        for nu in self.jumps:
            out |= self.index(self.sites + nu) < 0
        return out

    def stationary(self, V: float) -> tuple[np.ndarray, float]:
        L = self.generator(V)
        A = L.T.tolil()
        A[0, :] = 1.0
        b = np.zeros(self.n_states)
        b[0] = 1.0
        pi = spla.spsolve(A.tocsc(), b)
        n_bad = int((pi <= 0.0).sum())
        pi = np.maximum(pi, 0.0)
        total = pi.sum()
        pi = pi / total
        return pi, float(pi[self.truncation_mask()].sum()), n_bad


def rectangular_sites(origin, box) -> np.ndarray:
    origin = np.asarray(origin, dtype=int)
    box = np.asarray(box, dtype=int)
    shape = tuple(int(b - o) + 1 for b, o in zip(box, origin))
    grids = np.meshgrid(*[np.arange(o, o + s) for o, s in zip(origin, shape)],
                        indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)


def sites_within_depth(I_of_c, c_lo, c_hi, V: float, depth: float, seed_c) -> np.ndarray:
    """Integer sites at scale V whose estimated V (I - I_min) is at most `depth`.

    `I_of_c` maps an (n, dim) array of concentrations to quasipotential values; it
    is evaluated on the candidate sites n / V, so the caller's estimate of I may
    live on a completely different lattice.  Getting this wrong is easy and silent:
    passing sites measured in units of one V and using them at another produces a
    kept set in the wrong place, with the wells outside it.

    Only the connected component containing `seed_c` is kept.  A far-away shallow
    pocket would otherwise be included even though probability cannot reach it
    through the discarded high ground.
    """
    c_lo = np.asarray(c_lo, float)
    c_hi = np.asarray(c_hi, float)
    lo_n = np.floor(c_lo * V).astype(int)
    hi_n = np.ceil(c_hi * V).astype(int)
    cand = rectangular_sites(lo_n, hi_n)
    I = np.asarray(I_of_c(cand / V), float)
    ok = np.isfinite(I)
    if not ok.any():
        raise ValueError("no finite quasipotential estimate on the candidate box")
    keep = ok & (V * (I - I[ok].min()) <= depth)
    if not keep.any():
        raise ValueError("depth cutoff kept nothing")
    kept = cand[keep]
    target = np.asarray(seed_c, float) * V
    start = kept[int(np.argmin(np.linalg.norm(kept - target, axis=1)))]
    return _largest_component(kept, seed=start)


def _largest_component(sites: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Nearest-neighbour connected component of `sites` containing `seed`."""
    lo = sites.min(axis=0)
    span = sites.max(axis=0) - lo + 1
    present = np.zeros(tuple(span), dtype=bool)
    present[tuple((sites - lo).T)] = True
    seen = np.zeros_like(present)
    start = tuple(np.asarray(seed, dtype=int) - lo)
    if not present[start]:
        raise ValueError("seed site is not in the kept set")
    stack = [start]
    seen[start] = True
    dim = sites.shape[1]
    while stack:
        cur = stack.pop()
        for k in range(dim):
            for step in (-1, 1):
                nxt = list(cur)
                nxt[k] += step
                if 0 <= nxt[k] < span[k]:
                    t = tuple(nxt)
                    if present[t] and not seen[t]:
                        seen[t] = True
                        stack.append(t)
    idx = np.argwhere(seen)
    return idx + lo
