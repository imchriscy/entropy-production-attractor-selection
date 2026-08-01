"""Lattice jump processes in d dimensions: exact stationary law and exact MFPT.

Why linear algebra rather than Gillespie.  The quantity wanted is the escape
rate at large volume, which is exponentially small; simulating it directly means
waiting for rare events and then fighting statistical error at exactly the
precision where the prefactor lives.  Both the stationary measure and the mean
first passage time are instead solutions of *sparse linear systems*, so they can
be had to machine precision with no statistics at all:

    stationary law     L^T pi = 0                 (one row replaced by 1^T pi = 1)
    mean hitting time  (L h)(m) = -1 off target,  h = 0 on target

With five nonzeros per row a lattice of a few hundred thousand states is routine,
which covers V up to a few hundred in two dimensions -- enough to read off the
asymptotics.

How the prefactor is extracted.  Rather than divide out a separately computed
barrier (which would need the quasipotential to absolute accuracy ~1e-5, since
an error d shows up multiplied as e^{V d}), the exponential and the
subexponential parts are fitted together:

    log T(V) = V dI - alpha log V + beta.

The slope gives the barrier, and (alpha, beta) *are* the prefactor question.
gMAM then serves only as an independent sanity check on the fitted dI, at the
1e-4 relative accuracy it can deliver, which is plenty for that role.

Calibration discipline.  This module is exercised first on a one-dimensional
birth-death chain, where `bd_chain.log_mfpt` gives the answer as a closed-form
sum.  Nothing here is used in two dimensions until that comparison passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class LatticeJumpProcess:
    """Jumps m -> m + nu_i at mesoscopic rate V * r_i(m / V).

    Using the scaled convention R_i(m) = V r_i(m/V) rather than combinatorial
    mass-action rates is deliberate: in one dimension the two differ in the
    prefactor by a finite factor (see `bd_chain`), so mixing them would confound
    the irreversible effect being measured with a discreteness effect.
    """

    jumps: np.ndarray
    rates: Sequence[Callable[[np.ndarray], np.ndarray]]
    box: np.ndarray
    origin: np.ndarray | None = None

    def __post_init__(self):
        self.jumps = np.asarray(self.jumps, dtype=int)
        self.box = np.asarray(self.box, dtype=int)
        if self.origin is None:
            self.origin = np.zeros(self.jumps.shape[1], dtype=int)
        self.origin = np.asarray(self.origin, dtype=int)
        if len(self.rates) != self.jumps.shape[0]:
            raise ValueError("one rate function per jump vector")
        self.dim = self.jumps.shape[1]
        self.shape = tuple(int(b - o) + 1 for b, o in zip(self.box, self.origin))
        self.n_states = int(np.prod(self.shape))

    def coords(self) -> np.ndarray:
        """(n_states, dim) integer coordinates in row-major order."""
        grids = np.meshgrid(*[np.arange(o, o + s) for o, s in zip(self.origin, self.shape)],
                            indexing="ij")
        return np.stack([g.ravel() for g in grids], axis=1)

    def index(self, m: np.ndarray) -> np.ndarray:
        return np.ravel_multi_index(tuple((m - self.origin).T), self.shape)

    def generator(self, V: float) -> sp.csr_matrix:
        """Sparse L with (L f)(m) = sum_i R_i(m) [f(m + nu_i) - f(m)].

        Jumps that would leave the box are dropped, which makes the boundary
        reflecting.  The box must therefore be large enough that the stationary
        mass there is negligible; `stationary` reports the boundary mass so this
        is checked rather than assumed.
        """
        m = self.coords()
        c = m / V
        src, dst, val = [], [], []
        diag = np.zeros(self.n_states)

        for nu, rate in zip(self.jumps, self.rates):
            R = V * np.asarray(rate(c), dtype=float)
            R = np.where(R > 0.0, R, 0.0)
            target = m + nu
            inside = np.all((target >= self.origin) & (target <= self.box), axis=1)
            take = inside & (R > 0.0)
            i = np.flatnonzero(take)
            src.append(i)
            dst.append(self.index(target[i]))
            val.append(R[i])
            diag[i] -= R[i]

        src = np.concatenate(src + [np.arange(self.n_states)])
        dst = np.concatenate(dst + [np.arange(self.n_states)])
        val = np.concatenate(val + [diag])
        return sp.csr_matrix((val, (src, dst)), shape=(self.n_states, self.n_states))

    def stationary(self, V: float) -> tuple[np.ndarray, float]:
        """Exact stationary law, plus the fraction of mass on the box boundary."""
        L = self.generator(V)
        A = L.T.tolil()
        A[0, :] = 1.0
        b = np.zeros(self.n_states)
        b[0] = 1.0
        pi = spla.spsolve(A.tocsc(), b)
        pi = np.maximum(pi, 0.0)
        pi = pi / pi.sum()

        m = self.coords()
        on_edge = np.any((m == self.origin) | (m == self.box), axis=1)
        return pi, float(pi[on_edge].sum())

    def mfpt(self, V: float, start: np.ndarray, target_mask: np.ndarray) -> float:
        """Exact mean hitting time of the target set, started from `start`."""
        L = self.generator(V).tolil()
        idx = np.flatnonzero(target_mask)
        for i in idx:
            L.rows[i] = [i]
            L.data[i] = [1.0]
        rhs = np.where(target_mask, 0.0, -1.0)
        h = spla.spsolve(L.tocsc(), rhs)
        return float(h[self.index(np.atleast_2d(start))][0])

    def target_ball(self, V: float, centre: np.ndarray, radius: float) -> np.ndarray:
        c = self.coords() / V
        return np.linalg.norm(c - np.asarray(centre, dtype=float), axis=1) <= radius

    def target_point(self, V: float, point_n: Sequence[int]) -> np.ndarray:
        mask = np.zeros(self.n_states, dtype=bool)
        mask[self.index(np.atleast_2d(np.asarray(point_n, dtype=int)))] = True
        return mask


def fit_barrier_and_prefactor(Vs: Sequence[float], log_T: Sequence[float],
                              with_power: bool = True):
    """Least squares fit of log T = V dI - alpha log V + beta.

    Returns (dI, alpha, beta, residual_rms).  `with_power=False` forces alpha=0,
    which is the reversible Eyring-Kramers expectation in the scaling used here.
    """
    Vs = np.asarray(Vs, dtype=float)
    log_T = np.asarray(log_T, dtype=float)
    cols = ([Vs, np.ones_like(Vs)] if not with_power
            else [Vs, -np.log(Vs), np.ones_like(Vs)])
    M = np.stack(cols, axis=1)
    sol, *_ = np.linalg.lstsq(M, log_T, rcond=None)
    pred = M @ sol
    rms = float(np.sqrt(np.mean((log_T - pred) ** 2)))
    if with_power:
        return float(sol[0]), float(sol[1]), float(sol[2]), rms
    return float(sol[0]), 0.0, float(sol[1]), rms
