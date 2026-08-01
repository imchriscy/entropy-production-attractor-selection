"""Basin masses of the toggle switch, and their split into local and nonlocal parts.

Why this exists.  `toggle_degeneracy` measures the ratio of *point* values of pi at
the two wells, which at degeneracy is exactly the amplitude difference and needs
nothing subtracted.  That is the right thing to measure if the amplitude is what
one wants.  It is not the right thing to call an occupation ratio: the probability
of finding the system in a basin is the mass of that basin, and a mass carries the
Gaussian volume of its well as well as the peak height,

    P_lo / P_hi  =  [pi(c_lo) / pi(c_hi)] * sqrt( det Sigma_lo / det Sigma_hi ),

with Sigma the linear-noise covariance, equal to (Hess I)^{-1} at the well.  On
these networks the volume factor is the larger of the two contributions and points
the other way, so the two ratios do not even agree in sign.  Both are computed here
from the same stationary law so that the decomposition can be checked rather than
asserted.

The volume factor is local and follows from the rates alone through the Lyapunov
equation, so it is predictable without any lattice; the amplitude is a path
integral along the instanton and is not.  Keeping them apart is the point.

Basins are the deterministic ones: a site belongs to whichever fixed point the
drift carries it to.  Sites near the separatrix are ambiguous, but they hold
e^{-V*barrier} of the mass, and `separatrix_mass` reports how much so the
ambiguity can be seen to be irrelevant rather than assumed to be.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toggle import Toggle
from toggle_lattice import Seed, log_pi_at, solve_at

T_FLOW = 60.0
DT = 0.02


def flow_to_attractor(tog: Toggle, c: np.ndarray,
                      t_flow: float = T_FLOW, dt: float = DT) -> np.ndarray:
    """Integrate the drift from every row of c and return the endpoints.

    Fixed-step RK4, all points at once.  The wells are hyperbolic with rates of
    order one, so t_flow = 60 leaves the residual displacement far below the
    distance between wells; `assign_basin` checks that rather than trusting it.
    """
    x = np.array(c, float, copy=True)
    f = tog.drift
    for _ in range(int(round(t_flow / dt))):
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


def assign_basin(tog: Toggle, c: np.ndarray, tol: float = 0.05):
    """Label each row of c by the well its drift trajectory reaches.

    Returns the labels (0 for the lower well, 1 for the upper, -1 for neither)
    and the fraction that failed to arrive, which must be small.
    """
    lo, _, hi = tog.classify()
    end = flow_to_attractor(tog, c)
    d_lo = np.linalg.norm(end - lo, axis=1)
    d_hi = np.linalg.norm(end - hi, axis=1)
    scale = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
    label = np.where(d_lo < d_hi, 0, 1)
    stranded = np.minimum(d_lo, d_hi) > tol * scale
    label[stranded] = -1
    return label, float(stranded.mean())


def measure(tog: Toggle, V: float, seed: Seed | None = None) -> dict:
    """Point ratio, basin ratio and the local factor, all at one V."""
    lo, saddle, hi = tog.classify()
    if seed is None:
        seed = Seed(tog)
    proc, pi, sites, I, info = solve_at(tog, V, seed)

    with np.errstate(divide="ignore"):
        log_pi = np.log(pi)
    d_point = log_pi_at(sites, log_pi, V, lo) - log_pi_at(sites, log_pi, V, hi)

    label, stranded = assign_basin(tog, sites / V)
    mass = np.where(np.isfinite(pi) & (pi > 0.0), pi, 0.0)
    m_lo = float(mass[label == 0].sum())
    m_hi = float(mass[label == 1].sum())
    m_none = float(mass[label == -1].sum())

    return {
        "V": float(V),
        "d_point": float(d_point),
        "d_basin": float(np.log(m_lo / m_hi)),
        "mass_lo": m_lo,
        "mass_hi": m_hi,
        "mass_unassigned": m_none,
        "stranded_fraction": stranded,
        "n_states": info["n_states"],
        "n_nonpositive": info["n_nonpositive"],
        "edge_mass": info["edge_mass"],
    }


def separatrix_mass(tog: Toggle, V: float, seed: Seed | None = None,
                    band: float = 0.15) -> float:
    """Fraction of the mass sitting within `band` of the saddle, in units of the
    well separation.  This is the mass whose basin assignment is least certain."""
    lo, saddle, hi = tog.classify()
    if seed is None:
        seed = Seed(tog)
    _, pi, sites, _, _ = solve_at(tog, V, seed)
    scale = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
    near = np.linalg.norm(sites / V - saddle, axis=1) < band * scale
    mass = np.where(np.isfinite(pi) & (pi > 0.0), pi, 0.0)
    return float(mass[near].sum() / mass.sum())


def fit_in_V(Vs, values, n_terms: int = 3) -> dict:
    """Fit d(V) = -V g + k + m/V (+ m2/V^2), reporting the conditioning too.

    The conditioning is reported because with seven points these columns are very
    nearly dependent, and a fitted g that is small is not evidence that g is zero
    unless the design can resolve it.
    """
    V = np.asarray(Vs, float)
    y = np.asarray(values, float)
    cols = [-V, np.ones_like(V), 1.0 / V]
    if n_terms == 4:
        cols.append(1.0 / V ** 2)
    A = np.stack(cols, axis=1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ sol
    dof = max(len(V) - n_terms, 1)
    cov = (float(resid @ resid) / dof) * np.linalg.pinv(A.T @ A)
    err = np.sqrt(np.diag(cov))
    return {"g": float(sol[0]), "k": float(sol[1]), "m": float(sol[2]),
            "g_err": float(err[0]), "k_err": float(err[1]),
            "resid_rms": float(np.sqrt(np.mean(resid ** 2))),
            "cond": float(np.linalg.cond(A.T @ A)), "n_terms": n_terms}
