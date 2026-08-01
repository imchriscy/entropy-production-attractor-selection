"""Amplitude from instantons alone: characteristics of H(c, grad I) = 0, no lattice.

What has to be predicted.  The lattice measures d = log pi(x_lo) - log pi(x_hi),
which at degeneracy is the amplitude difference phi_lo - phi_hi.  A number obtained
from the same lattice cannot check it.  This file computes it from nothing but the
rates, by integrating along the escape paths -- so if the two agree, the amplitude
is understood rather than merely observed.

The obstacle in a real network.  On the gauge family the quasipotential was known in
closed form, so the instanton velocity b(c) = grad_p H(c, grad I) was a field one
could evaluate anywhere and integrate (`vanvleck.py`).  Here I is unknown, and the
amplitude's integrand needs grad I *and* Hess I along the path.  Both come from the
characteristic ODEs of the Hamilton-Jacobi equation, which carry momentum as a
dynamical variable:

    c' = grad_p H,    p' = -grad_c H,        p(t) = grad I(c(t)).

Hess I comes from the *linearised* flow rather than from its own Riccati equation.
Writing a 4-by-2 matrix [X; Y] for a basis of the tangent space to the Lagrangian
manifold and propagating it by the linearised symplectic flow,

    X' = H_pc X + H_pp Y,        Y' = -H_cc X - H_cp Y,        Hess I = Y X^{-1},

replaces a quadratically nonlinear ODE that can blow up in finite time by a linear
one that cannot.  It also hands over the caustics for free: Hess I diverges exactly
where det X = 0, and det X is now a tracked quantity rather than an inference.

Where to start.  Both instantons are integrated *backwards from the saddle*, where
the initial direction is unique and no shooting is needed.  At (S, 0) the linearised
flow is block triangular with spectrum {mu_u, mu_s} from the drift Jacobian B and
{-mu_u, -mu_s} from -B^T; the escape path arrives along the eigendirection of
-mu_u, which is the only stable direction carrying p != 0.  Integrating forwards
from a well instead would mean shooting a one-parameter family into the saddle.

Starting at the saddle also makes the answer well posed.  phi is defined up to an
additive constant in each basin, and those constants are tied together by the
behaviour at the saddle.  Both instantons leave from the *same* invariant Lagrangian
subspace at (S, 0) -- it is a linear subspace, so it contains both signs of the
escape direction -- and the arbitrary normalisation of [X; Y] cancels in the
difference of the two integrals.

Convergence at both ends.  The integrand is

    dphi/dt = -Tr H_pc - (1/2) Tr(H_pp Hess I),

and at any fixed point the Riccati identity Z B + B^T Z + Z Q Z = 0 gives
Tr(Q Z) = -2 Tr B, so the integrand vanishes there.  Each integral therefore
converges even though each path takes infinite time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov


class JumpHamiltonian:
    """H(c, p) = sum_r w_r(c) (e^{nu_r . p} - 1), with derivatives by differences.

    Rate derivatives are taken numerically on purpose: the same code then serves the
    gauge family (whose answer is already known and verified) and the toggle switch,
    so the machinery can be calibrated before it is believed.  Analytic derivatives
    for each model would double the surface for an unnoticed slip and remove that
    check.
    """

    def __init__(self, jumps, rates: Sequence[Callable],
                 h1: float = 1e-06, h2: float = 0.0001):
        self.jumps = np.asarray(jumps, dtype=float)
        self.rates = rates
        self.dim = self.jumps.shape[1]
        self.n_r = self.jumps.shape[0]
        self.h1 = h1
        self.h2 = h2

    def w(self, c) -> np.ndarray:
        c = np.atleast_2d(np.asarray(c, float))
        return np.stack([np.asarray(r(c), float) for r in self.rates], axis=0)

    def dw(self, c) -> np.ndarray:
        """(n_r, n, dim) first derivatives of the rates."""
        c = np.atleast_2d(np.asarray(c, float))
        out = np.zeros((self.n_r, c.shape[0], self.dim))
        for k in range(self.dim):
            cp, cm = c.copy(), c.copy()
            cp[:, k] += self.h1
            cm[:, k] -= self.h1
            out[:, :, k] = (self.w(cp) - self.w(cm)) / (2 * self.h1)
        return out

    def d2w(self, c) -> np.ndarray:
        """(n_r, n, dim, dim) second derivatives of the rates."""
        c = np.atleast_2d(np.asarray(c, float))
        h = self.h2
        n = c.shape[0]
        out = np.zeros((self.n_r, n, self.dim, self.dim))
        w0 = self.w(c)
        for i in range(self.dim):
            cp, cm = c.copy(), c.copy()
            cp[:, i] += h
            cm[:, i] -= h
            out[:, :, i, i] = (self.w(cp) - 2 * w0 + self.w(cm)) / h ** 2
            for j in range(i + 1, self.dim):
                cpp, cpm, cmp_, cmm = (c.copy() for _ in range(4))
                cpp[:, i] += h; cpp[:, j] += h
                cpm[:, i] += h; cpm[:, j] -= h
                cmp_[:, i] -= h; cmp_[:, j] += h
                cmm[:, i] -= h; cmm[:, j] -= h
                mix = (self.w(cpp) - self.w(cpm) - self.w(cmp_) + self.w(cmm)) / (4 * h ** 2)
                out[:, :, i, j] = mix
                out[:, :, j, i] = mix
        return out

    def _tilt(self, c, p):
        """e^{nu_r . p} at a single (c, p), shape (n_r,)."""
        return np.exp(self.jumps @ np.asarray(p, float))

    def H(self, c, p) -> float:
        """The Hamiltonian itself.  Must stay at zero along an instanton."""
        return float(self.w(c)[:, 0] @ (self._tilt(c, p) - 1.0))

    def b(self, c, p) -> np.ndarray:
        """grad_p H, the instanton velocity."""
        w = self.w(c)[:, 0]
        return (w * self._tilt(c, p)) @ self.jumps

    def Q(self, c, p) -> np.ndarray:
        """grad_p^2 H, the exponentially tilted jump covariance."""
        t = w = self.w(c)[:, 0] * self._tilt(c, p)
        return np.einsum("r,ri,rj->ij", t, self.jumps, self.jumps)

    def H_c(self, c, p) -> np.ndarray:
        dw = self.dw(c)[:, 0, :]
        return (self._tilt(c, p) - 1.0) @ dw

    def H_pc(self, c, p) -> np.ndarray:
        """d^2 H / dp_i dc_j."""
        dw = self.dw(c)[:, 0, :]
        return np.einsum("r,ri,rj->ij", self._tilt(c, p), self.jumps, dw)

    def H_cc(self, c, p) -> np.ndarray:
        d2 = self.d2w(c)[:, 0, :, :]
        return np.einsum("r,rij->ij", self._tilt(c, p) - 1.0, d2)

    def drift(self, c) -> np.ndarray:
        return self.b(c, np.zeros(self.dim))

    def jac_drift(self, c) -> np.ndarray:
        return self.H_pc(c, np.zeros(self.dim))

    def Q0(self, c) -> np.ndarray:
        return self.Q(c, np.zeros(self.dim))


def lagrangian_subspace(B: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """4-by-2 basis [X; Y] of the invariant subspace of J with spectrum -spec(B).

    J = [[B, Q], [0, -B^T]] is the linearised Hamiltonian flow at a fixed point,
    where H_cc = 0 because every tilt e^{nu.p} equals one at p = 0.  Its eigenvalues
    are spec(B) (on p = 0, the deterministic directions) together with -spec(B) (with
    p != 0).  The quasipotential's Lagrangian manifold is tangent to the *latter*
    subspace, at wells and at saddles alike: on it the flow b = grad_p H has spectrum
    -spec(B), which is what escape paths must have -- outgoing at a well, and
    incoming to the saddle along -mu_u.

    Selecting by spectrum rather than by solving the algebraic Riccati equation
    avoids having to choose among its several roots, which differ precisely by which
    invariant subspace they encode.
    """
    d = B.shape[0]
    J = np.block([[B, Q], [np.zeros((d, d)), -B.T]])
    ev, evec = np.linalg.eig(J)
    want = -np.linalg.eigvals(B)
    picked, used = [], set()
    for target in want:
        best, best_i = np.inf, None
        for i in range(len(ev)):
            if i in used:
                continue
            gap = abs(ev[i] - target)
            if gap < best:
                best, best_i = gap, i
        if best > 1e-06 * max(1.0, abs(target)):
            raise ValueError(f"no eigenvalue near {target}: closest gap {best:.2e}")
        used.add(best_i)
        picked.append(best_i)
    W = evec[:, picked]
    if np.max(np.abs(W.imag)) > 1e-09 * np.max(np.abs(W)):
        W = np.stack([W[:, 0].real, W[:, 0].imag], axis=1)
    else:
        W = W.real
    return W


def hessian_at_fixed_point(ham: JumpHamiltonian, x) -> np.ndarray:
    """Hess I at a fixed point, from the invariant subspace."""
    B = ham.jac_drift(x)
    W = lagrangian_subspace(B, ham.Q0(x))
    d = len(np.asarray(x, float))
    X, Y = W[:d], W[d:]
    Z = Y @ np.linalg.inv(X)
    return 0.5 * (Z + Z.T)


def covariance_at_well(ham: JumpHamiltonian, x) -> np.ndarray:
    """Linear-noise covariance, as an independent check on `hessian_at_fixed_point`."""
    B = ham.jac_drift(x)
    return solve_continuous_lyapunov(B, -ham.Q0(x))


@dataclass
class Leg:
    """One instanton, integrated backwards from the saddle to a well."""

    reached: bool
    endpoint: np.ndarray
    d_phi: float
    d_phi_vanvleck: float
    s_end: float
    min_det_X: float
    det_X_sign_changes: int
    caustic_s: list
    path: np.ndarray
    min_dist: float = np.inf
    max_p: float = 0.0
    max_H: float = 0.0


def trace_backwards(ham: JumpHamiltonian, saddle, sign: int, wells,
                    eps: float = 0.001, s_max: float = 120.0,
                    rtol: float = 1e-11, atol: float = 1e-13,
                    stop_tol: float = 0.002, n_out: int = 3000,
                    p_max: float = 50.0) -> Leg:
    """Integrate the characteristics backwards from the saddle in direction `sign`.

    Why the starting offset `eps` is not simply taken tiny.  Backwards from the
    saddle the phase-space flow has *two* expanding directions: the escape path
    itself, at rate mu_u, and the deterministic sheet p = 0, at rate |mu_s|.  On the
    gauge family those rates are 0.36 and 1.0, so any error transverse to the
    Lagrangian manifold outgrows the trajectory as e^{0.64 s}.  The trajectory then
    falls onto p = 0 and follows the deterministic flow backwards, away from the
    well, and never arrives -- which is exactly what happened at eps = 1e-7, where
    both legs failed to reach a well and the predicted amplitude came out at +0.377
    against a true value of zero.

    Projecting onto H = 0 does not help, because the runaway direction lies inside
    that surface: H(c, 0) vanishes identically.

    So the offset is a genuine trade-off.  Large eps starts off the manifold by the
    linearisation error, O(eps^2); small eps needs a longer flight from the saddle,
    at ln(1/eps)/mu_u, over which the transverse error is amplified.  The honest
    procedure is to scan eps and look for the plateau where neither error dominates;
    `amplitude_vs_eps` does that, and reports the plateau width so the reader can see
    whether one exists.
    """
    d = ham.dim
    saddle = np.asarray(saddle, float)
    B = ham.jac_drift(saddle)
    Q0 = ham.Q0(saddle)
    W0 = lagrangian_subspace(B, Q0)
    X0, Y0 = W0[:d].copy(), W0[d:].copy()

    # The escape direction: the eigenvector of -mu_u, the only stable direction of
    # the backward flow that carries p != 0.
    ev, evec = np.linalg.eig(np.block([[B, Q0], [np.zeros((d, d)), -B.T]]))
    mu_u = float(np.max(np.linalg.eigvals(B).real))
    k = int(np.argmin(np.abs(ev - -mu_u)))
    v = evec[:, k].real
    v = v / np.linalg.norm(v)

    c0 = saddle + sign * eps * v[:d]
    p0 = sign * eps * v[d:]

    def rhs(s, y):
        c, p = y[:d], y[d:2 * d]
        X = y[2 * d:2 * d + d * d].reshape(d, d)
        Y = y[2 * d + d * d:2 * d + 2 * d * d].reshape(d, d)
        Hpc = ham.H_pc(c, p)
        Q = ham.Q(c, p)
        Hcc = ham.H_cc(c, p)
        try:
            Z = Y @ np.linalg.inv(X)
        except np.linalg.LinAlgError:
            Z = Y @ np.linalg.pinv(X)
        dc = -ham.b(c, p)
        dp = +ham.H_c(c, p)
        dX = -(Hpc @ X + Q @ Y)
        dY = +(Hcc @ X + Hpc.T @ Y)
        dphi = +(np.trace(Hpc) + 0.5 * np.trace(Q @ Z))
        dtr = -np.trace(Hpc)
        return np.concatenate([dc, dp, dX.ravel(), dY.ravel(), [dphi], [dtr]])

    wells = [np.asarray(w, float) for w in wells]

    def hit(s, y):
        return min(np.linalg.norm(y[:d] - w) for w in wells) - stop_tol

    hit.terminal = True
    hit.direction = -1

    def runaway(s, y):
        """Trip when the momentum blows up: the sign that the manifold was lost."""
        return np.linalg.norm(y[d:2 * d]) - p_max

    runaway.terminal = True
    runaway.direction = 1

    y0 = np.concatenate([c0, p0, X0.ravel(), Y0.ravel(), [0.0], [0.0]])
    sol = solve_ivp(rhs, (0.0, s_max), y0, method="DOP853", rtol=rtol, atol=atol,
                    events=(hit, runaway), dense_output=True,
                    t_eval=np.linspace(0.0, s_max, n_out))

    ys = sol.y
    ss = sol.t
    dists = np.min([np.linalg.norm(ys[:d].T - w, axis=1) for w in wells], axis=0)

    if not (sol.t_events and len(sol.t_events[0]) > 0):
        cut = int(np.argmin(dists)) + 1
        ys, ss, dists = ys[:, :cut], ss[:cut], dists[:cut]

    detX = np.array([np.linalg.det(ys[2 * d:2 * d + d * d, i].reshape(d, d))
                     for i in range(ys.shape[1])])
    sign_changes = int(np.sum(np.sign(detX[:-1]) * np.sign(detX[1:]) < 0))
    caustic_s = [float(ss[i + 1]) for i in range(len(detX) - 1)
                 if np.sign(detX[i]) * np.sign(detX[i + 1]) < 0]

    # phi accumulated from the saddle to the endpoint; the reported quantity is the
    # saddle-minus-well difference, so the sign is flipped.
    phi_well_minus_saddle = float(ys[-2, -1])
    d_phi = -phi_well_minus_saddle

    # The same difference read off the Van Vleck determinant instead of the
    # integral, as an internal consistency check.
    ln_ratio = float(np.log(abs(detX[-1]) / abs(detX[0])))
    int_tr = float(ys[-1, -1])
    d_phi_vv = -(-0.5 * ln_ratio - 0.5 * int_tr)

    reached = bool(dists[-1] <= stop_tol * 1.02)
    step = max(1, ys.shape[1] // 40)
    H_vals = np.array([ham.H(ys[:d, i], ys[d:2 * d, i])
                       for i in range(0, ys.shape[1], step)])
    return Leg(reached=reached, endpoint=ys[:d, -1].copy(), d_phi=d_phi,
               d_phi_vanvleck=d_phi_vv, s_end=float(ss[-1]),
               min_det_X=float(np.min(np.abs(detX))),
               det_X_sign_changes=sign_changes, caustic_s=caustic_s,
               path=ys[:d, :].T.copy(), min_dist=float(dists[-1]),
               max_p=float(np.max(np.linalg.norm(ys[d:2 * d].T, axis=1))),
               max_H=float(np.max(np.abs(H_vals))) if len(H_vals) else 0.0)


def predict_amplitude(ham: JumpHamiltonian, lo, saddle, hi, **kw):
    """phi_lo - phi_hi = (phi_S - phi_hi) - (phi_S - phi_lo), by two backward legs."""
    legs = {}
    for sign in (1, -1):
        leg = trace_backwards(ham, saddle, sign, [lo, hi], **kw)
        which = ("lo" if np.linalg.norm(leg.endpoint - np.asarray(lo, float))
                 < np.linalg.norm(leg.endpoint - np.asarray(hi, float)) else "hi")
        if which in legs:
            raise ValueError("both backward legs landed at the same well")
        legs[which] = leg
    if set(legs) != {"lo", "hi"}:
        raise ValueError(f"legs reached {set(legs)}")
    return legs["hi"].d_phi - legs["lo"].d_phi, legs


def amplitude_vs_eps(ham: JumpHamiltonian, lo, saddle, hi,
                     epss=(0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 3e-05), **kw):
    """Scan the starting offset and report the plateau, if there is one.

    A plateau is what makes the prediction believable: the two error sources move in
    opposite directions with eps, so agreement over a range of eps cannot be
    manufactured by tuning.  Absence of a plateau is reported rather than hidden.
    """
    rows = []
    for eps in epss:
        try:
            pred, legs = predict_amplitude(ham, lo, saddle, hi, eps=eps, **kw)
            rows.append({
                "eps": eps, "pred": pred,
                "vv": legs["hi"].d_phi_vanvleck - legs["lo"].d_phi_vanvleck,
                "reached": (legs["lo"].reached, legs["hi"].reached),
                "min_dist": (legs["lo"].min_dist, legs["hi"].min_dist),
                "s_end": (legs["lo"].s_end, legs["hi"].s_end),
                "caustics": (legs["lo"].det_X_sign_changes,
                             legs["hi"].det_X_sign_changes),
                "legs": legs,
            })
        except Exception as exc:
            rows.append({"eps": eps, "error": str(exc)})
    good = [r for r in rows if "pred" in r and all(r["reached"])]
    if len(good) >= 3:
        preds = np.array([r["pred"] for r in good])
        best, width = None, np.inf
        for i in range(len(preds) - 2):
            w = float(np.ptp(preds[i:i + 3]))
            if w < width:
                width, best = w, float(np.mean(preds[i:i + 3]))
        return rows, best, width
    return rows, None, None
