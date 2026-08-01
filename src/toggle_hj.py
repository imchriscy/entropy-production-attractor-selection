"""Solve H(c, grad I) = 0 spectrally, then integrate the amplitude along its instantons.

The point of this file is independence.  The lattice already measured
phi_lo - phi_hi = -0.024 at the Maxwell point, and the transport law was verified
against the same lattice data (`toggle_field`).  Neither shows that the amplitude can
be *predicted*.  This does, using nothing but the reaction rates and local data at
the fixed points.

Why not the characteristics.  Predicting from the rates by integrating the
Hamilton-Jacobi characteristics backwards from the saddle fails structurally, not for
want of care: backwards from a saddle the phase-space flow expands along the escape
path at mu_u and along the deterministic sheet p = 0 at |mu_s|, and when |mu_s| > mu_u
any error transverse to the Lagrangian manifold outgrows the trajectory itself.  The
predicted amplitude then wanders over several units as the launch offset is varied,
with no plateau, and projecting onto H = 0 does not help because the runaway direction
lies inside that surface.

What is done instead.  Solve the stationary Hamilton-Jacobi equation for I directly, as
a polynomial, by least squares over collocation points in one basin at a time:

    minimise  sum_k H(c_k, grad I(c_k))^2
    subject to  I(x*) = 0,   grad I(x*) = 0,   Hess I(x*) = Z(x*),

where Z(x*) comes from the invariant Lagrangian subspace of the linearised Hamiltonian
flow -- purely local, and checked against the Lyapunov covariance to 1e-16.  The three
constraints are what select the nontrivial branch: H(c, 0) = 0 identically, so without
them the optimiser would return I = const.

Once I is a field, b(c) = grad_p H(c, grad I) is a field too, and the instanton is a
*two-dimensional* flow with no transverse directions and nothing to run away into.  It
integrates as easily as it did on the gauge family, where the same scheme reproduced the
lattice to three decimals.

Why one basin at a time.  In a non-gradient system the two branches I_lo and I_hi are
different functions that happen to agree at the saddle when the wells are degenerate.
A single polynomial over both basins would smooth across whatever mismatch exists on
the separatrix, and the smoothing would land precisely on the instantons.

Predictions that can be checked without ever using phi:  the barrier I(saddle) of each
branch, their equality at the Maxwell point, and Hess I at the saddle.  All three are
compared against the lattice.  Only then is the amplitude quoted.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))

from instanton import JumpHamiltonian, hessian_at_fixed_point
from toggle import JUMPS_2D, Toggle

RESULTS = Path(__file__).resolve().parent.parent / "results"


def powers(degree: int):
    """Monomial exponents up to `degree`, excluding the constant (fixed by I(x*) = 0)."""
    return [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)
            if (i, j) != (0, 0)]


class PowerWarp:
    """Build the basis in z = (c_0, c_1^q) rather than in c, or the same on axis 0.

    A monomial basis can only converge inside the domain of analyticity of what it is
    asked to represent, and for a Hill function a_1/(1 + y^beta) with beta not an
    integer that domain stops at y = 0.  With beta = 3/2 and a well at y = 0.154 the
    collocation region reaches seven times past the branch point, and no amount of
    degree helps: the second network's amplitude came out 13.9 percent off with a
    spread over degrees of the same size.  Setting q = 1/2 turns y^{3/2} into a cube
    and the nearest singularity of a_1/(1 + v^3) is then 0.87 away instead of 0.154.

    The map is diagonal, z_k = g_k(c_k), so the chain rule needs only the two
    derivatives of each component and the Hessian keeps one extra diagonal term.
    """

    def __init__(self, q: float, axis: int = 1):
        if q <= 0.0:
            raise ValueError(f"q must be positive, got {q}")
        self.q = float(q)
        self.axis = int(axis)

    def z(self, c):
        c = np.atleast_2d(np.asarray(c, float))
        out = c.copy()
        out[:, self.axis] = c[:, self.axis] ** self.q
        return out

    def dz(self, c):
        c = np.atleast_2d(np.asarray(c, float))
        out = np.ones_like(c)
        out[:, self.axis] = self.q * c[:, self.axis] ** (self.q - 1.0)
        return out

    def d2z(self, c):
        c = np.atleast_2d(np.asarray(c, float))
        out = np.zeros_like(c)
        out[:, self.axis] = (self.q * (self.q - 1.0)
                             * c[:, self.axis] ** (self.q - 2.0))
        return out


class PolyField:
    """I(c) = sum coef_k s0^i s1^j with s = (z(c) - z(centre)) / scale.

    Centring on the well matters because the constraints there then fix the low-order
    coefficients directly (I(x*) = 0 removes the constant, grad I(x*) = 0 the linear
    terms, Hess I the quadratic ones).  Scaling matters at high degree: with raw
    coordinates of order 2 the monomials up to degree 9 span five orders of magnitude
    and the normal equations lose most of their digits, which showed up as barriers
    wandering by ten percent between consecutive degrees.

    `warp` optionally changes the variable the monomials are built in; with the
    default of None, z is the identity and every path below is the arithmetic that
    was there before.
    """

    def __init__(self, degree: int, centre, scale=1.0, warp=None):
        self.P = powers(degree)
        self.centre = np.asarray(centre, float)
        self.scale = float(scale)
        self.warp = warp
        self.n = len(self.P)
        self._centre_z = (self.centre if warp is None
                          else warp.z(self.centre[None, :])[0])

    def _u(self, c):
        c = np.atleast_2d(np.asarray(c, float))
        z = c if self.warp is None else self.warp.z(c)
        return (z - self._centre_z) / self.scale

    def value(self, coef, c):
        u = self._u(c)
        return sum(coef[k] * u[:, 0] ** i * u[:, 1] ** j
                   for k, (i, j) in enumerate(self.P))

    def _du(self, coef, u):
        """Gradient with respect to u, before the chain rule."""
        g = np.zeros_like(u)
        for k, (i, j) in enumerate(self.P):
            if i > 0:
                g[:, 0] += coef[k] * i * u[:, 0] ** (i - 1) * u[:, 1] ** j
            if j > 0:
                g[:, 1] += coef[k] * j * u[:, 0] ** i * u[:, 1] ** (j - 1)
        return g

    def grad(self, coef, c):
        cc = np.atleast_2d(np.asarray(c, float))
        g = self._du(coef, self._u(cc)) / self.scale
        return g if self.warp is None else g * self.warp.dz(cc)

    def hess(self, coef, c):
        cc = np.atleast_2d(np.asarray(c, float))
        u = self._u(cc)
        n = u.shape[0]
        H = np.zeros((n, 2, 2))
        for k, (i, j) in enumerate(self.P):
            if i > 1:
                H[:, 0, 0] += coef[k] * i * (i - 1) * u[:, 0] ** (i - 2) * u[:, 1] ** j
            if j > 1:
                H[:, 1, 1] += coef[k] * j * (j - 1) * u[:, 0] ** i * u[:, 1] ** (j - 2)
            if i > 0 and j > 0:
                m = coef[k] * i * j * u[:, 0] ** (i - 1) * u[:, 1] ** (j - 1)
                H[:, 0, 1] += m
                H[:, 1, 0] += m
        if self.warp is None:
            return H / self.scale ** 2
        d1, d2 = self.warp.dz(cc), self.warp.d2z(cc)
        H = H * (d1[:, :, None] * d1[:, None, :]) / self.scale ** 2
        gu = self._du(coef, u) / self.scale
        H[:, 0, 0] += d2[:, 0] * gu[:, 0]
        H[:, 1, 1] += d2[:, 1] * gu[:, 1]
        return H


def basin_labels(tog: Toggle, pts: np.ndarray, wells,
                 t_max: float = 200.0, tol: float = 0.02) -> np.ndarray:
    """Which well each point flows to, all points at once.

    Written as one vectorised flow rather than one integration per point: the naive
    version costs an ODE solve per grid node and is redone for every polynomial degree,
    which dominated the runtime of the whole convergence study.  Here the entire grid is
    advanced together by a fixed-step integrator and points are retired as they arrive.
    Coarse accuracy is fine -- the question is only which side of a separatrix a point
    lies on, and points that land near it are dropped anyway.
    """
    wells = [np.asarray(w, float) for w in wells]
    y = np.array(pts, dtype=float)
    label = np.full(len(y), -1, dtype=int)
    live = np.ones(len(y), dtype=bool)
    dt = 0.02
    steps = int(t_max / dt)
    for _ in range(steps):
        if not live.any():
            break
        z = y[live]
        k1 = tog.drift(z)
        k2 = tog.drift(z + 0.5 * dt * k1)
        z = z + dt * k2
        z = np.clip(z, 0.0, None)
        y[live] = z
        for k, w in enumerate(wells):
            hit = live & (np.linalg.norm(y - w, axis=1) < tol)
            label[hit] = k
            live &= ~hit
    return label


_COLLOC_CACHE: dict = {}


def collocation_points(tog: Toggle, well, saddle, other, n: int = 26,
                       pad: float = 0.1, own_basin_only: bool = True):
    """Grid points in the basin of `well`, spanning it up to the saddle."""
    key = (tog.a1, tog.a2, tog.beta, tog.gamma,
           tuple(np.asarray(well, float)), n, pad, own_basin_only)
    if key in _COLLOC_CACHE:
        return _COLLOC_CACHE[key]
    lo = np.minimum.reduce([well, saddle, other]) - pad
    hi = np.maximum.reduce([well, saddle, other]) + pad
    lo = np.maximum(lo, 0.02)
    gx = np.linspace(lo[0], hi[0], n)
    gy = np.linspace(lo[1], hi[1], n)
    pts = np.stack(np.meshgrid(gx, gy, indexing="ij"), axis=-1).reshape(-1, 2)
    if own_basin_only:
        lab = basin_labels(tog, pts, [well, other])
        pts = pts[lab == 0]
    _COLLOC_CACHE[key] = pts
    return pts


def fit_poly_to_values(field: PolyField, pts: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Linear least squares of the polynomial to given values of I.

    Used only to produce a starting point.  It matters more than it sounds: started from
    the local quadratic at the well, the nonlinear solve for H(c, grad I) = 0 settles into
    a poor stationary point -- one whose Hamilton-Jacobi residual is actually *larger*
    than that of a polynomial obtained by plain interpolation of the lattice quasipotential,
    which no optimiser should allow.  Handing it that interpolant as x0 fixes it.
    """
    u = field._u(pts)
    A = np.stack([u[:, 0] ** i * u[:, 1] ** j for i, j in field.P], axis=1)
    coef, *_ = np.linalg.lstsq(A, np.asarray(vals, float), rcond=None)
    return coef


def solve_hj_branch(tog: Toggle, well, saddle, other, degree: int = 7,
                    n_grid: int = 26, w_local: float = 3000.0,
                    pin_saddle: bool = False, x0=None, pts=None,
                    verbose: bool = False):
    """Least-squares polynomial solution of H(c, grad I) = 0 in one basin.

    `pin_saddle` adds grad I(S) = 0 and Hess I(S) = Z(S) as constraints.  Both are local
    data at the saddle, computable from the rates alone by the same invariant-subspace
    construction used at the wells, so nothing external is imported.  It is needed
    because a polynomial fitted with equal weight over a whole basin is least accurate
    exactly where the instanton terminates: without it the saddle Hessian came out 20 to
    40 percent wrong and the upper branch's escape path left the fitted region every
    time.  The barrier I(S) remains a genuine prediction -- it is a path integral along
    the instanton, not local data -- and is what gets compared with the lattice.
    """
    ham = JumpHamiltonian(JUMPS_2D, tog.rate_list())
    Z_star = hessian_at_fixed_point(ham, well)
    Z_saddle = hessian_at_fixed_point(ham, saddle)
    if pts is None:
        pts = collocation_points(tog, well, saddle, other, n=n_grid)
    scale = float(np.linalg.norm(np.asarray(saddle, float) - np.asarray(well, float)))
    field = PolyField(degree, well, scale=scale)
    rates = tog.rate_list()
    jumps = np.asarray(JUMPS_2D, float)
    w_pts = np.stack([np.asarray(r(pts), float) for r in rates], axis=0)
    well = np.asarray(well, float)
    saddle = np.asarray(saddle, float)

    def upper(Z):
        return np.array([Z[0, 0], Z[0, 1], Z[1, 1]])

    def residuals(coef):
        g = field.grad(coef, pts)
        # The clip is a guard against a wild intermediate iterate overflowing the
        # exponential, which would hand the optimiser inf instead of a large
        # residual.  At the solution the exponent is of order one.
        H = np.einsum("rn,rn->n", w_pts,
                      np.exp(np.clip(g @ jumps.T, -60.0, 60.0)).T - 1.0)
        loc = [field.grad(coef, well[None, :])[0],
               upper(field.hess(coef, well[None, :])[0]) - upper(Z_star)]
        if pin_saddle:
            loc += [field.grad(coef, saddle[None, :])[0],
                    upper(field.hess(coef, saddle[None, :])[0]) - upper(Z_saddle)]
        return np.concatenate([H / np.sqrt(len(pts)), w_local * np.concatenate(loc)])

    if x0 is None:
        x0 = np.zeros(field.n)
        for k, (i, j) in enumerate(field.P):
            if (i, j) == (2, 0):
                x0[k] = 0.5 * Z_star[0, 0] * scale ** 2
            elif (i, j) == (1, 1):
                x0[k] = Z_star[0, 1] * scale ** 2
            elif (i, j) == (0, 2):
                x0[k] = 0.5 * Z_star[1, 1] * scale ** 2
    sol = least_squares(residuals, np.asarray(x0, float), method="lm",
                        xtol=1e-14, ftol=1e-14, max_nfev=200 * (field.n + 1))
    g = field.grad(sol.x, pts)
    H = np.einsum("rn,rn->n", w_pts, np.exp(np.clip(g @ jumps.T, -60.0, 60.0)).T - 1.0)
    rate_scale = float(np.median(w_pts.sum(axis=0)))
    info = {"n_points": int(len(pts)), "degree": degree,
            "hj_rms": float(np.sqrt(np.mean(H ** 2))),
            "hj_rms_relative": float(np.sqrt(np.mean(H ** 2)) / rate_scale),
            "grad_at_well": float(np.linalg.norm(field.grad(sol.x, well[None, :])[0])),
            "hess_err_at_well": float(np.abs(field.hess(sol.x, well[None, :])[0]
                                             - Z_star).max()),
            "hess_err_at_saddle": float(np.abs(field.hess(sol.x, saddle[None, :])[0]
                                               - Z_saddle).max()),
            "pin_saddle": pin_saddle, "nfev": int(sol.nfev)}
    if verbose:
        print(f"    degree {degree}, {info['n_points']} points, HJ rms {info['hj_rms']:.2e}"
              f" (relative {info['hj_rms_relative']:.2e}), Hess err at well "
              f"{info['hess_err_at_well']:.1e}, at saddle "
              f"{info['hess_err_at_saddle']:.1e}")
    return field, sol.x, info


def instanton_leg(tog: Toggle, field: PolyField, coef, saddle, well,
                  eps: float = 0.0001, t_max: float = 150.0,
                  wall_limit: float = 25.0):
    """Integrate -b from the saddle to the well, accumulating phi(S) - phi(well).

    Two dimensional, because grad I is now a field.  There is no momentum to drift and
    no transverse subspace to fall into, which is the whole reason for solving for I
    first.
    """
    ham = JumpHamiltonian(JUMPS_2D, tog.rate_list())
    saddle = np.asarray(saddle, float)
    well = np.asarray(well, float)

    def b_of(c):
        return ham.b(c, field.grad(coef, c[None, :])[0])

    def integrand(c):
        p = field.grad(coef, c[None, :])[0]
        Z = field.hess(coef, c[None, :])[0]
        return -np.trace(ham.H_pc(c, p)) - 0.5 * np.trace(ham.Q(c, p) @ Z)

    # The launch direction is the most contracting eigendirection of the *instanton*
    # flow at the saddle, not of the drift: it is b that gets run backwards.
    Jb = np.zeros((2, 2))
    h = 1e-06
    for k in range(2):
        cp, cm = saddle.copy(), saddle.copy()
        cp[k] += h
        cm[k] -= h
        Jb[:, k] = (b_of(cp) - b_of(cm)) / (2 * h)
    ev, evec = np.linalg.eig(Jb)
    order = np.argsort(ev.real)
    v = evec[:, order[0]].real
    v = v / np.linalg.norm(v)
    if v @ (well - saddle) < 0:
        v = -v

    def rhs(t, y):
        c = y[:2]
        return np.concatenate([-b_of(c), [-integrand(c)]])

    def hit(t, y):
        return np.linalg.norm(y[:2] - well) - 0.0001

    hit.terminal = True
    hit.direction = -1

    # Leaving this box means the path has wandered outside the region the polynomial
    # was fitted on, where grad I is extrapolation rather than a solution.  Better to
    # stop and say so than to integrate confidently through nonsense.
    span = np.abs(well - saddle).max()
    box_lo = np.minimum(well, saddle) - 1.5 * span - 0.2
    box_hi = np.maximum(well, saddle) + 1.5 * span + 0.2
    box_lo = np.maximum(box_lo, -0.05)

    def escaped(t, y):
        c = y[:2]
        return float(min((c - box_lo).min(), (box_hi - c).min()))

    escaped.terminal = True
    escaped.direction = -1

    y0 = np.concatenate([saddle + eps * v, [0.0]])
    ts, ys, wall = 0.0, y0, time.time()
    seg, reason = 12.0, "time limit"
    path = [y0[:2].copy()]
    phi_acc = 0.0
    while ts < t_max:
        sol = solve_ivp(rhs, (ts, min(ts + seg, t_max)), ys, method="LSODA",
                        rtol=1e-09, atol=1e-11, events=(hit, escaped))
        ts, ys = float(sol.t[-1]), sol.y[:, -1]
        path.append(ys[:2].copy())
        phi_acc = float(ys[2])
        if sol.t_events[0].size:
            reason = "reached the well"
            break
        if sol.t_events[1].size:
            reason = "left the fitted region"
            break
        if sol.status != 0 or time.time() - wall > wall_limit:
            reason = "integration stalled" if sol.status != 0 else "wall clock limit"
            break
    end = ys[:2]
    dist = float(np.linalg.norm(end - well))
    return {"reached": dist < 0.0002, "endpoint": end, "dist": dist,
            "d_phi": -phi_acc, "t_end": ts, "reason": reason,
            "path": np.array(path)}


def main(a1=1.960931, a2=2.0, beta=2.0, gamma=3.0, degrees=(6, 7, 8),
         measured=-0.023992, measured_err=0.0014):
    tog = Toggle(a1, a2, beta, gamma)
    lo, saddle, hi = tog.classify()
    ham = JumpHamiltonian(JUMPS_2D, tog.rate_list())
    print("=== predicting the amplitude from the rates alone ===")
    print(f"toggle switch a1 = {a1}, a2 = {a2}, beta = {beta}, gamma = {gamma}")
    print(f"wells ({lo[0]:.5f},{lo[1]:.5f}) / ({hi[0]:.5f},{hi[1]:.5f}), saddle ("
          f"{saddle[0]:.5f},{saddle[1]:.5f})")
    print()
    print("step 1: solve H(c, grad I) = 0 as a polynomial, in each basin separately")

    out = {"a1": a1, "a2": a2, "beta": beta, "gamma": gamma, "by_degree": {}}
    Z_saddle_local = hessian_at_fixed_point(ham, saddle)

    for degree in degrees:
        print(f"  degree {degree}:")
        rec = {}
        fields = {}
        for tag, well, other in (("lo", lo, hi), ("hi", hi, lo)):
            field, coef, info = solve_hj_branch(tog, well, saddle, other,
                                                degree=degree, verbose=False)
            fields[tag] = (field, coef)
            barrier = float(field.value(coef, saddle[None, :])[0])
            Hs = field.hess(coef, saddle[None, :])[0]
            rec[tag] = {**info, "barrier": barrier, "hess_saddle": Hs.tolist(),
                        "hess_saddle_err_vs_local":
                            float(np.abs(Hs - Z_saddle_local).max())}
            print(f"    branch {tag}: HJ rms {info['hj_rms']:.2e} (relative "
                  f"{info['hj_rms_relative']:.2e}), barrier I(S) = {barrier:.6f}"
                  f", Hess I(S) error vs local prediction "
                  f"{rec[tag]['hess_saddle_err_vs_local']:.2e}")
        print(f"    barriers differ by {rec['lo']['barrier'] - rec['hi']['barrier']:+.2e}"
              "   (should vanish: this is the Maxwell point, located from the lattice)")

        legs = {}
        for tag, well in (("lo", lo), ("hi", hi)):
            field, coef = fields[tag]
            legs[tag] = instanton_leg(tog, field, coef, saddle, well)
            print(f"    instanton S -> {tag}: reached {legs[tag]['reached']}"
                  f", final distance {legs[tag]['dist']:.1e}"
                  f", flight time {legs[tag]['t_end']:.1f}"
                  f", phi(S) - phi({tag}) = {legs[tag]['d_phi']:+.6f}")
        pred = legs["hi"]["d_phi"] - legs["lo"]["d_phi"]
        rec["prediction"] = pred
        rec["legs"] = {k: {kk: vv for kk, vv in v.items() if kk != "path"}
                       for k, v in legs.items()}
        print(f"    -> predicted phi_lo - phi_hi = {pred:+.6f}")
        print(f"       measured on the lattice   = {measured:+.6f} +- {measured_err:.1e}")
        print(f"       difference                = {pred - measured:+.2e}")
        print()
        out["by_degree"][str(degree)] = rec

    preds = [out["by_degree"][str(d)]["prediction"] for d in degrees]
    print("=== convergence in polynomial degree ===")
    for d, p in zip(degrees, preds):
        print(f"  degree {d}: {p:+.6f}")
    print(f"  spread over degrees: {np.ptp(preds):.2e}")
    print()
    print(f"measured  phi_lo - phi_hi = {measured:+.6f} +- {measured_err:.1e}")
    print(f"predicted (highest degree) = {preds[-1]:+.6f}")
    print(f"discrepancy = {preds[-1] - measured:+.2e}   = "
          f"{abs(preds[-1] - measured) / abs(measured) * 100:.1f}% of the measured value")

    RESULTS.mkdir(exist_ok=True)
    out["measured"] = measured
    out["measured_err"] = measured_err
    (RESULTS / "toggle_hj.json").write_text(json.dumps(out, indent=2, default=float))
    print()
    print(f"written: {RESULTS / 'toggle_hj.json'}")


if __name__ == "__main__":
    main()
