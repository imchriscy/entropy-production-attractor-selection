"""The amplitude from the rates alone, by solving its transport equation as a PDE.

What this replaces.  The amplitude obeys the first-order linear equation

    b . grad phi = - div b + (1/2) Tr(Q Hess I),                              (T)

whose characteristics are the instantons.  `toggle_hj` solves it the obvious way, by
integrating along a characteristic launched backwards from the saddle.  That is where
every attempt so far has died: backwards from a saddle the phase-space flow expands
along the escape path at mu_u and along the deterministic sheet at |mu_s|, so once
|mu_s| > mu_u the launch error outgrows the trajectory.  On the upper branch of the
toggle switch the path leaves the fitted region every time, at every degree.

The observation that removes the problem.  Run the characteristics the *other* way.
At a well the instanton flow b has spectrum -spec(B), which is outgoing, so the well
is the unique source of the whole family: every characteristic in the basin starts
there.  Integrating outwards is therefore stable -- but it would need shooting to land
on the saddle, which is its own mess.

So do not integrate at all.  Once I is a polynomial field, b and the right-hand side of
(T) are known functions, and (T) is *linear in phi*.  Expanding phi in the same
monomials used for I turns the whole problem into one overdetermined linear system,

    A x = R,     A[k, l] = b(c_k) . grad( monomial_l )(c_k),

solved once by least squares over the same collocation points that produced I.  No
initial condition, no shooting, no integration, and no direction in which anything can
run away.

Where the normalisation comes from, for free.  `powers` omits the constant monomial, so
every basis function vanishes at the centre of the field.  Centring on the well is thus
exactly the statement phi(x*) = 0, which is the normalisation wanted, imposed
identically rather than as a penalty.

How a difference of two independent solves becomes a prediction.  phi is one function;
it is only I that has two branches.  Solving in each basin with phi(x*) = 0 gives
phi_branch(S) = phi(S) - phi(x*) for each, and the unknown common value phi(S) cancels
in

    phi_lo - phi_hi = phi_hi_branch(S) - phi_lo_branch(S).

Nothing on the right-hand side has touched a probability distribution.  It is built from
the reaction rates, the fixed points, and the local Hessians of I, all of which come
from the rates by the invariant-subspace construction in `instanton`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from instanton import JumpHamiltonian, hessian_at_fixed_point, lagrangian_subspace
from toggle import JUMPS_2D, Toggle
from toggle_hj import PolyField, collocation_points, powers, solve_hj_branch
from transport import instanton_field, transport_rhs


def focused_points(tog: Toggle, ham: JumpHamiltonian, well, saddle, other,
                   n_grid: int = 34, depth: float = 0.7, pad: float = 0.1,
                   margin: float = 0.0):
    """Collocation points in the basin, cut down to a collar around the escape route.

    Asked to fit one polynomial over an entire basin, the solver spends its degrees of
    freedom on the far tail, where I is large and nothing that matters happens, and pays
    for it exactly where the instanton runs.  Over the whole basin the two branches
    returned barriers 0.0498 and 0.0563 for a quantity that must be equal, and adding
    the saddle constraints then wrecked the Hamilton-Jacobi residual outright (1.6e-2
    against 6.9e-4).  On the collar the same constraints cost nothing: barriers
    0.055947 and 0.056009, residual 3e-5, saddle Hessian exact to 1e-14.

    The collar is a level set of the *local quadratic* q(c) = (c - x*)' Z (c - x*) / 2,
    which needs no prior solve because Z is local data at the well.  It is not a
    substitute for I -- q(S) here is about four times the true barrier -- so a cut at
    depth 0.7 is a genuinely tight collar rather than a rescaled basin.

    `margin` keeps the points off the coordinate axes.  A Hill coefficient below two
    makes the rates non-analytic there -- at beta = 1.5 the production term carries
    y^{3/2}, whose second derivative diverges at y = 0 -- and the clipping at negative
    concentration is not smooth either.  The second toggle network puts a well at
    y = 0.154, so its collar straddles that line, and a polynomial asked to fit across
    it simply fails: the branch returned a barrier of 0.0427 against the other
    branch's 0.0798 for a quantity that must be equal, with an HJ residual of 6.8e-4
    where the analytic network reaches 1e-6, and the instanton never left the saddle.
    """
    pts = collocation_points(tog, well, saddle, other, n=n_grid, pad=pad)
    if margin:
        pts = pts[np.all(pts >= margin, axis=1)]
    Z = hessian_at_fixed_point(ham, well)
    d = np.asarray(saddle, float) - np.asarray(well, float)
    q_saddle = 0.5 * d @ Z @ d
    dd = pts - np.asarray(well, float)
    q = 0.5 * np.einsum("ni,ij,nj->n", dd, Z, dd)
    return pts[q <= depth * q_saddle]


def basis_scale(well, saddle, warp=None) -> float:
    """The width to divide the monomials by: the well-to-saddle span, in z."""
    a = np.asarray(well, float)[None, :]
    b = np.asarray(saddle, float)[None, :]
    if warp is not None:
        a, b = warp.z(a), warp.z(b)
    return float(np.linalg.norm(b[0] - a[0]))


def _monomial_hessians(field: PolyField, pts: np.ndarray) -> np.ndarray:
    """(n_points, n_coef, 2, 2) Hessians of each basis monomial, in c coordinates."""
    pts = np.atleast_2d(np.asarray(pts, float))
    u = field._u(pts)
    Hm = np.zeros((u.shape[0], field.n, 2, 2))
    for k, (i, j) in enumerate(field.P):
        if i > 1:
            Hm[:, k, 0, 0] = i * (i - 1) * u[:, 0] ** (i - 2) * u[:, 1] ** j
        if j > 1:
            Hm[:, k, 1, 1] = j * (j - 1) * u[:, 0] ** i * u[:, 1] ** (j - 2)
        if i > 0 and j > 0:
            m = i * j * u[:, 0] ** (i - 1) * u[:, 1] ** (j - 1)
            Hm[:, k, 0, 1] = m
            Hm[:, k, 1, 0] = m
    if field.warp is None:
        return Hm / field.scale ** 2
    d1, d2 = field.warp.dz(pts), field.warp.d2z(pts)
    Hm = Hm * (d1[:, None, :, None] * d1[:, None, None, :]) / field.scale ** 2
    Gu = _monomial_gradients_u(field, u) / field.scale
    Hm[:, :, 0, 0] += d2[:, 0, None] * Gu[:, :, 0]
    Hm[:, :, 1, 1] += d2[:, 1, None] * Gu[:, :, 1]
    return Hm


def hamiltonian_at(jumps, w_pts, grad_I) -> np.ndarray:
    """H(c, grad I) = sum_r w_r (e^{nu_r . grad I} - 1) at every point at once."""
    return np.einsum("rn,rn->n", w_pts,
                     np.exp(np.clip(grad_I @ jumps.T, -60.0, 60.0)).T - 1.0)


def bulk_rate_data(rates, pts: np.ndarray, h: float = 1e-04):
    """w and grad w for every reaction at every point, from one batched stencil."""
    pts = np.asarray(pts, float)
    e0, e1 = np.array([h, 0.0]), np.array([0.0, h])
    big = np.concatenate([pts, pts + e0, pts - e0, pts + e1, pts - e1])
    w = np.stack([np.asarray(r(big), float) for r in rates], axis=0)
    n = len(pts)
    w0 = w[:, :n]
    dw = np.stack([(w[:, n:2 * n] - w[:, 2 * n:3 * n]) / (2 * h),
                   (w[:, 3 * n:4 * n] - w[:, 4 * n:]) / (2 * h)], axis=2)
    return w0, dw


def solve_hj_newton(tog: Toggle, well, saddle, other, degree: int, pts: np.ndarray,
                    pin_saddle: bool = True, w_local: float = 3000.0,
                    w_grad: float = 1.0, x0: np.ndarray | None = None,
                    max_iter: int = 40, tol: float = 1e-13, verbose: bool = False,
                    warp=None):
    """Solve H(c, grad I) = 0 by Newton iteration, each step a linear least squares.

    Why not simply call `least_squares`.  Treating the problem as a generic nonlinear
    fit hands Levenberg-Marquardt a numerical Jacobian of 35 to 54 columns and lets it
    grope; at degree 7 that took ninety-six seconds and still landed at a worse
    residual than degree 6 reached in one, and at degree 8 it did not finish at all.
    The structure being wasted is that H is nonlinear only through grad I, and its
    derivative in that argument is a field already needed elsewhere:

        H(c, grad I + grad d) = H(c, grad I) + b(c) . grad d + O(|grad d|^2),
        b(c) = grad_p H(c, grad I).

    So a Newton step solves the *linear* equation b . grad d = -H(c, grad I), which in
    a polynomial basis is one least-squares solve of a few milliseconds.  The operator
    is the same advection operator b . grad that carries the amplitude in the transport
    equation -- linearising the Hamilton-Jacobi equation and transporting the amplitude
    along instantons are the same computation with different right-hand sides.

    The constraints are linear in I and therefore exact in each step: with the field
    centred on the well, I(x*) = 0 holds identically, and grad I(x*) = 0 together with
    Hess I(x*) = Z(x*) become grad d(x*) = -grad I_k(x*) and
    Hess d(x*) = Z(x*) - Hess I_k(x*).

    Damping is by simple halving on the full residual, which is enough here: started
    from the local quadratic the iteration converges in under ten steps at every degree
    tried, up to 10.

    `w_grad` weights a second family of equations, the gradient in c of the same
    residual,

        dH/dc_k + (b . grad)(dI/dc_k) = 0.

    These are implied by H = 0 holding on an open set and add nothing in the limit, but
    they are not redundant for a finite fit, and they are the difference between a
    usable answer and a useless one.  Imposing H = 0 alone pins the barrier to 5e-7
    while leaving second derivatives away from the two anchored points essentially
    free, and the amplitude integrand is a trace of exactly those second derivatives,
    accumulated over sixty time units: the predicted amplitude then swung by 0.2
    between consecutive degrees on a quantity of size 0.02.  The gradient rows
    constrain Hess I directly, at the cost of doubling the row count, and are still
    linear in the coefficients so the Newton step is unchanged in form.
    """
    well = np.asarray(well, float)
    saddle = np.asarray(saddle, float)
    ham = JumpHamiltonian(JUMPS_2D, tog.rate_list())
    Z_star = hessian_at_fixed_point(ham, well)
    Z_saddle = hessian_at_fixed_point(ham, saddle)

    jumps = np.asarray(JUMPS_2D, float)
    rates = tog.rate_list()
    w_pts = np.stack([np.asarray(r(pts), float) for r in rates], axis=0)

    scale = basis_scale(well, saddle, warp)
    field = PolyField(degree, well, scale=scale, warp=warp)
    G = _monomial_gradients(field, pts)
    Hm = _monomial_hessians(field, pts)
    _, dw_pts = bulk_rate_data(rates, pts)
    root_n = np.sqrt(len(pts))

    anchors = [(well, Z_star)] + ([(saddle, Z_saddle)] if pin_saddle else [])
    G_a = [_monomial_gradients(field, a[None, :])[0] for a, _ in anchors]
    H_a = [_monomial_hessians(field, a[None, :])[0] for a, _ in anchors]

    def blocks(coef):
        """Residual of the whole system at `coef`, and the Jacobian in the step."""
        g = field.grad(coef, pts)
        r_hj = hamiltonian_at(jumps, w_pts, g) / root_n
        b, _ = instanton_field(jumps, rates, g, pts)
        A_hj = np.einsum("ni,nki->nk", b, G) / root_n
        rows, rhs = [A_hj], [-r_hj]
        if w_grad:
            tilt = np.exp(np.clip(g @ jumps.T, -60.0, 60.0))
            hess = field.hess(coef, pts)
            r_g = (np.einsum("nr,rnk->nk", tilt - 1.0, dw_pts)
                   + np.einsum("ni,nik->nk", b, hess))
            A_g = np.einsum("ni,nlik->nkl", b, Hm)
            rows.append(w_grad * A_g.reshape(-1, field.n) / root_n)
            rhs.append(-w_grad * r_g.reshape(-1) / root_n)
        for (a, Z), Ga, Ha in zip(anchors, G_a, H_a):
            gi = field.grad(coef, a[None, :])[0]
            Hi = field.hess(coef, a[None, :])[0]
            rows.append(w_local * Ga.T)
            rhs.append(-w_local * gi)
            up = np.array([[0, 0], [0, 1], [1, 1]])
            rows.append(w_local * np.stack([Ha[:, p, q] for p, q in up], axis=0))
            rhs.append(w_local * np.array([Z[p, q] - Hi[p, q] for p, q in up]))
        return np.concatenate(rows, axis=0), np.concatenate(rhs)

    if x0 is not None:
        coef = np.asarray(x0, float).copy()
    else:
        # The local quadratic, written in u.  Near the centre u_k is
        # (z_k'/scale)(c_k - centre_k), so each quadratic coefficient carries the
        # inverse of the warp's derivatives there; without them Newton starts from a
        # form of the wrong width and wanders.
        d = (np.ones(2) if warp is None
             else warp.dz(np.asarray(well, float)[None, :])[0])
        coef = np.zeros(field.n)
        for k, (i, j) in enumerate(field.P):
            if (i, j) == (2, 0):
                coef[k] = 0.5 * Z_star[0, 0] * scale ** 2 / d[0] ** 2
            elif (i, j) == (1, 1):
                coef[k] = Z_star[0, 1] * scale ** 2 / (d[0] * d[1])
            elif (i, j) == (0, 2):
                coef[k] = 0.5 * Z_star[1, 1] * scale ** 2 / d[1] ** 2

    # Column equilibration.  A degree-12 fit carries sixty-five monomials whose
    # columns differ in norm by many orders, and the unscaled least squares silently
    # loses rank there: past degree ten the Newton iteration stopped converging and
    # the HJ residual got *worse* with more freedom, which is not something a fit
    # should ever do.  Scaling each column to unit norm before solving restores it.
    A, r = blocks(coef)
    norm = float(np.linalg.norm(r))
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        scale_c = np.linalg.norm(A, axis=0)
        scale_c[scale_c == 0.0] = 1.0
        step, *_ = np.linalg.lstsq(A / scale_c, r, rcond=None)
        step = step / scale_c
        alpha = 1.0
        while True:
            A_try, r_try = blocks(coef + alpha * step)
            norm_try = float(np.linalg.norm(r_try))
            if norm_try < norm or alpha < 1e-04:
                break
            alpha *= 0.5
        coef = coef + alpha * step
        A, r, prev = A_try, r_try, norm
        norm = norm_try
        if verbose:
            print(f"    newton {n_iter}: |r| = {norm:.3e}  alpha = {alpha:g}")
        if norm < tol or abs(prev - norm) < tol * max(1.0, norm):
            break

    g = field.grad(coef, pts)
    H = hamiltonian_at(jumps, w_pts, g)
    rate_scale = float(np.median(w_pts.sum(axis=0)))
    info = {
        "n_points": int(len(pts)), "degree": degree, "n_iter": n_iter,
        "hj_rms": float(np.sqrt(np.mean(H ** 2))),
        "hj_rms_relative": float(np.sqrt(np.mean(H ** 2)) / rate_scale),
        "grad_at_well": float(np.linalg.norm(field.grad(coef, well[None, :])[0])),
        "hess_err_at_well": float(np.abs(field.hess(coef, well[None, :])[0]
                                         - Z_star).max()),
        "hess_err_at_saddle": float(np.abs(field.hess(coef, saddle[None, :])[0]
                                           - Z_saddle).max()),
        "pin_saddle": pin_saddle,
    }
    return field, coef, info


def embed(coef, field_from: PolyField, field_to: PolyField) -> np.ndarray:
    """Re-index coefficients into a higher-degree basis of the same centre and scale."""
    index = {p: k for k, p in enumerate(field_to.P)}
    out = np.zeros(field_to.n)
    for k, p in enumerate(field_from.P):
        out[index[p]] = coef[k]
    return out


def solve_hj_newton_ladder(tog: Toggle, well, saddle, other, degree: int,
                           pts: np.ndarray, degree_start: int = 4, **kw):
    """Newton on the HJ equation, raising the degree one at a time.

    Started cold from the local quadratic, the iteration is reliable up to degree ten
    and then falls off a cliff: at eleven and above it converges to something that
    puts the two branches' barriers 5e-3 apart and has a *larger* HJ residual than
    degree ten managed, which means it has found a different root rather than a better
    fit.  Column equilibration alone did not fix it.  Handing each degree the solution
    below it keeps the iteration in the right basin.
    """
    field = coef = info = None
    for deg in range(degree_start, degree + 1):
        nxt = PolyField(deg, np.asarray(well, float),
                        scale=basis_scale(well, saddle, kw.get("warp")),
                        warp=kw.get("warp"))
        x0 = None if field is None else embed(coef, field, nxt)
        field, coef, info = solve_hj_newton(tog, well, saddle, other, degree=deg,
                                            pts=pts, x0=x0, **kw)
    return field, coef, info


def solve_hj_ladder(tog: Toggle, well, saddle, other, degree: int,
                    pts: np.ndarray, degree_start: int = 4, **kw):
    """Solve for I by degree laddering, each degree started from the one below.

    Started cold at high degree, the Levenberg-Marquardt solve wanders for a hundred
    seconds and still lands somewhere with a worse residual than a lower degree
    reaches in one.  The cause is not the extra parameters but the starting point: the
    local quadratic at the well is a poor guess once the polynomial has to bend, and
    the saddle constraints pull hard from the far end of the region.  Handing each
    degree the previous solution -- an exact subset of the new basis -- removes both
    problems and makes degree 9 cheaper than degree 7 was.
    """
    field = coef = info = None
    for d in range(degree_start, degree + 1):
        prev_field, prev_coef = field, coef
        x0 = None
        if prev_field is not None:
            x0 = embed(prev_coef, prev_field, PolyField(d, well, scale=prev_field.scale))
        field, coef, info = solve_hj_branch(tog, well, saddle, other, degree=d,
                                            pts=pts, x0=x0, **kw)
    return field, coef, info


def _monomial_gradients_u(field: PolyField, u: np.ndarray) -> np.ndarray:
    """(n_points, n_coef, 2) gradients of each basis monomial with respect to u."""
    G = np.zeros((u.shape[0], field.n, 2))
    for k, (i, j) in enumerate(field.P):
        if i > 0:
            G[:, k, 0] = i * u[:, 0] ** (i - 1) * u[:, 1] ** j
        if j > 0:
            G[:, k, 1] = j * u[:, 0] ** i * u[:, 1] ** (j - 1)
    return G


def _monomial_gradients(field: PolyField, pts: np.ndarray) -> np.ndarray:
    """(n_points, n_coef, 2) gradients of each basis monomial, in c coordinates."""
    pts = np.atleast_2d(np.asarray(pts, float))
    G = _monomial_gradients_u(field, field._u(pts)) / field.scale
    if field.warp is None:
        return G
    return G * field.warp.dz(pts)[:, None, :]


def solve_amplitude_branch(tog: Toggle, well, saddle, other,
                           degree_I: int = 6, degree_phi: int = 6,
                           n_grid: int = 34, depth: float = 0.7,
                           depth_phi: float | None = None,
                           pin_saddle: bool = True,
                           rcond: float | None = None):
    """Solve H(c, grad I) = 0 and then (T) in the basin of `well`.

    Returns the amplitude at the saddle relative to the well, which is the quantity
    that survives into the prediction, together with everything needed to judge it.
    """
    well = np.asarray(well, float)
    saddle = np.asarray(saddle, float)
    other = np.asarray(other, float)

    ham = JumpHamiltonian(JUMPS_2D, tog.rate_list())
    pts = focused_points(tog, ham, well, saddle, other, n_grid=n_grid, depth=depth)
    I_field, I_coef, I_info = solve_hj_newton(tog, well, saddle, other,
                                              degree=degree_I, pts=pts,
                                              pin_saddle=pin_saddle)

    rates = tog.rate_list()
    jumps = np.asarray(JUMPS_2D, float)

    def grad_I(c):
        return I_field.grad(I_coef, c)

    def hess_I(c):
        return I_field.hess(I_coef, c)

    # The two fits do not have to share a region, and should not.  The collar that
    # makes I accurate excludes the saddle, but pinning has anchored I there exactly
    # -- grad I(S) = 0 and Hess I(S) = Z(S) are imposed, and the resulting barrier
    # agrees between branches to 6e-5 -- so b and the source term stay trustworthy out
    # to the saddle even though no collocation point sits beyond the collar.  phi has
    # no such anchor and must be fitted on a region that contains the saddle.
    pts_phi = pts if depth_phi is None else focused_points(
        tog, ham, well, saddle, other, n_grid=n_grid, depth=depth_phi)

    b, _ = instanton_field(jumps, rates, grad_I(pts_phi), pts_phi)
    R = transport_rhs(jumps, rates, grad_I, hess_I, pts_phi)

    phi_field = PolyField(degree_phi, well, scale=I_field.scale)
    G = _monomial_gradients(phi_field, pts_phi)
    A = np.einsum("ni,nki->nk", b, G)

    phi_coef, *_ = np.linalg.lstsq(A, R, rcond=rcond)
    res = A @ phi_coef - R

    # The scale to judge the residual against is the size of the right-hand side; a
    # residual small compared with |R| means the polynomial really solves (T), not
    # that R happened to be small.
    scale = float(np.abs(R).mean())
    phi_at_saddle = float(phi_field.value(phi_coef, saddle[None, :])[0])

    return {
        "phi_at_saddle": phi_at_saddle,
        "degree_I": degree_I, "degree_phi": degree_phi, "n_grid": n_grid,
        "depth": depth, "depth_phi": depth_phi, "n_points": int(len(pts)),
        "n_points_phi": int(len(pts_phi)), "pin_saddle": pin_saddle,
        "hj_rms_relative": I_info["hj_rms_relative"],
        "hess_err_at_saddle": I_info["hess_err_at_saddle"],
        "barrier": float(I_field.value(I_coef, saddle[None, :])[0]),
        "transport_rms": float(np.sqrt(np.mean(res ** 2))),
        "transport_rms_relative": float(np.sqrt(np.mean(res ** 2)) / max(scale, 1e-300)),
        "cond": float(np.linalg.cond(A)),
        "phi_field": phi_field, "phi_coef": phi_coef,
        "I_field": I_field, "I_coef": I_coef, "pts": pts,
    }


def local_hamiltonian_data(jumps, rates, c, p, h: float = 1e-04):
    """b, Q, H_pc and H_cc at one (c, p), with one batched call per reaction.

    `JumpHamiltonian` takes its rate derivatives point by point, which costs about
    sixty scalar rate evaluations per right-hand side and makes the amplitude ODE take
    minutes.  The derivatives all come from the same nine-point stencil, so evaluating
    each reaction once on the whole stencil gives the same numbers about fifteen times
    faster.  Kept here rather than pushed into `JumpHamiltonian`, which is a recovered
    module and is left byte-identical to the version the published results were
    computed with.
    """
    c = np.asarray(c, float)
    e0, e1 = np.array([h, 0.0]), np.array([0.0, h])
    stencil = np.stack([c, c + e0, c - e0, c + e1, c - e1,
                        c + e0 + e1, c + e0 - e1, c - e0 + e1, c - e0 - e1])
    w = np.stack([np.asarray(r(stencil), float) for r in rates], axis=0)

    w0 = w[:, 0]
    dw = np.stack([(w[:, 1] - w[:, 2]) / (2 * h), (w[:, 3] - w[:, 4]) / (2 * h)], axis=1)
    d2 = np.zeros((len(rates), 2, 2))
    d2[:, 0, 0] = (w[:, 1] - 2 * w0 + w[:, 2]) / h ** 2
    d2[:, 1, 1] = (w[:, 3] - 2 * w0 + w[:, 4]) / h ** 2
    mix = (w[:, 5] - w[:, 6] - w[:, 7] + w[:, 8]) / (4 * h ** 2)
    d2[:, 0, 1] = d2[:, 1, 0] = mix

    tilt = np.exp(jumps @ np.asarray(p, float))
    t = w0 * tilt
    b = t @ jumps
    Q = np.einsum("r,ri,rj->ij", t, jumps, jumps)
    H_pc = np.einsum("r,ri,rj->ij", tilt, jumps, dw)
    H_cc = np.einsum("r,rij->ij", tilt - 1.0, d2)
    return b, Q, H_pc, H_cc


def saddle_expansion(jumps, rates, saddle, v, mu_u, h: float = 1e-04):
    """Z0 and dZ/dxi for Hess I along the instanton leaving the saddle in direction v.

    The matching layer.  Handing the tail of the amplitude integral the constant
    saddle curvature Z0 looks harmless because the region is only r across, but the
    approach to a hyperbolic point is exponentially slow: at r = 0.1 the instanton
    still spends thirty time units inside, so an O(r) error in the integrand becomes
    an O(0.1) error in the answer -- larger than the answer.  The linear term is not
    optional.

    Writing Z = Z0 + Z1 xi with xi the signed distance along v, and using dxi/ds =
    mu_u xi for the flow leaving the saddle, the Riccati equation at order xi is a
    Sylvester equation,

        mu_u Z1 - A0^T Z1 - Z1 A0 = K,   A0 = H_pc + Q Z0,

    with K collecting the first-order parts of H_cc, H_pc and Q along the ray.  It has
    a unique solution as long as mu_u differs from every lambda_i + lambda_j of A0,
    whose spectrum is (-mu_u, mu_s); the three gaps are 3 mu_u, 2 mu_u - mu_s and
    mu_u - 2 mu_s, and non-degeneracy of the saddle keeps them open.
    """
    saddle = np.asarray(saddle, float)
    v = np.asarray(v, float)
    ham = JumpHamiltonian(np.asarray(jumps, float), rates)
    Z0 = hessian_at_fixed_point(ham, saddle)

    def parts(sign):
        c = saddle + sign * h * v
        return local_hamiltonian_data(jumps, rates, c, Z0 @ (c - saddle))

    (_, Qp, Hpcp, Hccp), (_, Qm, Hpcm, Hccm) = parts(+1), parts(-1)
    d = lambda a, b: (a - b) / (2 * h)
    Q1, Hpc1, Hcc1 = d(Qp, Qm), d(Hpcp, Hpcm), d(Hccp, Hccm)

    _, Q0, Hpc0, _ = local_hamiltonian_data(jumps, rates, saddle, np.zeros(2))
    A0 = Hpc0 + Q0 @ Z0
    K = Hcc1 + Hpc1.T @ Z0 + Z0 @ Hpc1 + Z0 @ Q1 @ Z0

    # Solve on the three independent entries of the symmetric Z1.
    basis = [np.array([[1.0, 0.0], [0.0, 0.0]]),
             np.array([[0.0, 1.0], [1.0, 0.0]]),
             np.array([[0.0, 0.0], [0.0, 1.0]])]
    idx = [(0, 0), (0, 1), (1, 1)]
    M = np.empty((3, 3))
    for j, E in enumerate(basis):
        out = mu_u * E - A0.T @ E - E @ A0
        M[:, j] = [out[p, q] for p, q in idx]
    sol = np.linalg.solve(M, np.array([K[p, q] for p, q in idx]))
    Z1 = sol[0] * basis[0] + sol[1] * basis[1] + sol[2] * basis[2]
    return Z0, Z1


def hybrid_leg(jumps, rates, grad_I, hess_I, saddle, well, r_match: float = 0.1,
               eps: float = 0.0001, s_max: float = 200.0,
               rtol: float = 1e-09, atol: float = 1e-11, stop: float = 0.0002):
    """phi(S) - phi(well) with the curvature propagated, not fitted.

    A fitted quasipotential cannot supply the curvature this integral needs.  Measured
    on the toggle: the fit pins the barrier to 5e-7 and its *gradient* is good enough
    that fixing one path or letting every degree generate its own changes the answer in
    the fifth decimal, but consecutive degrees disagree about Tr(Q Hess I) along the
    path by enough to move the amplitude by 0.1, on a target of 0.022, and past degree
    ten the least-squares system loses rank and the fit degrades outright.  The path is
    not the problem; the curvature is, and no affordable degree fixes it.

    So only the path is taken from the fit.  Along it Hess I obeys a Riccati equation,

        Z' = -(H_cc + H_pc^T Z + Z H_pc + Z Q Z),

    whose linearisation has spectrum -(lambda_i + lambda_j) in the eigenvalues of the
    on-manifold flow.  Started from the well, where the Lagrangian subspace gives Z
    exactly and every mode contracts, it is self-correcting for most of the descent.
    It stops being so inside the saddle's linear neighbourhood, where the pair
    (-mu_u, -mu_u) becomes growth at 2 mu_u and, the approach being exponential, the
    amplification out to a distance d runs as (L/d)^2 -- negligible at d = 0.1, a
    factor of 1e8 by the launch offset.

    Inside `r_match` the propagation is therefore dropped in favour of the exact
    saddle value Z0, again from the Lagrangian subspace.  The integrand vanishes
    linearly at the saddle, so this costs O(r_match) and the remaining dependence is
    removed by extrapolating in r_match -- which doubles as the check that the two
    pieces are consistent, since a curvature error anywhere would show up as curvature
    in that extrapolation.
    """
    saddle = np.asarray(saddle, float)
    well = np.asarray(well, float)
    jumps = np.asarray(jumps, float)
    ham = JumpHamiltonian(jumps, rates)

    B = ham.jac_drift(saddle)
    Q0 = ham.Q0(saddle)
    ev, evec = np.linalg.eig(np.block([[B, Q0], [np.zeros((2, 2)), -B.T]]))
    mu_u = float(np.max(np.linalg.eigvals(B).real))
    v = evec[:, int(np.argmin(np.abs(ev + mu_u)))].real
    v = v[:2] / np.linalg.norm(v[:2])
    if v @ (well - saddle) < 0:
        v = -v

    def path_rhs(s, c):
        return -local_hamiltonian_data(jumps, rates, c, grad_I(c))[0]

    def hit(s, c):
        return float(np.linalg.norm(c - well) - stop)

    hit.terminal = True
    hit.direction = -1
    back = solve_ivp(path_rhs, (0.0, s_max), saddle + eps * v, method="DOP853",
                     rtol=rtol, atol=atol, events=hit, dense_output=True)
    if not back.t_events[0].size:
        return {"d_phi": np.nan, "reached": False,
                "dist": float(np.linalg.norm(back.y[:, -1] - well)),
                "s_end": float(back.t[-1])}
    s_end = float(back.t[-1])

    def integrand(c, Z):
        _, Q, Hpc, _ = local_hamiltonian_data(jumps, rates, c, grad_I(c))
        return -(np.trace(Hpc) + 0.5 * np.trace(Q @ Z))

    def fwd_rhs(t, y):
        c = back.sol(s_end - t)
        Z = np.array([[y[0], y[1]], [y[1], y[2]]])
        _, Q, Hpc, Hcc = local_hamiltonian_data(jumps, rates, c, grad_I(c))
        dZ = -(Hcc + Hpc.T @ Z + Z @ Hpc + Z @ Q @ Z)
        return np.array([dZ[0, 0], dZ[0, 1], dZ[1, 1], integrand(c, Z)])

    def switch(t, y):
        return float(np.linalg.norm(back.sol(s_end - t) - saddle) - r_match)

    switch.terminal = True
    switch.direction = -1
    Zw = hess_I(well)
    fwd = solve_ivp(fwd_rhs, (0.0, s_end),
                    np.array([Zw[0, 0], Zw[0, 1], Zw[1, 1], 0.0]),
                    method="DOP853", rtol=rtol, atol=atol, events=switch)
    t_switch = float(fwd.t[-1])
    Z_switch = np.array([[fwd.y[0, -1], fwd.y[1, -1]], [fwd.y[1, -1], fwd.y[2, -1]]])

    # The remaining stretch, on the saddle expansion.  Integrating in s (towards the
    # saddle) keeps the quadrature on the same dense path.
    Z0, Z1 = saddle_expansion(jumps, rates, saddle, v, mu_u)

    def tail_rhs(s, _):
        c = back.sol(s)
        return -integrand(c, Z0 + Z1 * float((c - saddle) @ v))

    tail = solve_ivp(tail_rhs, (s_end - t_switch, 0.0), [0.0], method="DOP853",
                     rtol=rtol, atol=atol)

    return {
        "d_phi": float(fwd.y[-1, -1] + tail.y[0, -1]),
        "d_phi_bulk": float(fwd.y[-1, -1]),
        "d_phi_tail": float(tail.y[0, -1]),
        "reached": True,
        "switched": bool(fwd.t_events[0].size),
        "Z_switch": Z_switch,
        "Z_switch_err": float(np.abs(Z_switch - hess_I(back.sol(s_end - t_switch))).max()),
        "s_end": s_end,
    }


def vanvleck_leg(jumps, rates, grad_I, saddle, well,
                 eps: float = 0.0001, s_max: float = 200.0,
                 rtol: float = 1e-09, atol: float = 1e-11, stop: float = 0.0002,
                 z_max: float = 1e+06):
    """phi(S) - phi(well) with the path from grad I but Hess I from the flow.

    `grad_I` is any callable c -> grad I(c) on a single point.  Taking it as an
    argument rather than a fitted field lets the same routine run on the gauge family,
    where I is known in closed form, so that a wrong answer can be blamed on the
    amplitude machinery or on the quasipotential fit but not on both at once.

    The observation this rests on.  The fitted quasipotential is excellent as a
    *function* -- at degree 10 on the collar the two branches agree on the barrier to
    5e-7 -- and perfectly adequate as a gradient, which is all the instanton path needs.
    It is bad at second derivatives: reading Hess I off the polynomial makes the
    predicted amplitude swing by 0.2 between consecutive degrees, on a quantity of size
    0.02.  That is not surprising.  Nothing in the fit controls curvature away from the
    two points where it is imposed, and the amplitude integrand is a trace of exactly
    that curvature, accumulated over sixty time units.

    So take the curvature from somewhere else.  Along a known path the Hessian of I
    obeys the linearised Hamiltonian flow: with [X; Y] a basis of the tangent space to
    the Lagrangian manifold,

        X' = H_pc X + H_pp Y,    Y' = -H_cc X - H_cp Y,    Hess I = Y X^{-1},

    started at the saddle from the invariant subspace, which is exact local data from
    the rates.  This is the linear form of the Riccati equation for Hess I, and unlike
    the polynomial it is anchored at the end of the path that matters and cannot
    oscillate.  It also yields det X, whose zeros are the caustics, so the assumption
    that there are none is checked rather than hoped for.

    The momentum is not integrated.  Integrating p is what destroyed the original
    attempt: backwards from the saddle the deterministic sheet p = 0 expands at |mu_s|
    while the path expands at mu_u, so for |mu_s| > mu_u any error transverse to the
    Lagrangian manifold outgrows the trajectory.  Setting p = grad I(c) algebraically
    from the fitted field removes that degree of freedom entirely -- there is nothing
    left to run away.
    """
    saddle = np.asarray(saddle, float)
    well = np.asarray(well, float)
    jumps = np.asarray(jumps, float)
    ham = JumpHamiltonian(jumps, rates)

    B = ham.jac_drift(saddle)
    Q0 = ham.Q0(saddle)
    Z0 = hessian_at_fixed_point(ham, saddle)

    ev, evec = np.linalg.eig(np.block([[B, Q0], [np.zeros((2, 2)), -B.T]]))
    mu_u = float(np.max(np.linalg.eigvals(B).real))
    v = evec[:, int(np.argmin(np.abs(ev + mu_u)))].real
    v = v[:2] / np.linalg.norm(v[:2])
    if v @ (well - saddle) < 0:
        v = -v

    # Pass one: the path, backwards from the saddle.  Only grad I enters, and the
    # fitted field is reliable there -- both branches agree on the barrier to 5e-7.
    def path_rhs(s, c):
        return -local_hamiltonian_data(jumps, rates, c, grad_I(c))[0]

    def hit(s, c):
        return float(np.linalg.norm(c - well) - stop)

    hit.terminal = True
    hit.direction = -1
    back = solve_ivp(path_rhs, (0.0, s_max), saddle + eps * v, method="DOP853",
                     rtol=rtol, atol=atol, events=hit, dense_output=True)
    if not back.t_events[0].size:
        return {"d_phi": np.nan, "reached": False, "caustic": False,
                "dist": float(np.linalg.norm(back.y[:, -1] - well)),
                "s_end": float(back.t[-1]), "max_abs_Z": np.nan}
    s_end = float(back.t[-1])

    # Pass two: the curvature and the amplitude, forwards along that path from the
    # well.  Direction is the whole point.  Linearised about the invariant manifold
    # the Riccati equation has spectrum {lambda_i + lambda_j} of the on-manifold flow,
    # which at the saddle is -spec(B) = {-0.22, +2.22}: running from the saddle to the
    # well one mode grows as e^{0.44 s}, and over the sixty units the descent takes
    # that is a factor of 1e12, which is why integrating Z out of the saddle blew up
    # in under two time units regardless of the fit.  Traversed the other way, along
    # the instanton as it physically runs, the same mode decays and the initial error
    # is forgotten.  The starting data is also better: at a well the Lagrangian
    # subspace selection is unambiguous, and phi(well) = 0 is the actual normalisation
    # rather than a guess.
    def fwd_rhs(t, y):
        c = back.sol(s_end - t)
        Z = np.array([[y[0], y[1]], [y[1], y[2]]])
        _, Q, Hpc, Hcc = local_hamiltonian_data(jumps, rates, c, grad_I(c))
        dZ = -(Hcc + Hpc.T @ Z + Z @ Hpc + Z @ Q @ Z)
        return np.array([dZ[0, 0], dZ[0, 1], dZ[1, 1],
                         -(np.trace(Hpc) + 0.5 * np.trace(Q @ Z))])

    def caustic(t, y):
        return float(z_max - np.abs(y[:3]).max())

    caustic.terminal = True
    caustic.direction = -1
    Zw = hessian_at_fixed_point(ham, well)
    fwd = solve_ivp(fwd_rhs, (0.0, s_end),
                    np.array([Zw[0, 0], Zw[0, 1], Zw[1, 1], 0.0]),
                    method="DOP853", rtol=rtol, atol=atol, events=caustic)

    Z_end = np.array([[fwd.y[0, -1], fwd.y[1, -1]], [fwd.y[1, -1], fwd.y[2, -1]]])
    return {
        "d_phi": float(fwd.y[-1, -1]),
        "reached": True,
        "caustic": bool(fwd.t_events[0].size),
        "dist": float(np.linalg.norm(back.y[:, -1] - well)),
        "s_end": s_end,
        "max_abs_Z": float(np.abs(fwd.y[:3]).max()),
        "Z_saddle_err": float(np.abs(Z_end - Z0).max()),
    }


def predict_vanvleck(tog: Toggle, degree_I: int = 10, n_grid: int = 46,
                     depth: float = 0.7, pin_saddle: bool = True, warp=None, **kw):
    """phi_lo - phi_hi from the rates alone, by the flow-propagated Hessian."""
    cls = tog.classify()
    if cls is None:
        raise ValueError("not bistable")
    lo, saddle, hi = cls
    ham = JumpHamiltonian(JUMPS_2D, tog.rate_list())
    legs, info = {}, {}
    for tag, (well, other) in (("lo", (lo, hi)), ("hi", (hi, lo))):
        pts = focused_points(tog, ham, well, saddle, other,
                             n_grid=n_grid, depth=depth)
        field, coef, inf = solve_hj_newton(tog, well, saddle, other, degree=degree_I,
                                           pts=pts, pin_saddle=pin_saddle, warp=warp)
        inf["barrier"] = float(field.value(coef, saddle[None, :])[0])
        legs[tag] = vanvleck_leg(JUMPS_2D, tog.rate_list(),
                                 lambda c, f=field, k=coef: f.grad(k, c[None, :])[0],
                                 saddle, well, **kw)
        info[tag] = inf
    return legs["hi"]["d_phi"] - legs["lo"]["d_phi"], legs, info


def predict(tog: Toggle, **kw):
    """phi_lo - phi_hi from the rates alone."""
    cls = tog.classify()
    if cls is None:
        raise ValueError("not bistable")
    lo, saddle, hi = cls
    branches = {"lo": solve_amplitude_branch(tog, lo, saddle, hi, **kw),
                "hi": solve_amplitude_branch(tog, hi, saddle, lo, **kw)}
    pred = branches["hi"]["phi_at_saddle"] - branches["lo"]["phi_at_saddle"]
    return pred, branches
