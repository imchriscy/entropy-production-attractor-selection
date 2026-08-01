"""The next-order WKB transport equation for a lattice jump process, and its test.

Derivation.  Write the stationary law as pi(m) = exp(-V I(c) + phi(c)) with
c = m / V, and substitute into the master equation

    0 = sum_r [ W_r(m - nu_r) pi(m - nu_r) - W_r(m) pi(m) ],   W_r(m) = V w_r(m/V).

Expanding both the rates and the exponent in powers of 1/V,

    pi(m - nu_r) = pi(m) exp( nu_r.grad I - [nu_r^T Hess(I) nu_r / 2 + nu_r.grad phi] / V + ... )
    W_r(m - nu_r) = V w_r - nu_r.grad w_r + ...

and dividing by V pi(m), the leading order reproduces the stationary
Hamilton-Jacobi equation

    H(c, grad I) = sum_r w_r (exp(nu_r.grad I) - 1) = 0,

while the 1/V order gives a first-order linear PDE for the amplitude,

    b . grad phi = - div b + (1/2) Tr(Q Hess(I)),

    b(c) = sum_r w_r e^{nu_r.grad I} nu_r        = grad_p H(c, grad I)
    Q(c) = sum_r w_r e^{nu_r.grad I} nu_r nu_r^T = grad_p^2 H(c, grad I).

Two things are worth naming.  First, b is the instanton velocity field, so the
equation is solved by integrating along instantons -- the characteristics are the
escape paths themselves.  Second, the combination on the right is what plays the
role of the phase-space contraction rate in the Langevin theory: -div b is the
usual contraction of the characteristic flow, and (1/2) Tr(Q Hess I) is the
jump-process replacement for the (1/2) Tr(D Hess I) that appears with Gaussian
noise -- with the crucial difference that Q is evaluated at momentum grad I
rather than at p = 0, so it feels the exponential tilt e^{nu_r.grad I} and is
*not* the diffusion matrix of the Gaussian approximation.

Test.  Nothing above is trusted on paper.  `residual_on_lattice` takes the
numerically exact pi from a lattice solve, forms phi = log pi + V I, and evaluates
the residual of the PDE by finite differences.  The residual has to vanish as
V grows; if the derivation were wrong it would converge to something nonzero.
"""

from __future__ import annotations

import numpy as np


def instanton_field(jumps, rates, gradI, c):
    """b = sum_r w_r e^{nu.gradI} nu and Q = sum_r w_r e^{nu.gradI} nu nu^T."""
    c = np.atleast_2d(c)
    n, d = c.shape
    b = np.zeros((n, d))
    Q = np.zeros((n, d, d))
    for nu, rate in zip(jumps, rates):
        nuf = np.asarray(nu, dtype=float)
        tilt = np.asarray(rate(c), dtype=float) * np.exp(gradI @ nuf)
        b += tilt[:, None] * nuf
        Q += tilt[:, None, None] * np.outer(nuf, nuf)[None, :, :]
    return b, Q


def divergence_b(jumps, rates, grad_fn, c, h=1e-05):
    """div b, by central differences on the smooth fields (not on the lattice)."""
    c = np.atleast_2d(c)
    out = np.zeros(c.shape[0])
    for k in range(c.shape[1]):
        cp, cm = c.copy(), c.copy()
        cp[:, k] += h
        cm[:, k] -= h
        bp, _ = instanton_field(jumps, rates, grad_fn(cp), cp)
        bm, _ = instanton_field(jumps, rates, grad_fn(cm), cm)
        out += (bp[:, k] - bm[:, k]) / (2 * h)
    return out


def transport_rhs(jumps, rates, grad_fn, hess_fn, c):
    """- div b + (1/2) Tr(Q Hess I)."""
    c = np.atleast_2d(c)
    _, Q = instanton_field(jumps, rates, grad_fn(c), c)
    Hs = hess_fn(c)
    return -divergence_b(jumps, rates, grad_fn, c) + 0.5 * np.einsum("nij,nij->n", Q, Hs)


def residual_on_lattice(jp, V, pi, pot, jumps, rates, margin=3, mass_cut=1e-09):
    """RMS residual of the transport PDE, using the exact pi from a lattice solve.

    phi = log pi + V I is read off the lattice, its gradient is taken by central
    differences in lattice units, and the residual b.grad phi + div b
    - Tr(Q Hess I)/2 is reported over the region carrying appreciable mass and
    sitting `margin` sites away from the box edge.
    """
    shape = jp.shape
    m = jp.coords()
    c = m / V
    phi = np.log(np.maximum(pi, 1e-300)) + V * pot.I(c)
    P = phi.reshape(shape)
    W = pi.reshape(shape)

    interior = tuple(slice(margin, s - margin) for s in shape)
    gx = (P[margin + 1:shape[0] - margin + 1, interior[1]]
          - P[margin - 1:shape[0] - margin - 1, interior[1]]) / 2.0 * V
    gy = (P[interior[0], margin + 1:shape[1] - margin + 1]
          - P[interior[0], margin - 1:shape[1] - margin - 1]) / 2.0 * V
    grad_phi = np.stack([gx.ravel(), gy.ravel()], axis=1)

    c_in = np.stack(np.meshgrid(*[np.arange(o + margin, o + s - margin)
                                  for o, s in zip(jp.origin, shape)],
                                indexing="ij"), axis=-1).reshape(-1, 2) / V

    b, Q = instanton_field(jumps, rates, pot.grad(c_in), c_in)
    rhs = transport_rhs(jumps, rates, pot.grad, lambda z: hessian_of(pot, z), c_in)
    res = np.einsum("ni,ni->n", b, grad_phi) - rhs

    w = W[interior].ravel()
    keep = w > w.max() * mass_cut
    scale = np.maximum(np.abs(rhs[keep]).mean(), 1e-12)
    return float(np.sqrt(np.mean(res[keep] ** 2))), float(scale), int(keep.sum())


def hessian_of(pot, c):
    """Hessian of the TiltedQuartic, in closed form."""
    c = np.atleast_2d(np.asarray(c, dtype=float))
    u = c[:, 0] - pot.m
    n = c.shape[0]
    Hs = np.zeros((n, 2, 2))
    Hs[:, 0, 0] = pot.A * (3.0 * u ** 2 - pot.w ** 2)
    Hs[:, 1, 1] = pot.B
    return Hs
