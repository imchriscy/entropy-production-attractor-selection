"""The basis may be built in a warped coordinate, and doing so is exact.

A monomial basis converges only inside the domain of analyticity of what it is asked
to represent.  A Hill coefficient of 3/2 puts a branch point of a_1/(1 + y^{3/2}) at
y = 0, and the second toggle network has a well at y = 0.154 with a collocation region
0.73 wide in y, so the basis there is formally divergent -- a ratio of 4.7, against
0.63 for the same branch of the first network.  Building the polynomial in v = sqrt(y)
turns that rate into a_1/(1 + v^3), moves the nearest singularity out to 0.87, and
brings the ratio to 0.63, matching the network that works.

Two things have to hold for that to be worth anything: the change of variable must be
carried exactly, and switching it off must leave every previous number untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from amplitude_pde import (_monomial_gradients, _monomial_hessians,  # noqa: E402
                          basis_scale)
from toggle_hj import PolyField, PowerWarp  # noqa: E402

PTS = np.array([[1.9, 0.155], [1.2, 0.80], [0.5, 2.10], [1.5, 0.35]])
CENTRE = np.array([1.90811, 0.15432])
WARPS = [None, PowerWarp(0.5, axis=1), PowerWarp(2.0, axis=1),
         PowerWarp(0.5, axis=0)]


def _field_and_coef(warp, degree=6, seed=0):
    f = PolyField(degree, CENTRE, scale=1.087, warp=warp)
    return f, np.random.default_rng(seed).normal(size=f.n)


@pytest.mark.parametrize("warp", WARPS)
def test_gradient_matches_finite_differences(warp):
    f, coef = _field_and_coef(warp)
    h = 1e-06
    g_fd = np.zeros((len(PTS), 2))
    for k in range(2):
        e = np.zeros(2)
        e[k] = h
        g_fd[:, k] = (f.value(coef, PTS + e) - f.value(coef, PTS - e)) / (2 * h)
    g = f.grad(coef, PTS)
    assert np.abs(g - g_fd).max() / np.abs(g).max() < 1e-06


@pytest.mark.parametrize("warp", WARPS)
def test_hessian_converges_at_second_order(warp):
    """The gap must fall by about a hundred when the step falls by ten."""
    f, coef = _field_and_coef(warp)
    H = f.hess(coef, PTS)
    errs = []
    for h in (1e-03, 1e-04):
        H_fd = np.zeros((len(PTS), 2, 2))
        for k in range(2):
            for l in range(2):
                ek, el = np.zeros(2), np.zeros(2)
                ek[k] = h
                el[l] = h
                H_fd[:, k, l] = (f.value(coef, PTS + ek + el)
                                 - f.value(coef, PTS + ek - el)
                                 - f.value(coef, PTS - ek + el)
                                 + f.value(coef, PTS - ek - el)) / (4 * h * h)
        errs.append(float(np.abs(H - H_fd).max()) / float(np.abs(H).max()))
    assert errs[0] < 1e-04
    assert errs[1] < errs[0] / 20.0


@pytest.mark.parametrize("warp", WARPS)
def test_monomial_helpers_agree_with_the_field(warp):
    """The Newton solve builds its Jacobian from these; they must be the same map."""
    f, coef = _field_and_coef(warp)
    G = _monomial_gradients(f, PTS)
    Hm = _monomial_hessians(f, PTS)
    g, H = f.grad(coef, PTS), f.hess(coef, PTS)
    assert np.abs(np.einsum("k,nki->ni", coef, G) - g).max() \
        / np.abs(g).max() < 1e-12
    assert np.abs(np.einsum("k,nkij->nij", coef, Hm) - H).max() \
        / np.abs(H).max() < 1e-12


def test_switching_the_warp_off_changes_nothing():
    """The default path has to be the arithmetic that produced the stored results."""
    f0, coef = _field_and_coef(None)
    u = (PTS - CENTRE) / 1.087
    val = sum(coef[k] * u[:, 0] ** i * u[:, 1] ** j
              for k, (i, j) in enumerate(f0.P))
    assert np.abs(f0.value(coef, PTS) - val).max() == 0.0
    assert basis_scale([1.0, 2.0], [2.0, 4.0]) == pytest.approx(
        float(np.hypot(1.0, 2.0)), abs=0.0)


def test_poles_are_on_the_principal_branch():
    """u^n = -1 has fewer solutions than an unfiltered enumeration produces.

    For n = 3/2 the arguments 2 pi k + pi over n run outside (-pi, pi] for every k but
    two, and an enumeration that keeps ceil(n) of them puts a pole at u = 1, between
    the wells, which reads as a divergent basis on a branch that is fine.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    from network2_basis import nearest_singularity, poles_of
    for n, expect in ((1.5, {-120, 120}), (3.0, {-60, 60, 180}),
                      (4.0, {-135, -45, 45, 135})):
        got = {round(float(np.degrees(np.angle(p)))) for p in poles_of(n)}
        assert got == expect
        assert all(abs(abs(p) - 1.0) < 1e-12 for p in poles_of(n))
    # a non-integer exponent branches at the origin, and for a well near the axis that
    # is the nearest singularity by far
    assert nearest_singularity(0.15432, 1.5) == pytest.approx(0.15432)
    # an integer one does not
    assert nearest_singularity(0.28851, 2.0) > 1.0


def test_sqrt_warp_moves_the_singularity_out():
    """The whole point: the ratio that decides convergence drops below one."""
    # network 2, upper well and saddle
    well, saddle = np.array([1.90811, 0.15432]), np.array([1.10362, 0.88586])
    # in y, the branch point of a1/(1+y^{3/2}) sits at the origin
    reach_y = abs(saddle[1] - well[1])
    assert reach_y / well[1] > 4.0
    # in v = sqrt(y), the rate is a1/(1+v^3) and the poles are at |v| = 1
    warp = PowerWarp(0.5, axis=1)
    v_well = float(warp.z(well[None, :])[0, 1])
    v_saddle = float(warp.z(saddle[None, :])[0, 1])
    nearest = abs(complex(v_well, 0.0) - complex(np.cos(np.pi / 3),
                                                np.sin(np.pi / 3)))
    assert abs(v_saddle - v_well) / nearest < 0.7
