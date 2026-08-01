"""Calibration of the one-dimensional prefactor, locked in.

These tests pin three things that the multidimensional work depends on:

1.  The closed-form quasipotential of Falasco & Esposito Eq. (243) really is the
    integral of ln(r_-/r_+), so their formula and ours agree symbolically.
2.  The WKB amplitude carries a 1/sqrt(R_+ R_-), and with it the exact escape
    rate of a scaled chain matches
        A_inf = r_+(x_w) sqrt(I''(x_w) |I''(x_s)|) / (2 pi)
    with no power of V left over.
3.  Mass-action combinatorics shifts that prefactor by a computable constant
    factor, so the prefactor is *not* a functional of the macroscopic rates.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bd_chain import (
    fixed_points,
    mass_action_chain,
    scaled_chain,
    schlogl_rates,
)
from schlogl_bd import Schlogl

DMU, K2 = 5.0, 3.5


@pytest.fixture(scope="module")
def geometry():
    lo, saddle, hi = fixed_points(DMU, K2)
    return lo, saddle, hi


def test_the_model_is_bistable(geometry):
    lo, saddle, hi = geometry
    assert lo < saddle < hi
    rp, rm, _ = schlogl_rates(DMU, K2)
    for c in (lo, saddle, hi):
        assert rp(c) == pytest.approx(rm(c), rel=1e-10)


def test_falasco_esposito_closed_form_is_the_quasipotential(geometry):
    """Their Eq. (243) differentiates to ln(r_-/r_+), checked symbolically."""
    sympy = pytest.importorskip("sympy")
    c, dmu, k2 = sympy.symbols("c dmu k2", positive=True)
    e = sympy.exp(-dmu)
    I = (
        c * sympy.log(c * (1 + e * c ** 2) / ((1 / k2) * (1 + c ** 2)))
        - c
        + 2 * sympy.exp(dmu / 2) * sympy.atan(sympy.exp(-dmu / 2) * c)
        - 2 * sympy.atan(c)
    )
    want = sympy.log(k2 * (e * c ** 3 + c) / (c ** 2 + 1))
    assert sympy.simplify(sympy.diff(I, c) - want) == 0


def test_closed_form_barrier_matches_quadrature(geometry):
    lo, saddle, hi = geometry
    m = Schlogl(DMU, K2)
    for well in (lo, hi):
        num = quad(m.dI, well, saddle, epsabs=1e-13, epsrel=1e-13)[0]
        tag = "lo" if well == lo else "hi"
        assert m.barrier(tag) == pytest.approx(num, rel=1e-11, abs=1e-13)


def test_wkb_amplitude_is_one_over_sqrt_birth_times_death(geometry):
    """For the scaled chain the exact log pi converges onto the WKB form."""
    lo, saddle, hi = geometry
    ch = scaled_chain(DMU, K2)
    cs = np.array([lo, 0.8, 1.6, saddle])
    errs = []
    for V in (200, 800, 3200):
        lp = ch.log_pi(V, int(hi * V * 1.6) + 50)
        exact = np.array([lp[int(round(c * V))] - lp[int(round(lo * V))] for c in cs])
        errs.append(np.abs(exact - ch.log_pi_wkb(V, cs, lo)).max())
    assert errs[0] > errs[-1]
    assert errs[-1] < 0.001


def test_scaled_chain_prefactor_matches_the_asymptotic_formula(geometry):
    """A(V) -> r_+(x_w) sqrt(I''_w |I''_s|) / 2 pi, with no residual power of V."""
    lo, saddle, hi = geometry
    ch = scaled_chain(DMU, K2)
    dI = ch.barrier(lo, saddle)
    predicted = ch.prefactor_prediction(lo, saddle, to_saddle=False)
    ratios = []
    for V in (400, 1600, 6400):
        n_max = int(hi * V * 1.6) + 50
        logA = ch.log_prefactor(V, int(round(lo * V)), int(round(hi * V)), dI, n_max)
        ratios.append(np.exp(logA) / predicted)

    for r in ratios:
        assert r == pytest.approx(1.0, rel=0.002)


def test_stopping_at_the_saddle_costs_exactly_a_factor_two(geometry):
    """Only half the saddle peak is summed, so the rate doubles."""
    lo, saddle, hi = geometry
    ch = scaled_chain(DMU, K2)
    dI = ch.barrier(lo, saddle)
    n_max = int(hi * 6400 * 1.6) + 50
    to_saddle = ch.log_prefactor(6400, int(round(lo * 6400)), int(round(saddle * 6400)), dI, n_max)
    past = ch.log_prefactor(6400, int(round(lo * 6400)), int(round(hi * 6400)), dI, n_max)
    assert np.exp(to_saddle - past) == pytest.approx(2.0, rel=0.005)


def test_prefactor_is_not_a_functional_of_the_macroscopic_rates(geometry):
    """Same macroscopic limit, different prefactor -- and the shift is predictable.

    The mass-action and scaled chains have identical drift, identical
    quasipotential and identical barrier.  Their prefactors nonetheless differ by
    a constant factor, because expanding ln(R_+(n-1)/R_-(n)) in 1/V leaves terms
    that accumulate over the O(V) steps from well to saddle:

        Delta = int_{x_w}^{x_s} [ -c/r_+(c) + 3 k1 c^2 / r_-(c) ] dc.
    """
    lo, saddle, hi = geometry
    rp, rm, k1 = schlogl_rates(DMU, K2)
    predicted = quad(
        lambda c: -c / rp(c) + 3.0 * k1 * c ** 2 / rm(c), lo, saddle, epsabs=1e-13, epsrel=1e-13
    )[0]

    chS, chM = scaled_chain(DMU, K2), mass_action_chain(DMU, K2)
    dI = chS.barrier(lo, saddle)

    # identical barrier, to machine precision
    assert chM.barrier(lo, saddle) == pytest.approx(dI, rel=1e-12)

    measured = []
    for V in (6400, 25600, 102400):
        n_max = int(hi * V * 1.6) + 50
        args = (V, int(round(lo * V)), int(round(hi * V)), dI, n_max)
        measured.append(chM.log_prefactor(*args) - chS.log_prefactor(*args))

    assert measured[-1] == pytest.approx(predicted, abs=0.0001)
    # and it is not a small correction
    assert np.exp(measured[-1]) < 0.4
