import math

import numpy as np
import pytest

from spin_crossing_mlp import constants as C
from spin_crossing_mlp import rate

SYMBOLS = ["Fe", "C", "O", "C", "O"]


def _simpson_hop_probability(c, n=400000, tmax=8.0):
    t = np.linspace(0.0, tmax, n + 1)
    f = np.zeros_like(t)
    tt = t[1:]
    f[1:] = 2.0 * tt * np.exp(-tt * tt) * (-np.expm1(-2.0 * c / tt))
    w = np.ones(n + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return float(np.sum(w * f) * (tmax / n) / 3.0)


@pytest.mark.parametrize("c", [1e-3, 3e-2, 0.3, 1.0, 5.0])
def test_hop_probability_matches_an_independent_quadrature(c):
    assert rate.hop_probability(c) == pytest.approx(_simpson_hop_probability(c), rel=1e-7)


def test_hop_probability_limits_and_shapes():
    c = 1e-6
    assert rate.hop_probability(c) == pytest.approx(2.0 * math.sqrt(math.pi) * c, rel=1e-4)
    assert rate.hop_probability(1e3) == pytest.approx(1.0, abs=1e-6)
    arr = rate.hop_probability(np.array([[0.1, 0.2], [0.3, 0.4]]))
    assert arr.shape == (2, 2) and np.all(np.diff(arr.reshape(-1)) > 0)
    with pytest.raises(ValueError):
        rate.hop_probability(0.0)


def test_hop_weight_tends_to_the_weak_coupling_constant():
    k = rate.weak_coupling_hop_weight()
    g_large = rate.coupling_parameter(1.0) / 1e-6                # c(g) = c(1) / g = 1e-6
    assert rate.coupling_parameter(g_large) == pytest.approx(1e-6, rel=1e-12)
    assert rate.hop_weight(g_large) == pytest.approx(k, rel=1e-4)
    g_small = rate.coupling_parameter(1.0) / 30.0                 # c = 30: strong coupling, phi ~ g
    assert rate.hop_weight(g_small) == pytest.approx(g_small, rel=1e-3)


def test_numbers_printed_in_the_paper():
    assert rate.beta(300.0) == pytest.approx(1.677398, abs=5e-7)
    assert rate.restraint_line_constant() == pytest.approx(2.329, abs=5e-4)
    assert rate.factor_of_two_shift() == pytest.approx(0.413, abs=5e-4)


def test_mass_weighted_norm():
    grad = np.zeros((5, 3))
    grad[1] = [0.0, 0.0, 0.01]
    expect = 0.01 / math.sqrt(C.MASSES_AMU["C"] * C.AMU_TO_ME)
    assert rate.mass_weighted_norm(grad, SYMBOLS) == pytest.approx(expect, rel=1e-14)
    with pytest.raises(ValueError):
        rate.mass_weighted_norm(grad, SYMBOLS[:4])


def _frame(seed):
    rng = np.random.default_rng(seed)
    gS = rng.normal(scale=0.02, size=(5, 3))
    gT = rng.normal(scale=0.02, size=(5, 3))
    return -100.0, -100.0, gS, gT


def test_tpbe_weight_is_phi_when_ml_equals_tpbe_on_the_seam():
    eS, eT, gS, gT = _frame(1)
    au_to_ev_ang = C.HARTREE_TO_EV / C.BOHR_TO_ANG
    e_ml_ev = 0.5 * (eS + eT) * C.HARTREE_TO_EV
    out = rate.tpbe_frame_weight(eS, eT, gS, gT, e_ml_ev, (gS - gT) * au_to_ev_ang, SYMBOLS)
    assert out["J"] == pytest.approx(1.0, rel=1e-9)
    assert out["e_proj_minus_ml_kcal"] == pytest.approx(0.0, abs=1e-9)
    assert out["weight"] == pytest.approx(out["phi_tpbe"], rel=1e-9)
    assert out["phi_tpbe"] == pytest.approx(rate.hop_weight(rate.mass_weighted_norm(gS - gT, SYMBOLS)))


def test_tpbe_weight_projection_follows_lambda():
    eS, eT, gS, gT = _frame(2)
    eS = eT + 1.0 / C.HARTREE_TO_KCAL                             # gap 1 kcal/mol
    au_to_ev_ang = C.HARTREE_TO_EV / C.BOHR_TO_ANG
    e_ml_ev = 0.5 * (eS + eT) * C.HARTREE_TO_EV
    out = rate.tpbe_frame_weight(eS, eT, gS, gT, e_ml_ev, (gS - gT) * au_to_ev_ang, SYMBOLS)
    gd, gm = (gS - gT).reshape(-1), 0.5 * (gS + gT).reshape(-1)
    lam = float(gm @ gd) / float(gd @ gd)
    assert out["lambda_tpbe"] == pytest.approx(lam, rel=1e-12)
    assert out["e_proj_minus_ml_kcal"] == pytest.approx(-lam * 1.0, rel=1e-9)
    b = rate.beta()
    assert out["weight"] == pytest.approx(math.exp(b * lam) * out["phi_tpbe"], rel=1e-9)


def test_ml_frame_term_on_the_seam_is_phi():
    _eS, _eT, gS, gT = _frame(3)
    au_to_ev_ang = C.HARTREE_TO_EV / C.BOHR_TO_ANG
    grad_gap = (gS - gT) * au_to_ev_ang
    grad_e = 0.5 * (gS + gT) * au_to_ev_ang
    term = rate.ml_frame_term(0.0, grad_gap, grad_e, SYMBOLS)
    assert term == pytest.approx(rate.hop_weight(rate.mass_weighted_norm(gS - gT, SYMBOLS)), rel=1e-9)


def test_bin_weights_chain():
    N = rate.bin_weights([100, 100, 200], [0, 40, 50], [20, 25, 0], [50, 50, 100])
    # Z = [1, (20/100)/(40/100) = 0.5, 0.5 * (25/100)/(50/200) = 0.5]; N = Z x in-bin fraction
    assert np.allclose(N, [0.5, 0.25, 0.25])
    with pytest.raises(ValueError):
        rate.bin_weights([100, 100], [0, 0], [20, 0], [50, 50])


def test_tpbe_bin_term_weights_replicas_by_saved_frames():
    U = rate.tpbe_bin_term([1.0, 3.0, 5.0], ["a", "a", "b"], {"a": 10, "b": 30, "c": 99})
    assert U == pytest.approx((10 * 2.0 + 30 * 5.0) / 40.0)


def test_rate_ratio_and_shares():
    out = rate.rate_ratio([1.0, 2.0], [0.5, 1.0], [0.5, 1.0])
    assert out["R"] == pytest.approx(1.0) and np.allclose(out["R_b"], 1.0)
    out = rate.rate_ratio([1.0, 1.0], [1.0, 3.0], [2.0, 2.0])
    assert out["R"] == pytest.approx(1.0)
    assert np.allclose(out["R_b"], [0.5, 1.5])
    assert np.allclose(out["pi_b"], [0.25, 0.75]) and np.allclose(out["tau_b"], [0.5, 0.5])
    assert out["R"] == pytest.approx(float(np.sum(out["R_b"] * out["tau_b"])))


def test_kish_ess():
    assert rate.kish_ess([1.0, 1.0, 1.0, 1.0]) == pytest.approx(4.0)
    assert rate.kish_ess([1.0, 0.0, 0.0]) == pytest.approx(1.0)
