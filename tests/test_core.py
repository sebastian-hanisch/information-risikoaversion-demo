"""Kern gegen Handrechnung (Mini-Fall in Brüchen, DEMO-PLAYBOOK §1b) und Zweige.

Mini-Fall: G = +6 (hoch) / −2 (niedrig), K = +1 sicher, P(hoch) = 1/2. Nutzen u(x) = 1 − b^x mit b = e^(−1/ρ); b ist ein Bruch, dann ist „welche Alternative hat den
kleineren Mittelwert M = E[b^x]“ in Brüchen exakt entscheidbar, nur die Zahlungsbereitschaften selbst (Logarithmen) sind Gleitkomma."""

import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import irv_core as K

G = (Fr(6), Fr(-2))
KK = Fr(1)
P = Fr(1, 2)


def mean_b(b, alt, w):
    """E[b^x] mit Gewichten w = (wH, wL); Exponenten ganzzahlig, Ergebnis ein exakter Bruch."""
    wh, wl = w
    return wh * b ** int(G[0]) + wl * b ** int(G[1]) if alt == "G" else (wh + wl) * b ** int(KK)


def test_expectation_value_hand_numbers(mini):
    """E(G) = 2, E(K) = 1; Hellsicht: bei hoch G (6), bei niedrig K (1): E_perf = 7/2, EVPI_EW = 3/2; Test a = 3/4: nach „−“ ist P(hoch) = 1/4, E(G) = 0 < 1: EVSI_EW = 1/2."""
    assert P * G[0] + (1 - P) * G[1] == 2
    assert P * 6 + (1 - P) * 1 == Fr(7, 2) and Fr(7, 2) - 2 == Fr(3, 2)
    v = K.case_values(mini, K.INF, 0.75)
    assert v.evpi_ew == pytest.approx(1.5, abs=1e-12) and v.evsi_ew == pytest.approx(0.5, abs=1e-12)
    assert v.k_ew == 0                                              # der Erwartungswert wählt G


def test_expectation_threshold_is_five_eighths(mini):
    """Nach „−“ gilt (1−a)·6 − 2a = 1 genau bei a = 5/8: Tests mit a = 5/8 und 3/5 sind wertlos, 0,64 nicht."""
    assert Fr(5, 8) * (-2) + (1 - Fr(5, 8)) * 6 == 1
    assert K.a_star(mini, K.INF) == pytest.approx(5 / 8, abs=1e-12)
    assert K.case_values(mini, K.INF, 5 / 8).evsi_ew == pytest.approx(0.0, abs=1e-12)
    assert K.case_values(mini, K.INF, 0.6).evsi_ew == pytest.approx(0.0, abs=1e-12)
    assert K.case_values(mini, K.INF, 0.64).evsi_ew > 1e-3


def test_strongly_risk_averse_b_one_half_exact_fractions_and_values(mini):
    """b = 1/2 (ρ = 1/ln 2): M_G = 257/128, M_K = 1/2, M_perf = 33/128; K gewinnt; EVPI_SÄ = log2(64/33) = 0,9556 < 3/2 exakt entschieden durch (64/33)² < 8."""
    b = Fr(1, 2)
    mg, mk, mp = mean_b(b, "G", (P, 1 - P)), mean_b(b, "K", (P, 1 - P)), P * b ** 6 + (1 - P) * b
    assert (mg, mk, mp) == (Fr(257, 128), Fr(1, 2), Fr(33, 128)) and mk < mg and mk / mp == Fr(64, 33) and Fr(64, 33) ** 2 < 8
    v = K.case_values(mini, 1.0 / math.log(2.0), 0.75)
    assert v.k_ce == 1                                                                    # der Risikoscheue nimmt K
    assert v.evpi_ce == pytest.approx(math.log2(64 / 33), abs=1e-12) and v.ratio == pytest.approx(0.637, abs=5e-4)
    assert v.evsi_ce == pytest.approx(0.0, abs=1e-12) and v.evsi_ew == pytest.approx(0.5, abs=1e-12)     # a = 3/4: wertlos für den Risikoscheuen, nicht für den Neutralen


def test_weakly_risk_averse_b_nine_tenths_exact_fractions_and_values(mini):
    """b = 9/10 (ρ = 9,49): G gewinnt noch; EVPI_SÄ = 1,9935 > 3/2 exakt entschieden durch (M_G/M_perf)² > (10/9)³; Test a = 3/5: EVSI_EW = 0, EVSI_SÄ = 0,291."""
    b = Fr(9, 10)
    mg, mk, mp = mean_b(b, "G", (P, 1 - P)), mean_b(b, "K", (P, 1 - P)), P * b ** 6 + (1 - P) * b
    assert mg < mk and (mg / mp) ** 2 > Fr(10, 9) ** 3
    rho = 1.0 / math.log(10 / 9)
    v = K.case_values(mini, rho, 0.6)
    assert v.k_ce == 0
    assert v.evpi_ce == pytest.approx(1.9935, abs=5e-5) and v.ratio == pytest.approx(1.329, abs=5e-4)
    assert v.evsi_ew == pytest.approx(0.0, abs=1e-12) and v.evsi_ce == pytest.approx(0.291, abs=5e-4)
    a = Fr(3, 5)
    minus = (P * (1 - a), (1 - P) * a)
    assert mean_b(b, "K", minus) < mean_b(b, "G", minus)                                 # nach „−“ gewinnt K: die Wahl ändert sich


def test_kipp_basis_of_the_mini_case(mini):
    """M_G = M_K bei b* = 0,8776, ρ* = 7,66; b = 1/2 liegt darunter, b = 9/10 darüber."""
    rs = K.rho_star(mini)
    assert rs == pytest.approx(7.6609, abs=5e-4) and math.exp(-1.0 / rs) == pytest.approx(0.8776, abs=5e-5)
    assert 1.0 / math.log(2.0) < rs < 1.0 / math.log(10 / 9)


def test_sure_alternative_chosen_by_expectation_value_mini_case():
    """P(hoch) = 1/4: E(G) = 0 < 1 = E(K), E_perf = 9/4, EVPI_EW = 5/4; EVPI_SÄ < 5/4 für drei b; Pr0 = 0, also EVPI_SÄ − EVPI_EW = −Pr_perf."""
    c = K.Case(6.0, -2.0, 1.0, 0.25)
    assert Fr(1, 4) * 6 + Fr(3, 4) * (-2) == 0 and Fr(1, 4) * 6 + Fr(3, 4) * 1 - 1 == Fr(5, 4)
    for b in (Fr(1, 2), Fr(9, 10), Fr(99, 100)):
        mk, mp = b, Fr(1, 4) * b ** 6 + Fr(3, 4) * b
        assert (mk / mp) ** 4 < b ** -5                                                  # EVPI_SÄ < 5/4, exakt
        v = K.case_values(c, 1.0 / math.log(1.0 / float(b)))
        assert v.pr0 == pytest.approx(0.0, abs=1e-12) and v.evpi_ce < 1.25
        assert v.evpi_ce - v.evpi_ew == pytest.approx(-v.pr_perf, abs=1e-12)


def test_capacity_case_values():
    c = K.CAPACITY
    assert (Fr(1, 2) * 200 + Fr(1, 2) * (-100), Fr(1, 2) * 200 + Fr(1, 2) * 30) == (50, 115) and Fr(115) - 50 == 65
    v = K.case_values(c, K.INF, 0.8)
    assert v.evpi_ew == pytest.approx(65.0, abs=1e-12) and v.evsi_ew == pytest.approx(35.0, abs=1e-12)
    assert Fr(200) * (1 - Fr(17, 30)) - 100 * Fr(17, 30) == 30                          # a* = 17/30: nach „−“ ist E(G) = 30
    assert K.a_star(c, K.INF) == pytest.approx(17 / 30, abs=1e-12)
    rs = K.rho_star(c)
    assert rs == pytest.approx(555.80, abs=5e-3)
    for rho, ref in ((20.0, 13.859), (150.0, 62.105), (300.0, 73.116), (1000.0, 72.600)):
        assert K.case_values(c, rho).evpi_ce == pytest.approx(ref, abs=5e-4)
    assert K.case_values(c, rs).evpi_ce == pytest.approx(78.526, abs=5e-4)


def test_dominated_cases_have_value_zero_for_every_rho():
    for case in (K.Case(200, 50, 30, 0.5), K.Case(10, 20, 30, 0.4), K.Case(30, 30, 30, 0.5)):
        assert case.dominated
        for rho in (2.0, 50.0, 1000.0, K.INF):
            v = K.case_values(case, rho, 0.9)
            assert abs(v.evpi_ce) < 1e-9 and abs(v.evsi_ce) < 1e-9 and abs(v.evpi_ew) < 1e-9


def test_values_vectorised_equals_scalar_calls():
    rng = np.random.default_rng(0)
    A = rng.integers(-50, 120, size=(30, 2, 2)).astype(float)
    p = rng.uniform(0.1, 0.9, 30)
    rho = rng.uniform(5, 400, 30)
    vec = K.values(p, A, rho, 0.8)
    for i in range(30):
        one = K.values(p[i:i + 1], A[i:i + 1], float(rho[i]), 0.8).at(0)
        assert vec.evpi_ce[i] == pytest.approx(one.evpi_ce, abs=1e-12) and vec.evsi_ce[i] == pytest.approx(one.evsi_ce, abs=1e-12)


def test_rho_array_with_infinite_entry_is_rejected():
    with pytest.raises(ValueError):
        K.values(np.array([0.5, 0.5]), np.zeros((2, 2, 2)), np.array([5.0, np.inf]))


def test_asymmetric_test_uses_sensitivity_and_specificity_separately():
    """Sensitivität 0,9, Spezifität 0,8, Vorab 0,45, +100/−60 gegen +5: EVPI_EW = 143/4, EVSI_EW = 973/40 (Handrechnung)."""
    c = K.Case(100.0, -60.0, 5.0, 0.45)
    p, A = c.arrays()
    v = K.values(p, A, K.INF, 0.9, 0.8).at(0)
    assert v.evpi_ew == pytest.approx(143 / 4, abs=1e-12) and v.evsi_ew == pytest.approx(973 / 40, abs=1e-12)
