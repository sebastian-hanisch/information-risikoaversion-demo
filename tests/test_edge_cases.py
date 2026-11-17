"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12)."""

import math

import numpy as np
import pytest

import irv_core as K
import irv_evaluation as ev


def test_prior_zero_and_one_give_value_zero_and_no_threshold():
    for p in (0.0, 1.0):
        case = K.Case(200.0, -100.0, 30.0, p)
        for rho in (20.0, 555.8, K.INF):
            v = K.case_values(case, rho, 0.9)
            assert abs(v.evpi_ce) < 1e-9 and abs(v.evsi_ce) < 1e-9 and abs(v.evpi_ew) < 1e-9
        assert K.a_star(case, 100.0) is None and K.rho_star(case) is None


def test_test_accuracy_one_half_and_one():
    c = K.CAPACITY
    assert K.case_values(c, 100.0, 0.5).evsi_ce == pytest.approx(0.0, abs=1e-12)
    v = K.case_values(c, 100.0, 1.0)
    assert v.evsi_ce == pytest.approx(v.evpi_ce, abs=1e-9)


def test_small_rho_does_not_overflow_with_large_payoffs():
    """ρ = 1 mit Auszahlungen bis 500 GE: e^(500) wäre 1,4e217; mit der Verschiebung um die kleinste Auszahlung bleibt alles endlich."""
    case = K.Case(500.0, -300.0, 30.0, 0.5)
    v = K.case_values(case, 1.0, 0.8)
    assert all(math.isfinite(x) for x in (v.evpi_ce, v.evsi_ce, v.c0, v.cperf, v.ctest))
    assert v.evpi_ce >= -1e-9


def test_very_large_rho_gives_the_expectation_value():
    assert K.case_values(K.CAPACITY, 1e7).evpi_ce == pytest.approx(65.0, abs=1e-2)
    assert K.case_values(K.CAPACITY, 1e7).evsi_ce == pytest.approx(35.0, abs=1e-1)


def test_rho_exactly_at_the_kipp_point_has_no_jump_and_no_division_by_zero():
    rs = K.rho_star(K.CAPACITY)
    v = K.case_values(K.CAPACITY, rs, 0.8)
    left, right = K.case_values(K.CAPACITY, rs * (1 - 1e-9), 0.8), K.case_values(K.CAPACITY, rs * (1 + 1e-9), 0.8)
    assert v.evpi_ce == pytest.approx(78.526, abs=5e-4) and abs(left.evpi_ce - right.evpi_ce) < 1e-6
    assert K.a_star(K.CAPACITY, rs) == pytest.approx(0.5, abs=1e-6)            # dort ändert jeder Test mit a > 1/2 die Wahl


def test_equal_payoffs_and_identical_alternatives():
    same = K.Case(30.0, 30.0, 30.0, 0.5)
    assert K.case_values(same, 50.0).evpi_ce == pytest.approx(0.0, abs=1e-12)
    p = np.array([0.4])
    A = np.array([[[10.0, -5.0], [10.0, -5.0]]])
    v = K.values(p, A, 40.0, 0.8)
    assert v.evpi_ce[0] == pytest.approx(0.0, abs=1e-12) and v.evpi_ew[0] == pytest.approx(0.0, abs=1e-12)        # zwei gleiche Alternativen: Gleichheit zählt als dominiert
    assert K.dominated_mask(A)[0]


def test_g_pays_more_in_the_low_state_is_normalised_by_relabelling():
    """G zahlt bei „niedrig“ mehr als bei „hoch“: dieselben Werte wie nach Umbenennen der Zustände (der Test ist symmetrisch); a*(ρ) ist definiert."""
    a = K.Case(-100.0, 200.0, 30.0, 0.7)
    b = K.Case(200.0, -100.0, 30.0, 0.3)
    n = a.normalised()
    assert (n.gh, n.gl, n.c) == (b.gh, b.gl, b.c) and n.p == pytest.approx(b.p, abs=1e-15)
    assert K.case_values(a, 100.0, 0.8).evpi_ce == pytest.approx(K.case_values(b, 100.0, 0.8).evpi_ce, abs=1e-9)
    assert K.a_star(a, 100.0) == pytest.approx(K.a_star(b, 100.0), abs=1e-12)


def test_prior_exactly_at_the_switch_probability_needs_only_a_better_than_chance():
    """Ist das Vorab genau die Schwelle q*(ρ), so ist die Wahl indifferent: a* = 1/2."""
    rho = 100.0
    q = K.switch_prob(K.Case(200.0, -100.0, 30.0, 0.5), rho)
    assert K.a_star(K.Case(200.0, -100.0, 30.0, q), rho) == pytest.approx(0.5, abs=1e-9)


def test_exactly_zero_values_use_the_tolerance_and_nothing_is_negative():
    v = K.case_values(K.CAPACITY, 20.0, 0.8)
    assert v.evsi_ce == pytest.approx(0.0, abs=K.TOL) and v.evsi_ew > 30.0
    p, A = K.CAPACITY.arrays()
    vv = K.values(np.repeat(p, 50), np.repeat(A, 50, axis=0), np.linspace(1.0, 5000.0, 50), 0.8)
    assert vv.evpi_ce.min() >= -1e-9 and vv.evsi_ce.min() >= -1e-9


def test_dominated_problem_gives_no_ratio_and_no_division_by_zero():
    case = K.Case(200.0, 50.0, 30.0, 0.5)
    v = K.case_values(case, 50.0)
    assert v.evpi_ew == 0 and math.isnan(v.ratio)
    s = ev.Settings(gh=200.0, gl=50.0, c=30.0)
    an = ev.analyse_case(s)
    assert an.crossings == () and an.rho_star is None and an.a_star_now is None and np.all(np.isnan(an.ratio_curve))
    oc = ev.analyse_over_c(s)
    assert np.all(np.isfinite(oc.evpi_ce))


def test_random_analysis_with_the_smallest_sample():
    res = ev.analyse_random(ev.Settings(n_prob=1000))
    assert res.stats.n == 1000 and 0 < res.stats.n_nd < 1000
