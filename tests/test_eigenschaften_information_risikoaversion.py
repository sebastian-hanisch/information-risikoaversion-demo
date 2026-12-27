"""Eigenschaftstests (ORACLE-PLAYBOOK §5.2): Aussagen, die für das Verfahren gelten müssen, ohne das richtige Ergebnis zu kennen.

Je Eigenschaft 20 bis 50 Zufallsinstanzen mit festem Zufalls-Seed plus Randfälle. Jede Eigenschaft ist eine belegte Aussage über **Exponentialnutzen, zwei Alternativen, zwei
Zustände, symmetrischen Test** (die Delta-Eigenschaft gilt nur dort), nicht über jede Nutzenfunktion."""

import numpy as np
import pytest

import irv_core as K
import irv_evaluation as ev
import irv_scenario as S


def problems(n=300, seed=21, dist="G1"):
    return S.draw(dist, n, seed)


def test_decomposition_is_an_identity_for_evpi_and_evsi():
    p, A = problems()
    for rho in (3.0, 20.0, 50.0, 100.0, 300.0, 5000.0):
        v, ve = K.values(p, A, rho, 0.8), K.values(p, A, K.INF, 0.8)
        assert np.abs((v.evpi_ce - ve.evpi_ew) - (v.pr0 - v.pr_perf)).max() < 1e-9
        assert np.abs((v.evsi_ce - ve.evsi_ew) - (v.pr0 - v.pr_test)).max() < 1e-9
        assert v.pr0.min() > -1e-9 and v.pr_perf.min() > -1e-9 and v.pr_test.min() > -1e-9          # Jensen: Risikoprämien nicht negativ


def test_value_ordering_evpi_ge_evsi_ge_zero_in_both_measures():
    for dist in ("G1", "G3", "G5"):
        p, A = problems(400, 5, dist)
        for rho in (10.0, 80.0, 1000.0, K.INF):
            v = K.values(p, A, rho, 0.7)
            assert (v.evpi_ce - v.evsi_ce).min() > -1e-9 and v.evsi_ce.min() > -1e-9
            assert (v.evpi_ew - v.evsi_ew).min() > -1e-9 and v.evsi_ew.min() > -1e-9


def test_adding_a_constant_to_all_payoffs_changes_no_value():
    """Delta-Eigenschaft des Exponentialnutzens: die Werte der Information hängen nicht am Vermögen."""
    p, A = problems(200, 3)
    for shift in (-500.0, 37.5, 4000.0):
        for rho in (20.0, 300.0):
            a, b = K.values(p, A, rho, 0.8), K.values(p, A + shift, rho, 0.8)
            assert np.abs(a.evpi_ce - b.evpi_ce).max() < 1e-9 and np.abs(a.evsi_ce - b.evsi_ce).max() < 1e-9


def test_scale_law_payoffs_and_rho_times_s_give_values_times_s_and_the_same_counts():
    p, A = problems(300, 4)
    nd = ~K.dominated_mask(A)
    for s in (2.0, 0.1, 7.0):
        a, b = K.values(p, A, 50.0, 0.8), K.values(p, A * s, 50.0 * s, 0.8)
        assert np.abs(b.evpi_ce - s * a.evpi_ce).max() < 1e-9 * max(1.0, s) * 300
        ea, eb = K.values(p, A, K.INF, 0.8), K.values(p, A * s, K.INF, 0.8)
        assert int((((a.evpi_ce - ea.evpi_ew) > K.TOL) & nd).sum()) == int((((b.evpi_ce - eb.evpi_ew) > K.TOL * s) & nd).sum())


def test_swapping_alternatives_or_relabelling_states_changes_no_value():
    p, A = problems(200, 6)
    base = K.values(p, A, 40.0, 0.75)
    swap_alt = K.values(p, A[:, ::-1, :], 40.0, 0.75)
    swap_state = K.values(1.0 - p, A[:, :, ::-1], 40.0, 0.75)                 # der Test ist symmetrisch: Umbenennen von „hoch“ und „niedrig“ ändert nichts
    for other in (swap_alt, swap_state):
        assert np.abs(base.evpi_ce - other.evpi_ce).max() < 1e-9 and np.abs(base.evsi_ce - other.evsi_ce).max() < 1e-9
        assert np.abs(base.evpi_ew - other.evpi_ew).max() < 1e-9 and np.abs(base.evsi_ew - other.evsi_ew).max() < 1e-9
    assert np.array_equal(base.k_ce, 1 - swap_alt.k_ce) or np.mean(base.k_ce == 1 - swap_alt.k_ce) > 0.99          # Gleichstände wählen die kleinere Nummer


def test_dominated_problems_have_value_zero_for_every_rho():
    p, A = problems(600, 8)
    dom = K.dominated_mask(A)
    assert dom.sum() > 100                                                      # die Ziehung enthält dominierte Probleme (rund die Hälfte)
    for rho in (5.0, 80.0, 2000.0, K.INF):
        v = K.values(p, A, rho, 0.9)
        assert np.abs(v.evpi_ce[dom]).max() < 1e-9 and np.abs(v.evsi_ce[dom]).max() < 1e-9 and np.abs(v.evpi_ew[dom]).max() < 1e-9


def test_large_rho_approaches_the_expectation_value_with_the_variance_correction():
    """EVPI_SÄ − EVPI_EW ≈ (Var_ohne − Var_mit)/(2ρ) im Kapazitätsfall (Var_ohne = 22 500, Var_mit = 7 225); bei ρ = 1e5 auf 1 %."""
    for rho in (1e4, 1e5):
        d = K.case_values(K.CAPACITY, rho).evpi_ce - 65.0
        assert d == pytest.approx((22500.0 - 7225.0) / (2 * rho), rel=0.01)
    assert K.case_values(K.CAPACITY, 1e7).evpi_ce == pytest.approx(65.0, abs=1e-2)


def test_with_a_sure_expectation_choice_the_ratio_is_at_most_one_and_grows_with_rho():
    """P(hoch) = 0,2: E(G) = −40 < 30, der Erwartungswert wählt die sichere Alternative; Raster 3000 Punkte ρ = 1 bis 1e6 (nur dieses Raster)."""
    case = K.Case(200.0, -100.0, 30.0, 0.2)
    grid = np.exp(np.linspace(0.0, np.log(1e6), 3000))
    ratio = K.curve(case, grid).evpi_ce / K.case_values(case, K.INF).evpi_ew
    assert ratio.max() <= 1.0 + 1e-12 and np.all(np.diff(ratio) >= -1e-12)
    assert K.case_values(case, 5.0).evpi_ce / 34.0 == pytest.approx(0.033, abs=5e-4) and K.case_values(case, 1e5).evpi_ce / 34.0 == pytest.approx(0.9993, abs=5e-5)


def test_sure_expectation_choice_never_gives_a_larger_value_in_random_g4_problems():
    """Hinreichend, nicht notwendig: bei zwei riskanten Alternativen gibt es Probleme mit größerem Wert auch dann, wenn die vom Erwartungswert gewählte die kleinere Varianz hat."""
    p, A = problems(3000, 9, "G4")
    nd = ~K.dominated_mask(A)
    ve = K.values(p, A, K.INF, 0.8)
    rows = np.arange(len(p))
    sure = (A[rows, ve.k_ew, 0] == A[rows, ve.k_ew, 1]) & nd
    assert sure.sum() > 100
    for rho in (10.0, 50.0, 300.0, 1000.0):
        v = K.values(p, A, rho, 0.8)
        assert int((((v.evpi_ce - ve.evpi_ew) > K.TOL) & sure).sum()) == 0
    p1, A1 = problems(3000, 9, "G1")
    nd1 = ~K.dominated_mask(A1)
    v1, e1 = K.values(p1, A1, 50.0, 0.8), K.values(p1, A1, K.INF, 0.8)
    vh = p1 * (1 - p1)
    var = np.stack([vh * (A1[:, k, 0] - A1[:, k, 1]) ** 2 for k in (0, 1)], axis=1)
    r1 = np.arange(len(p1))
    sel = nd1 & (var[r1, e1.k_ew] < var[r1, 1 - e1.k_ew])
    assert int((((v1.evpi_ce - e1.evpi_ew) > K.TOL) & sel).sum()) > 0


def test_maximum_over_the_sure_payoff_is_at_the_certainty_equivalent_of_g():
    """EVPI_SÄ(c) hat sein Maximum bei c = CE(G) (Raster der Weite 0,5, drei ρ); EVPI_EW bei c = E(G)."""
    cs = np.arange(-150.0, 200.5, 0.5)
    for rho in (50.0, 100.0, 300.0):
        ev_ce, ev_ew = K.evpi_over_c(K.CAPACITY, cs, rho)
        ce_g = K.ce_two_point(200.0, -100.0, 0.5, rho)
        assert abs(cs[int(np.argmax(ev_ce))] - ce_g) <= 0.5 + 1e-9
        assert abs(cs[int(np.argmax(ev_ew))] - 50.0) <= 0.5 + 1e-9
        assert ev_ce[0] == pytest.approx(0.0, abs=1e-9) and ev_ce[-1] == pytest.approx(0.0, abs=1e-9)


def test_maximum_of_the_curve_is_at_the_kipp_point_in_two_cases():
    """Im Kapazitätsfall und im Fall G = +200/−50 liegt das Maximum der Kurve über ρ am Kipppunkt (hier in diesen zwei Fällen nachgerechnet; die allgemeine Begründung für vollständige Information steht in der README, Befund 1)."""
    from scipy import optimize
    for case in (K.CAPACITY, K.Case(200.0, -50.0, 30.0, 0.5)):
        rs = K.rho_star(case)
        res = optimize.minimize_scalar(lambda r: -K.case_values(case, r).evpi_ce, bounds=(rs * 0.5, rs * 3), method="bounded", options={"xatol": 1e-9})
        assert float(res.x) == pytest.approx(rs, abs=1e-3)


def test_values_do_not_depend_on_the_order_of_the_problems():
    p, A = problems(200, 12)
    perm = np.random.default_rng(0).permutation(len(p))
    a, b = K.values(p, A, 60.0, 0.8), K.values(p[perm], A[perm], 60.0, 0.8)
    assert np.abs(a.evpi_ce[perm] - b.evpi_ce).max() < 1e-12


def test_variance_rule_counts_are_between_zero_and_all():
    p, A = problems(1000, 13)
    n_dir, r1, r2 = ev.variance_rule(p, A, 50.0)
    assert 0 < r1 <= n_dir and 0 < r2 <= n_dir
    n_dir2, r1b, _ = ev.variance_rule(p, A, 1e4)
    assert r1b / n_dir2 > 0.95                                                   # Näherung für große ρ
