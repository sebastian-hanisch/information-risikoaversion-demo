"""Zufallsprobleme: Ziehung (Bereiche, Wiederholbarkeit, Präfix-Eigenschaft, Verteilungen) und Zählung."""

import numpy as np
import pytest

import irv_core as K
import irv_evaluation as ev
import irv_scenario as S


def test_same_seed_gives_the_same_problems_and_another_seed_a_different_one():
    p, A = S.draw("G1", 300, 101)
    p2, A2 = S.draw("G1", 300, 101)
    p3, A3 = S.draw("G1", 300, 102)
    assert np.array_equal(p, p2) and np.array_equal(A, A2)
    assert not np.array_equal(A, A3)


def test_first_problems_do_not_change_when_more_are_drawn():
    p, A = S.draw("G3", 50, 7)
    p2, A2 = S.draw("G3", 500, 7)
    assert np.array_equal(p, p2[:50]) and np.array_equal(A, A2[:50])


@pytest.mark.parametrize("dist,lo,hi,plo,phi", [("G1", -100, 200, 0.1, 0.9), ("G2", -100, 200, 0.02, 0.2), ("G5", 0, 300, 0.1, 0.9)])
def test_integer_distributions_have_integer_payoffs_in_range(dist, lo, hi, plo, phi):
    p, A = S.draw(dist, 5000, 5)
    assert np.all(A == np.round(A)) and A.min() >= lo and A.max() <= hi
    assert p.min() >= plo and p.max() <= phi
    assert abs(A.mean() - (lo + hi) / 2) < 4.0                      # Standardfehler des Mittels bei 20 000 Werten: etwa 0,6 bis 0,7


def test_normal_distribution_has_the_stated_moments():
    _, A = S.draw("G3", 20000, 5)                                   # 80 000 Werte: Standardfehler des Mittels 0,28
    assert abs(A.mean() - 50.0) < 1.5 and abs(A.std() - 80.0) < 1.5


def test_g4_second_alternative_is_sure_and_g1_is_not():
    _, A4 = S.draw("G4", 1000, 3)
    assert np.all(A4[:, 1, 0] == A4[:, 1, 1])
    _, A1 = S.draw("G1", 1000, 3)
    assert np.mean(A1[:, 1, 0] == A1[:, 1, 1]) < 0.02              # gleiche Auszahlung in beiden Zuständen kommt bei G1 nur zufällig vor (Wahrscheinlichkeit 1/301)


def test_about_half_of_g1_problems_are_dominated():
    _, A = S.draw("G1", 20000, 101)
    share = K.dominated_mask(A).mean()
    assert 0.48 < share < 0.52                                      # Erwartung 1/2 (Standardfehler 0,0035)


def test_counts_add_up_and_directions_are_consistent():
    p, A = S.draw("G1", 4000, 101)
    res = ev.random_stats(p, A, 50.0, 0.8, "G1", 101)
    st = res.stats
    assert st.bigger + st.smaller + st.equal == st.n_nd
    assert st.choice_differs >= 0 and st.differs_bigger + st.same_bigger == st.bigger
    assert st.ew_pos_ce0 + st.ew0_ce_pos + st.both0 <= st.n_nd
    assert st.sure_n + st.risky_n == st.n_nd and st.sure_bigger <= st.sure_n and st.risky_bigger <= st.risky_n
    assert len(res.ratios) <= st.n_nd and np.all(res.ratios > 0)
    assert set(res.examples) == {"bigger", "smaller"}
    for name, (pp, AA, e_ce, e_ew) in res.examples.items():
        assert (e_ce > e_ew) == (name == "bigger") and not K.dominated_mask(AA[None])[0]


def test_example_problems_recomputed_by_hand():
    """Das erste Beispiel „größer“ der Ziehung nachgerechnet mit dem Einzelfall-Kern."""
    p, A = S.draw("G1", 4000, 101)
    res = ev.random_stats(p, A, 50.0, 0.8, "G1", 101)
    pp, AA, e_ce, e_ew = res.examples["bigger"]
    single = K.values(np.array([pp]), AA[None], 50.0, 0.8).at(0)
    assert single.evpi_ce == pytest.approx(e_ce, abs=1e-12) and single.evpi_ew == pytest.approx(e_ew, abs=1e-12)
