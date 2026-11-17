"""Orakel-Tests (ORACLE-PLAYBOOK §5, §6): jede Kernroutine gegen einen anderen Rechenweg.

* Sicherheitsäquivalent (geschlossen, mit Verschiebung) gegen `brentq` auf dem Nutzen (kein Logarithmus), gegen die Näherung E − Var/(2ρ) bei ρ = 1e7, gegen
  −100 + ρ ln 2 bei ρ = 0,5 und gegen den Wert 75,98 aus der Test-Datei von `kuchen-vergroessern-demo` (tests/test_claims.py, Zeile 206: 200 Euro mit Wahrscheinlichkeit 1/2,
  ρ = 1/γ = 200 Euro, Sicherheitsäquivalent 75,98 statt 100; in dieser Demo dieselbe Zahl in GE (200 GE, ρ = 200 GE); Stand der Einsicht 2026-11-17, die Funktion der Nachbar-Demo wird nicht importiert).
* EVPI und EVSI gegen die **Aufzählung aller Entscheidungsregeln** (Signal → Alternative, bei zwei Signalen vier Regeln; Sicherheitsäquivalent der Lotterie, die die Regel
  erzeugt, ohne Verschiebung) und gegen den Baum mit Bayes-Posterior; im Erwartungswert in Brüchen (`fractions`).
* Test mit a = 1 gibt EVPI, a = 1/2 gibt 0.
* Schwelle a*(ρ) (geschlossen) gegen Bisektion auf EVSI (die Rechnung der Demo), ρ* gegen eine eigene Bisektion im Logarithmus und gegen `toms748`.
* Zahlungsbereitschaft unter Exponentialnutzen gegen die Formel mit explizitem Vermögen (Delta-Eigenschaft: gleich für jedes w).
* Zahlungsbereitschaft unter Potenznutzen gegen die geschlossene Lösung (γ = 1 und 2 sind quadratische Gleichungen bei p = 1/2) und gegen eine eigene Bisektion (γ = 4).
Plattform: Gleitkomma-Vergleiche mit Toleranz 1e-9 (keine Gleichheit bitgleich)."""

import itertools
import math
from fractions import Fraction as Fr

import numpy as np
import pytest
from scipy import optimize

import irv_core as K
import irv_scenario as S


# --- Hilfen des Orakels (anderer Rechenweg als irv_core) --------------------------------------------------------------------------------------

def ce_direct(outcomes, rho):
    """Sicherheitsäquivalent einer Lotterie [(Wahrscheinlichkeit, Auszahlung)] ohne Verschiebung (nur für kleine Auszahlungen/ρ)."""
    if math.isinf(rho):
        return sum(q * x for q, x in outcomes)
    return -rho * math.log(sum(q * math.exp(-x / rho) for q, x in outcomes))


def ce_by_root(outcomes, rho):
    """Sicherheitsäquivalent als Nullstelle von u(z) − E[u(x)] mit brentq (kein Logarithmus)."""
    u = lambda x: 1.0 - math.exp(-x / rho)
    eu = sum(q * u(x) for q, x in outcomes)
    lo, hi = min(x for _, x in outcomes) - 1.0, max(x for _, x in outcomes) + 1.0
    return optimize.brentq(lambda z: u(z) - eu, lo, hi, xtol=1e-13, rtol=1e-14)


def rule_values(p, A, rho, se, sp):
    """(EVPI, EVSI) durch Aufzählung: Hellsicht = je Zustand die beste Alternative; Test = beste der vier Regeln (Signal → Alternative)."""
    q = {("H", "+"): p * se, ("H", "-"): p * (1 - se), ("L", "+"): (1 - p) * (1 - sp), ("L", "-"): (1 - p) * sp}
    pay = lambda alt, state: A[alt][0 if state == "H" else 1]
    none = max(ce_direct([(p, pay(k, "H")), (1 - p, pay(k, "L"))], rho) for k in (0, 1))
    perf_h = max((0, 1), key=lambda k: pay(k, "H"))
    perf_l = max((0, 1), key=lambda k: pay(k, "L"))
    perf = ce_direct([(p, pay(perf_h, "H")), (1 - p, pay(perf_l, "L"))], rho)
    best = -math.inf
    for rule in itertools.product((0, 1), repeat=2):                      # rule[0]: Alternative nach „+“, rule[1]: nach „−“
        outcomes = [(q[(s, sig)], pay(rule[0 if sig == "+" else 1], s)) for s in "HL" for sig in "+-"]
        best = max(best, ce_direct(outcomes, rho))
    return perf - none, best - none


def bayes_values(p, A, rho, se, sp):
    """EVSI über Baum und Bayes-Posterior: je Signal P(Signal), Posterior, bester Erwartungsnutzen, gemittelt, zurück in Geld."""
    u = lambda x: 1.0 - math.exp(-x / rho)
    inv = lambda eu: -rho * math.log(1.0 - eu)
    eu_alt = lambda k, post: post * u(A[k][0]) + (1 - post) * u(A[k][1])
    none = max(eu_alt(k, p) for k in (0, 1))
    total = 0.0
    for sig, (lik_h, lik_l) in {"+": (se, 1 - sp), "-": (1 - se, sp)}.items():
        ps = p * lik_h + (1 - p) * lik_l
        post = p * lik_h / ps
        total += ps * max(eu_alt(k, post) for k in (0, 1))
    return inv(total) - inv(none)


def random_problems(n, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        A = [tuple(int(v) for v in rng.integers(-60, 120, size=2)) for _ in range(2)]
        out.append((float(rng.uniform(0.1, 0.9)), A, float(rng.uniform(15, 400)), float(rng.uniform(0.55, 0.99)), float(rng.uniform(0.55, 0.99))))
    return out


# --- Sicherheitsäquivalent --------------------------------------------------------------------------------------------------------------------

def test_ce_equals_root_of_utility_for_random_two_point_lotteries():
    for p, A, rho, _, _ in random_problems(40):
        xh, xl = A[0]
        want = ce_by_root([(p, xh), (1 - p, xl)], rho)
        assert K.ce_two_point(xh, xl, p, rho) == pytest.approx(want, abs=1e-9)


def test_ce_large_and_small_rho_limits():
    mean, var = 0.5 * 200 + 0.5 * (-100), 0.25 * 300 ** 2
    assert K.ce_two_point(200, -100, 0.5, 1e7) == pytest.approx(mean - var / (2e7), abs=1e-4)           # ρ = 1e7: E − Var/(2ρ) auf 1e-4
    assert K.ce_two_point(0, -100, 0.5, 0.5) == pytest.approx(-100 + 0.5 * math.log(2), abs=1e-9)        # ρ = 0,5: der Verlust dominiert
    assert K.ce_two_point(200, -100, 0.5, K.INF) == 50.0


def test_ce_matches_the_value_of_the_neighbour_demo():
    """200 GE mit Wahrscheinlichkeit 1/2, Risikotoleranz ρ = 200 GE: 75,98 GE statt 100 (im Beispiel der Nachbar-Demo kuchen-vergroessern-demo, Test-Datei, Zeile 206, dieselbe Zahl in Euro bei γ = 5 ‰ je Euro)."""
    assert round(K.ce_two_point(200.0, 0.0, 0.5, 200.0), 2) == 75.98


def test_risk_premium_is_never_negative():
    for p, A, rho, _, _ in random_problems(40, 3):
        assert K.risk_premium_two_point(A[0][0], A[0][1], p, rho) >= -1e-12


# --- EVPI und EVSI ----------------------------------------------------------------------------------------------------------------------------

def test_evpi_and_evsi_equal_the_enumeration_of_all_decision_rules():
    for p, A, rho, se, sp in random_problems(60):
        pp, AA = np.array([p]), np.array([A], dtype=float)
        v = K.values(pp, AA, rho, se, sp).at(0)
        evpi, evsi = rule_values(p, A, rho, se, sp)
        assert v.evpi_ce == pytest.approx(evpi, abs=1e-9) and v.evsi_ce == pytest.approx(evsi, abs=1e-9)


def test_evsi_equals_the_bayes_tree():
    for p, A, rho, se, sp in random_problems(60, 11):
        v = K.values(np.array([p]), np.array([A], dtype=float), rho, se, sp).at(0)
        assert v.evsi_ce == pytest.approx(bayes_values(p, A, rho, se, sp), abs=1e-9)


def test_expectation_values_in_fractions_for_random_small_problems():
    rng = np.random.default_rng(5)
    for _ in range(60):
        A = [tuple(int(v) for v in rng.integers(-20, 40, size=2)) for _ in range(2)]
        p = Fr(int(rng.integers(1, 10)), 10)
        se, sp = Fr(int(rng.integers(6, 10)), 10), Fr(int(rng.integers(6, 10)), 10)
        ew = lambda k, post: post * A[k][0] + (1 - post) * A[k][1]
        e0 = max(ew(0, p), ew(1, p))
        eperf = p * max(A[0][0], A[1][0]) + (1 - p) * max(A[0][1], A[1][1])
        etest = 0
        for lik_h, lik_l in ((se, 1 - sp), (1 - se, sp)):
            ps = p * lik_h + (1 - p) * lik_l
            post = p * lik_h / ps
            etest += ps * max(ew(0, post), ew(1, post))
        v = K.values(np.array([float(p)]), np.array([A], dtype=float), K.INF, float(se), float(sp)).at(0)
        assert v.evpi_ew == pytest.approx(float(eperf - e0), abs=1e-12) and v.evsi_ew == pytest.approx(float(etest - e0), abs=1e-12)


def test_perfect_test_gives_evpi_and_useless_test_gives_zero():
    for p, A, rho, _, _ in random_problems(40, 2):
        pp, AA = np.array([p]), np.array([A], dtype=float)
        one = K.values(pp, AA, rho, 1.0).at(0)
        half = K.values(pp, AA, rho, 0.5).at(0)
        assert one.evsi_ce == pytest.approx(one.evpi_ce, abs=1e-9) and one.evsi_ew == pytest.approx(one.evpi_ew, abs=1e-9)
        assert abs(half.evsi_ce) < 1e-9 and abs(half.evsi_ew) < 1e-9


# --- Kennpunkte und Schwelle ------------------------------------------------------------------------------------------------------------------

def test_threshold_closed_form_equals_bisection_on_the_evsi():
    """Capacity-Fall an 15 Werten von ρ und fünf Zufallsfällen mit beliebigem P(hoch): a*(ρ) geschlossen gegen Bisektion auf EVSI > 1e-10."""
    def bisect(case, rho):
        lo, hi = 0.5, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if K.case_values(case, rho, mid).evsi_ce > 1e-10:
                hi = mid
            else:
                lo = mid
        return hi

    for rho in (5.0, 10.0, 20.0, 40.0, 80.0, 150.0, 300.0, 500.0, 700.0, 1000.0, 3000.0, 1e5, K.INF):
        assert K.a_star(K.CAPACITY, rho) == pytest.approx(bisect(K.CAPACITY, rho), abs=1e-7), rho
    rng = np.random.default_rng(1)
    for _ in range(5):
        c = K.Case(float(rng.integers(50, 200)), float(rng.integers(-100, 0)), float(rng.integers(-20, 40)), float(rng.uniform(0.15, 0.85)))
        for rho in (30.0, 120.0, 600.0):
            assert K.a_star(c, rho) == pytest.approx(bisect(c, rho), abs=1e-7), (c, rho)


def test_rho_star_equals_two_independent_root_finders():
    f = lambda r: ce_direct([(0.5, 200.0), (0.5, -100.0)], r) - 30.0
    lo, hi = 50.0, 5000.0                                    # eigene Bisektion im Logarithmus
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    assert K.rho_star(K.CAPACITY) == pytest.approx(lo, abs=1e-8)
    assert K.rho_star(K.CAPACITY) == pytest.approx(optimize.root_scalar(f, bracket=(50.0, 5000.0), method="toms748", xtol=1e-12).root, abs=1e-8)
    assert ce_direct([(0.5, 200.0), (0.5, -100.0)], K.rho_star(K.CAPACITY)) == pytest.approx(30.0, abs=1e-9)


def test_rho_star_absent_when_the_choice_never_changes():
    assert K.rho_star(K.Case(200, -100, 30, 0.2)) is None          # E(G) = −40 < 30: jedes ρ wählt K
    assert K.rho_star(K.Case(200, -100, -150, 0.5)) is None        # G dominiert K


def test_crossing_is_where_the_ratio_is_one_and_unique_in_the_grid():
    xs = K.rho_crossings(K.CAPACITY)
    assert len(xs) == 1 and xs[0] == pytest.approx(173.857, abs=5e-4)
    assert K.case_values(K.CAPACITY, xs[0]).evpi_ce == pytest.approx(65.0, abs=1e-6)


def test_windows_and_min_risk_tolerance_equal_numerical_zero_search():
    c = K.CAPACITY
    (lo, hi), = K.evsi_window(c, 0.55)
    assert (lo, hi) == pytest.approx((316.518, 2215.817), abs=5e-3)
    for r in (lo * 0.99, hi * 1.01):
        assert K.case_values(c, r, 0.55).evsi_ce == pytest.approx(0.0, abs=1e-9)
    for r in (lo * 1.01, hi * 0.99):
        assert K.case_values(c, r, 0.55).evsi_ce > 1e-6
    r0 = K.rho_zero(c, 0.8)
    assert r0 == pytest.approx(87.36, abs=5e-3)
    assert K.case_values(c, r0 - 1, 0.8).evsi_ce == pytest.approx(0.0, abs=1e-9) and K.case_values(c, r0 + 1, 0.8).evsi_ce > 1e-6


# --- Zahlungsbereitschaft bei Vermögen -----------------------------------------------------------------------------------------------------

def wtp_exp_explicit(w, rho):
    u = lambda z: 1.0 - math.exp(-z / rho)
    eu0 = max(0.5 * u(w + 200.0) + 0.5 * u(w - 100.0), u(w + 30.0))
    f = lambda t: 0.5 * u(w - t + 200.0) + 0.5 * u(w - t + 30.0) - eu0
    return optimize.brentq(f, -50.0, 120.0, xtol=1e-12)


def test_exponential_wtp_with_explicit_wealth_is_independent_of_wealth_and_equals_evpi():
    ts = [wtp_exp_explicit(w, 300.0) for w in (0.0, 150.0, 600.0, 1000.0)]
    assert max(ts) - min(ts) < 1e-6
    assert ts[0] == pytest.approx(K.case_values(K.CAPACITY, 300.0).evpi_ce, abs=1e-6)


def power_closed_form(w, gamma):
    """γ = 1 (Logarithmus) und γ = 2 (u = −1/z) bei p = 1/2: die Bedingung ist eine quadratische Gleichung in z = w − t."""
    if gamma == 1.0:
        eu0 = max(0.5 * math.log(w + 200.0) + 0.5 * math.log(w - 100.0), math.log(w + 30.0))
        e = math.exp(2.0 * eu0)
        z = (-230.0 + math.sqrt(230.0 ** 2 - 4.0 * (6000.0 - e))) / 2.0
    else:
        eu0 = max(-0.5 / (w + 200.0) - 0.5 / (w - 100.0), -1.0 / (w + 30.0))
        s = -eu0
        b, c = 230.0 * s - 1.0, 6000.0 * s - 115.0
        z = (-b + math.sqrt(b * b - 4.0 * s * c)) / (2.0 * s)           # die Wurzel mit z + 30 > 0
    return w - z


def test_power_wtp_equals_the_closed_form_for_gamma_one_and_two():
    for gamma in (1.0, 2.0):
        for w in (150.0, 300.0, 600.0, 1000.0, 1e4):
            assert K.wtp_power(w, gamma) == pytest.approx(power_closed_form(w, gamma), abs=1e-6), (gamma, w)


def test_power_wtp_equals_own_bisection_for_gamma_four():
    for w in (150.0, 600.0, 1000.0, 1e4):
        u = lambda z: z ** -3 / -3.0
        eu0 = max(0.5 * u(w + 200.0) + 0.5 * u(w - 100.0), u(w + 30.0))
        lo, hi = -50.0, w + 30.0 - 1e-6                                 # f(lo) > 0, f(hi) < 0
        f = lambda t: 0.5 * u(w - t + 200.0) + 0.5 * u(w - t + 30.0) - eu0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        assert K.wtp_power(w, 4.0) == pytest.approx(lo, abs=1e-6)


def test_power_wtp_rejects_a_wealth_that_can_end_below_zero():
    with pytest.raises(ValueError):
        K.wtp_power(50.0, 2.0)


# --- Zufallsprobleme --------------------------------------------------------------------------------------------------------------------------

def test_drawn_problems_match_the_class_stream_and_ranges():
    """Die Ziehung (vektorisiert) gegen die Klasse SplitMix64, Wert für Wert: Platz 0 = P(hoch), Plätze 1 bis 4 = Auszahlungen (Rest der Division durch 301)."""
    import irv_rng as RNG
    p, A = S.draw("G1", 20, 101)
    g = RNG.SplitMix64(101)
    for i in range(20):
        vals = [g.next_u64() for _ in range(S.STRIDE)]
        assert p[i] == pytest.approx(0.1 + 0.8 * ((vals[0] >> 11) / float(1 << 53)), abs=1e-15)
        assert [int(x) for x in A[i].ravel()] == [v % 301 - 100 for v in vals[1:5]]
