"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Zufalls-Seeds; die Zahlen sind hier gesetzt, so dass jemand sie von Hand lesen kann."""

import math

import irv_evaluation as ev


def test_german_number_formats():
    assert ev.de(1.5, 2) == "1,50" and ev.de(-0.75, 1) == "−0,8" and ev.de(2.0, 2, sign=True) == "+2,00" and ev.de(-51.14, 2, sign=True) == "−51,14"
    assert ev.de_int(2455) == "2 455" and ev.de_int(-1000000.0, 0) == "−1 000 000" and ev.de_int(0.5, 1) == "0,5"
    assert ev.pct(1, 4) == "25,0 %" and ev.pct(0, 0) == "–"
    assert ev.rho_text(20.0) == "20" and ev.rho_text(555.8014) == "555,8" and ev.rho_text(math.inf) == "∞" and ev.rho_text(1.4427) == "1,4"


# --- Experiment 1 -----------------------------------------------------------------------------------------------------------------------------

def test_verdict_curve_smaller_for_the_strongly_risk_averse():
    kind, text = ev.verdict_curve(20.0, 13.859, 65.0, 555.8014, 78.526, (173.857,), False)
    assert kind == "info"
    assert "ρ = 20 GE" in text and "**13,86 GE** wert statt 65,00 GE" in text and "Verhältnis **0,213**): weniger als für den Risikoneutralen" in text
    assert "Kipppunkt ρ* = 555,8 GE: 78,53 GE (Verhältnis 1,208)" in text and "Verhältnis 1 bei ρ = 173,9 GE" in text and "ausgedachten Auszahlungen (kein Fall)" in text


def test_verdict_curve_larger_above_the_crossing_and_equal_at_ratio_one():
    assert "mehr als für den Risikoneutralen" in ev.verdict_curve(300.0, 73.116, 65.0, 555.8, 78.526, (173.857,), False)[1]
    assert "so viel wie für den Risikoneutralen" in ev.verdict_curve(173.857, 65.0, 65.0, 555.8, 78.526, (173.857,), False)[1]        # |Verhältnis − 1| < 0,0005


def test_verdict_curve_without_kipp_point_and_crossing_names_it():
    text = ev.verdict_curve(150.0, 20.0, 34.0, None, None, (), False)[1]
    assert "Kipppunkt" not in text and "erreicht die Kurve den Erwartungswert-Wert nicht" in text


def test_verdict_curve_neutral_reports_no_difference_and_dominated_is_a_warning():
    kind, text = ev.verdict_curve(math.inf, 65.0, 65.0, 555.8, 78.5, (173.9,), False)
    assert kind == "info" and "Verhältnis 1,000" in text and "**65,00 GE**" in text and "keinen Unterschied" in text
    assert ev.verdict_curve(20.0, 0.0, 0.0, None, None, (), True)[0] == "warning"
    assert ev.verdict_curve(20.0, 5.0, 0.0, None, None, (), False)[0] == "warning"          # Nenner 0: Verhältnis nicht definiert


# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------------

def test_verdict_decomp_smaller_and_larger():
    kind, text = ev.verdict_decomp(20.0, 65.0, 20.0, 71.141, 13.859, False, False)
    assert kind == "info" and "65,00 + 20,00 − 71,14 = **13,86 GE**" in text and "mehr Risikoprämie als die Wahl ohne Information" in text and "**kleiner**" in text
    text = ev.verdict_decomp(300.0, 65.0, 20.0, 11.884, 73.116, False, False)[1]
    assert "65,00 + 20,00 − 11,88 = **73,12 GE**" in text and "**größer**" in text and "kostet mehr Risikoprämie als die Hellsicht-Lotterie" in text and "mehr Risikoprämie als die Wahl ohne Information" not in text
    assert "Identität" in text


def test_verdict_decomp_equal_premiums_sure_choice_neutral_and_dominated():
    assert "Beide Risikoprämien sind gleich" in ev.verdict_decomp(173.9, 65.0, 20.0, 20.0, 65.0, False, False)[1]
    text = ev.verdict_decomp(150.0, 34.0, 0.0, 22.0, 12.0, True, False)[1]
    assert "34,00 + 0,00 − 22,00 = **12,00 GE**" in text and "Pr0 = 0" in text and "höchstens EVPI_EW" in text
    assert "Der Erwartungswert wählt hier die sichere" not in ev.verdict_decomp(150.0, 34.0, 5.0, 22.0, 12.0, False, False)[1]
    kind, text = ev.verdict_decomp(math.inf, 65.0, 0.0, 0.0, 65.0, False, False)
    assert kind == "info" and "beide Risikoprämien sind 0" in text
    assert ev.verdict_decomp(20.0, 0.0, 0.0, 0.0, 0.0, False, True)[0] == "warning"


# --- Experiment 4 -----------------------------------------------------------------------------------------------------------------------------

def test_verdict_test_useless_for_the_neutral_but_not_for_the_risk_averse():
    kind, text = ev.verdict_test(555.8014, 0.55, 0.0, 7.37, 17 / 30, 0.5, ((316.5, 2215.8),), False)
    assert kind == "success"
    assert "Trefferquote a = 0,55: EVSI_EW = 0,00 GE, EVSI_SÄ = 7,37 GE" in text and "Für den Risikoneutralen wertlos, für den Risikoscheuen nicht" in text
    assert "ρ zwischen 316,5 und 2215,8 GE" in text and "0,567 beim Risikoneutralen, 0,500 bei ρ = 555,8 GE" in text


def test_verdict_test_useless_for_the_risk_averse_but_not_for_the_neutral():
    kind, text = ev.verdict_test(20.0, 0.8, 35.0, 0.0, 17 / 30, 0.998, (), False)
    assert kind == "warning" and "EVSI_EW = 35,00 GE, EVSI_SÄ = 0,00 GE" in text and "exakt wertlos" in text and "0,998 bei ρ = 20 GE" in text


def test_verdict_test_both_positive_both_zero_neutral_and_dominated():
    kind, text = ev.verdict_test(300.0, 0.9, 40.0, 30.0, 17 / 30, 0.556, (), False)
    assert kind == "info" and "Für beide etwas wert (Verhältnis 0,750)" in text
    assert "Für beide wertlos" in ev.verdict_test(20.0, 0.5, 0.0, 0.0, 17 / 30, 0.998, (), False)[1]
    kind, text = ev.verdict_test(math.inf, 0.55, 0.0, 0.0, 17 / 30, 17 / 30, (), False)
    assert "ändert die Wahl nie: wertlos" in text and "bei ρ" not in text
    assert "ändert die Wahl." in ev.verdict_test(math.inf, 0.8, 35.0, 35.0, 17 / 30, 17 / 30, (), False)[1]
    assert ev.verdict_test(20.0, 0.8, 0.0, 0.0, None, None, (), True)[0] == "warning"
    assert ev.verdict_test(20.0, 0.8, 0.0, 0.0, None, None, (), False)[0] == "warning"        # a*(ρ) nicht definiert: wie dominiert


# --- Experiment 3 -----------------------------------------------------------------------------------------------------------------------------

def _stats(**kw):
    base = dict(dist="G1", n=1000, seed=101, rho=50.0, a=0.8, n_nd=500, bigger=340, smaller=160, equal=0, choice_differs=110, differs_bigger=60, same_bigger=280,
                evsi_bigger=120, evsi_smaller=200, ew_pos_ce0=130, ew0_ce_pos=55, both0=170, ce0=300, ew0=225, sure_n=0, sure_bigger=0, risky_n=500, risky_bigger=340)
    base.update(kw)
    return ev.RandomStats(**base)


def test_verdict_random_numbers_and_spread_sentence():
    kind, text = ev.verdict_random(_stats(), (41.3, 72.3))
    assert kind == "info"
    assert "1 000 Probleme gezogen, 500 nicht dominiert (G1, ρ = 50 GE, Zufalls-Seed 101)" in text and "**größer** als der Erwartungswert-Wert in 68,0 %, kleiner in 32,0 %, gleich in 0,0 %" in text
    assert "eine andere als nach Erwartungswert in 22,0 %" in text and "Kein Problem hat eine sichere Alternative" in text
    assert "bei ρ = 50 liegt „größer“ je nach Verteilung zwischen 41,3 und 72,3 %" in text and "keine Rate in der Welt" in text


def test_verdict_random_sure_alternative_sentence_and_no_spread_at_other_rho():
    text = ev.verdict_random(_stats(dist="G4", rho=20.0, sure_n=250, sure_bigger=0, risky_n=250, risky_bigger=150, bigger=150, n_nd=500, smaller=350), (41.3, 72.3))[1]
    assert "In den 250 Problemen, in denen der Erwartungswert eine sichere Alternative wählt, ist der Wert größer in 0; wählt er eine riskante (250 Probleme), in 60,0 %" in text
    assert "Die Anteile hängen an der Verteilung" not in text                                    # die Spanne gilt nur bei ρ = 50
    assert "Die Anteile hängen an der Verteilung" not in ev.verdict_random(_stats(), None)[1]
    assert ev.verdict_random(_stats(n_nd=0), None)[0] == "warning"


def test_verdict_random_test_counts():
    kind, text = ev.verdict_random_test(_stats())
    assert kind == "info"
    assert "EVSI_EW > 0 und EVSI_SÄ = 0 in 26,0 %; EVSI_EW = 0 und EVSI_SÄ > 0 in 11,0 %; beide 0 in 34,0 %" in text
    assert "EVSI_SÄ ist insgesamt in 60,0 % der Probleme exakt 0, EVSI_EW in 45,0 %" in text and "Trefferquote 0,80" in text and "ρ = 50 GE" in text
    assert ev.verdict_random_test(_stats(n_nd=0))[0] == "warning"


# --- Experiment 5, 6 und Kernfragen ----------------------------------------------------------------------------------------------------------

def test_verdict_indifference():
    kind, text = ev.verdict_indifference(100.0, -35.54, 60.25, -35.5, 50.0, 0.5, False)
    assert kind == "info" and "ρ = 100 GE: Maximum der Zahlungsbereitschaft **60,25 GE** bei sicherer Auszahlung c = CE(G) = −35,54" in text
    assert "im Raster hat es bei −35,5, Rasterweite 0,50" in text and "bei c = E(G) = 50,0" in text
    assert "Maximum (65,00 GE) liegt bei c = E(G) = 50,0" in ev.verdict_indifference(math.inf, 50.0, 65.0, 50.0, 50.0, 0.5, False)[1]
    assert ev.verdict_indifference(100.0, 0.0, 0.0, 0.0, 0.0, 0.5, True)[0] == "warning"


def test_verdict_wealth():
    table = {"wealths": (150.0, 300.0, 1000.0, 1000000.0), "power": {2.0: [51.206, 64.393, 78.033, 65.015]}, "exp": 73.116, "rho": 300.0}
    kind, text = ev.verdict_wealth(table)
    assert kind == "info" and "Exponentialnutzen (ρ = 300 GE): **73,12 GE** bei jedem Vermögen" in text
    assert "Potenznutzen γ = 2: 51,2 (w = 150) bis 78,0 GE (größter Wert der Tabelle bei w = 1 000), 65,02 bei w = 1 000 000" in text
    assert "Potenznutzen" not in ev.verdict_wealth({**table, "power": {}})[1]


def test_verdict_core_branches():
    kind, text = ev.verdict_core(20.0, 0.213, 20.0, 71.14, 35.0, 0.0, False)
    assert kind == "info" and "ρ = 20 GE" in text and "**weniger** wert" in text and "Verhältnis 0,213" in text and "Pr0 = 20,00 gegen Pr_perf = 71,14 GE" in text
    assert "35,00 GE (Erwartungswert) gegen 0,00 GE (Sicherheitsäquivalent)" in text
    assert "**mehr** wert" in ev.verdict_core(300.0, 1.125, 20.0, 11.88, 38.0, 38.0, False)[1]
    assert "**gleich viel** wert" in ev.verdict_core(173.857, 1.0, 20.0, 20.0, 38.0, 38.0, False)[1]
    assert "Risikoneutral" in ev.verdict_core(math.inf, 1.0, 0.0, 0.0, 35.0, 35.0, False)[1]
    assert ev.verdict_core(20.0, None, 0.0, 0.0, 0.0, 0.0, False)[0] == "warning" and ev.verdict_core(20.0, 0.5, 0.0, 0.0, 0.0, 0.0, True)[0] == "warning"
