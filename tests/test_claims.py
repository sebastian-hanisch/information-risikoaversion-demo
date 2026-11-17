"""Claims-Tests: jede Zahl der README mit ihren Voraussetzungen (DEMO-PLAYBOOK §4, §11a). Je Abschnitt eine Funktion; sie rechnet die Zahl neu (Kern) oder liest sie aus der
vorgerechneten Messung (`data/irv_frozen.json`, geprüft von `tests/test_frozen.py`) und verlangt, dass **dieselbe Zahl im selben Wortlaut in der README steht**.

Plattform: Zahlen des Kerns sind geschlossene Rechnungen (Toleranz 1e-9, Ausgabe auf drei Stellen); Anteile und Zählungen der Zufallsprobleme stammen aus der Datei und
sind dort Band (Zählungen ± 2, Anteile ± 0,01 Prozentpunkte), nie bitgleich neu gerechnet.

| Zahl der README | Funktion |
|---|---|
| Tabelle Kapazitätsfall, ρ*, Kreuzung, Raster, große ρ | test_kapazitaetsfall_tabelle, test_kennpunkte, test_grosse_rho |
| Fälle (a), (b), Beispiel mit anderen Zahlen | test_zwei_weitere_faelle, test_beispiel_mit_anderen_zahlen |
| Zerlegung | test_zerlegung |
| Schwelle a*(ρ), ρ_0, Fenster | test_schwelle_tabelle, test_mindest_risikotoleranz_und_fenster |
| Tabelle der Zufallsprobleme, Verteilungen, Skalengesetz, Faustregel, Bandbreite | test_zufallsprobleme_tabelle, test_verteilungen, test_skalengesetz, test_faustregel, test_bandbreite |
| sichere Alternative, gelockerte Gegenprobe | test_sichere_alternative |
| Indifferenz | test_indifferenz |
| Potenznutzen | test_potenznutzen |
| Mini-Fall | test_mini_fall |
| Nicht im Test: Rechenzeit der Seite (Messung dieser README), Zahlen der früheren Messskripte (Abschnitt „Befunde und Korrekturen“) | – |"""

import math
import re
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize

import irv_constants as C
import irv_core as K
import irv_evaluation as ev

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
CAP = K.CAPACITY
RS = K.rho_star(CAP)


def D(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def has(*strings):
    for s in strings:
        assert s in README, f"nicht in der README: {s!r}"


@pytest.fixture(scope="module")
def fz():
    return ev.load_frozen()


# --- 1. Kapazitätsfall -----------------------------------------------------------------------------------------------------------------------

def test_kapazitaetsfall_tabelle():
    e_perf, e0 = Fr(1, 2) * 200 + Fr(1, 2) * 30, max(Fr(1, 2) * 200 + Fr(1, 2) * (-100), Fr(30))
    assert (e_perf, e0, e_perf - e0) == (115, 50, 65)
    has("EVPI_EW = 65 GE (Bruchrechnung: 115 − 50)", "ρ\\* = 555,801 GE")
    assert RS == pytest.approx(555.801, abs=5e-4)
    for rho in (10.0, 20.0, 40.0, 80.0, 150.0, 300.0, RS, 1000.0, 3000.0, K.INF):
        v = K.case_values(CAP, rho, 0.8)
        name = "∞" if math.isinf(rho) else (D(rho, 1) + " (ρ\\*)" if rho == RS else D(rho, 0))
        has(f"| {name} | {D(v.evpi_ce)} | {D(v.ratio)} | {D(abs(v.evsi_ce) if abs(v.evsi_ce) < 5e-4 else v.evsi_ce)} | {D(v.pr0)} | {D(v.pr_perf)} |")


def test_kennpunkte():
    xs = K.rho_crossings(CAP)
    assert len(xs) == 1 and xs[0] == pytest.approx(173.857, abs=5e-4)
    has("ρ_× = 173,857 GE")
    assert K.case_values(CAP, xs[0]).pr_perf == pytest.approx(20.0, abs=1e-6)                # Kreuzung dort, wo die Hellsicht-Lotterie 20 GE Risikoprämie hat
    grid = np.exp(np.linspace(math.log(2.0), math.log(1e5), 4000))
    v = K.curve(CAP, grid)
    ratio = v.evpi_ce / 65.0
    assert int(np.sum(np.diff(np.sign(ratio - 1.0)) != 0)) == 1                                # genau ein Vorzeichenwechsel im Raster (4000 Punkte)
    assert ratio.min() == pytest.approx(0.0213, abs=5e-5) and grid[ratio.argmin()] == pytest.approx(2.0, abs=1e-9)
    assert grid[v.evpi_ce.argmax()] == pytest.approx(556.0, abs=0.1) and v.evpi_ce.max() == pytest.approx(78.52, abs=0.01)
    assert ratio[-1] == pytest.approx(1.0012, abs=5e-5)
    has("kleinste Verhältnis ist 0,0213 bei ρ = 2", "findet es bei ρ = 556,0", "Verhältnis 1,0012 bei ρ = 100 000", "genau einen Vorzeichenwechsel", "(78,526 GE;")
    assert K.case_values(CAP, RS).evpi_ce == pytest.approx(78.526, abs=5e-4)


def test_grosse_rho():
    for rho, d_has, nae_has in ((1000.0, "7,5999", "7,6375"), (1e4, "0,76371", "0,76375")):
        d = K.case_values(CAP, rho).evpi_ce - 65.0
        nae = (22500.0 - 7225.0) / (2 * rho)
        assert d == pytest.approx(float(d_has.replace(",", ".")), abs=5e-5) and nae == pytest.approx(float(nae_has.replace(",", ".")), abs=5e-5)
        has(d_has, nae_has)
    assert 0.25 * 300 ** 2 == 22500 and 0.25 * 170 ** 2 == 7225
    has("Var_ohne = 22 500", "Var_mit = 7 225")


def test_zwei_weitere_faelle():
    ca = K.Case(200.0, -100.0, 30.0, 0.2)
    assert ca.e_g == pytest.approx(-40.0) and K.case_values(ca, K.INF).evpi_ew == pytest.approx(34.0, abs=1e-12)
    assert K.case_values(ca, 5.0).evpi_ce / 34.0 == pytest.approx(0.033, abs=5e-4) and K.case_values(ca, 1e5).evpi_ce / 34.0 == pytest.approx(0.9993, abs=5e-5)
    grid = np.exp(np.linspace(0.0, math.log(1e6), 3000))
    r = K.curve(ca, grid).evpi_ce / 34.0
    assert r.max() <= 1 + 1e-12 and np.all(np.diff(r) >= -1e-12)
    has("E(G) = −40", "EVPI_EW = 34 GE", "0,033 bei ρ = 5", "0,9993 bei ρ = 100 000", "3000 Punkten ρ = 1 bis 1 000 000 monoton wachsend")
    cb = K.Case(200.0, -50.0, 30.0, 0.5)
    rb = K.rho_star(cb)
    assert cb.e_g == pytest.approx(75.0) and cb.e_g - cb.c == pytest.approx(45.0) and rb == pytest.approx(158.05, abs=5e-3)
    assert K.case_values(cb, K.INF).evpi_ew == pytest.approx(40.0, abs=1e-12)
    ratios = [K.case_values(cb, r_).evpi_ce / 40.0 for r_ in (20.0, 50.0, 100.0, rb, 300.0, 1000.0)]
    assert [round(x, 3) for x in ratios] == [0.346, 0.825, 1.313, 1.579, 1.336, 1.105]
    has("E(G) = 75", "Vorsprung von G vor K ist 45 GE", "ρ\\* = 158,05 GE", "EVPI_EW = 40 GE", "0,346 / 0,825 / 1,313 / 1,579 (ρ\\*) / 1,336 / 1,105 bei ρ = 20 / 50 / 100 / 158,05 / 300 / 1000")


def test_beispiel_mit_anderen_zahlen():
    c1 = K.Case(100.0, -60.0, 5.0, 0.45)
    p, A = c1.arrays()
    v = K.values(p, A, K.INF, 0.9, 0.8).at(0)
    assert v.evpi_ew == pytest.approx(143 / 4, abs=1e-12) and v.evsi_ew == pytest.approx(973 / 40, abs=1e-12)
    r1 = K.rho_star(c1)
    assert r1 == pytest.approx(444.87, abs=5e-3)
    assert K.case_values(c1, 10.0).ratio == pytest.approx(0.167, abs=5e-4) and K.case_values(c1, r1).ratio == pytest.approx(1.126, abs=5e-4)
    assert K.case_values(c1, 10.0).ratio < 1.0 < K.case_values(c1, r1).ratio
    has("EVPI_EW = 143/4 = 35,75 GE", "EVSI_EW = 973/40 = 24,325 GE", "ρ\\* = 444,87 GE", "0,167 bei ρ = 10 und 1,126 bei ρ\\*")


# --- 2. Zerlegung ---------------------------------------------------------------------------------------------------------------------------

def test_zerlegung(fz):
    for rho in np.exp(np.linspace(math.log(3.0), math.log(1e4), 60)):
        v = K.case_values(CAP, float(rho), 0.8)
        assert abs((v.evpi_ce - v.evpi_ew) - (v.pr0 - v.pr_perf)) < 1e-12
    dev = fz["main"]["decomp_maxdev"]
    assert set(dev) == {"20.0", "50.0", "100.0", "300.0"}
    worst_evpi = max(d["evpi"] for d in dev.values())
    worst_evsi = max(d["evsi"] for d in dev.values())
    assert worst_evpi < 1e-13 and worst_evsi < 1e-13
    has(f"{D(worst_evpi * 1e14, 1)}·10⁻¹⁴", f"{D(worst_evsi * 1e14, 1)}·10⁻¹⁴", "60 Werten von ρ in [3; 10 000]", "200 000 Zufallsproblemen")
    assert min(d["pr0_min"] for d in dev.values()) > -1e-13 and min(d["pr_perf_min"] for d in dev.values()) > -1e-13
    gap = fz["main"]["gap"]
    assert all(g["evsi_ce_between"] == 0 and g["evsi_ew_between"] == 0 for g in gap.values())
    noise = max(max(g["noise_ce_max"], g["noise_ew_max"]) for g in gap.values())
    assert noise < 2e-13
    has(f"{D(noise * 1e13, 1)}·10⁻¹³")


# --- 3. Schwelle ---------------------------------------------------------------------------------------------------------------------------

def test_schwelle_tabelle():
    rhos = (40.0, 80.0, 150.0, 300.0, 500.0, RS, 700.0, 1000.0, 3000.0)
    head = "| ρ (GE) | " + " | ".join(D(r, 1) if r == RS else D(r, 0) for r in rhos) + " | ∞ |"
    row = "| a\\*(ρ) | " + " | ".join(D(K.a_star(CAP, r)) for r in rhos) + f" | 17/30 = {D(17 / 30)} |"
    has(head, row)
    assert K.a_star(CAP, RS) == pytest.approx(0.5, abs=1e-6)


def test_mindest_risikotoleranz_und_fenster():
    r0 = [K.rho_zero(CAP, a) for a in (0.6, 0.7, 0.8, 0.9, 0.95)]
    assert [round(x, 1) for x in r0] == [219.3, 131.1, 87.4, 57.7, 43.7]
    has("ρ₀(a) = 219,3 / 131,1 / 87,4 / 57,7 / 43,7 GE für a = 0,6 / 0,7 / 0,8 / 0,9 / 0,95")
    for rho in (20.0, 40.0, 80.0):
        assert K.case_values(CAP, rho, 0.8).evsi_ce == pytest.approx(0.0, abs=1e-9)
    assert K.case_values(CAP, 150.0, 0.8).evsi_ce == pytest.approx(21.463, abs=5e-4)
    has("21,463 GE bei ρ = 150")
    assert K.case_values(CAP, 1e6, 0.5666).evsi_ew == 0.0 and K.case_values(CAP, K.INF, 0.55).evsi_ew == pytest.approx(0.0, abs=1e-12)       # a ≤ 17/30: EVSI_EW = 0
    wanted = {0.55: ((316.5, 2215.8), 7.37), 0.52: ((427.3, 793.6), 2.94), 0.51: ((483.2, 653.8), 1.47), 0.56: ((291.1, 5531.3), 8.86)}
    for a, ((lo, hi), at_star) in wanted.items():
        (wl, wh), = K.evsi_window(CAP, a)
        assert (round(wl, 1), round(wh, 1)) == (lo, hi)
        assert K.case_values(CAP, RS, a).evsi_ce == pytest.approx(at_star, abs=5e-3)
    has("[316,5; 2215,8] GE bei a = 0,55 (7,37 GE am Kipppunkt)", "[427,3; 793,6] bei 0,52 (2,94 GE)", "[483,2; 653,8] bei 0,51 (1,47 GE)", "[291,1; 5531,3] bei 0,56 (8,86 GE)")
    rho_c = optimize.brentq(lambda r: K.a_star(CAP, r) - 17 / 30, 20.0, RS * 0.999, xtol=1e-10)
    assert rho_c == pytest.approx(276.2, abs=0.05)
    has("ρ = 276,2 GE")


# --- 4. Zufallsprobleme ----------------------------------------------------------------------------------------------------------------------

def test_zufallsprobleme_tabelle(fz):
    m = fz["main"]
    assert m["n"] == 200000 and m["seed"] == 101 and m["a"] == 0.8
    n_nd = m["rows"]["20.0"]["n_nd"]
    assert all(r["n_nd"] == n_nd for r in m["rows"].values())
    has(f"davon **{n_nd // 1000} {n_nd % 1000} nicht dominiert**")
    for k, r in m["rows"].items():
        n = r["n_nd"]
        f = lambda key: D(100.0 * r[key] / n, 1) + " %"
        has(f"| {D(float(k), 0)} | {f('bigger')} | {f('smaller')} | {f('choice_differs')} | {f('evsi_bigger')} | {f('ew_pos_ce0')} | {f('ew0_ce_pos')} | {f('both0')} |")
    r = m["rows"]["20.0"]
    has(f"in **{D(100.0 * r['ew_pos_ce0'] / n_nd, 1)} %**", f"in {D(100.0 * r['ew0_ce_pos'] / n_nd, 1)} % nur für den Risikoscheuen", f"in {D(100.0 * r['ce0'] / n_nd, 1)} % der nicht dominierten Probleme exakt 0",
        f"EVSI_EW in {D(100.0 * r['ew0'] / n_nd, 1)} %")
    shares = [100.0 * m["rows"][k]["bigger"] / n_nd for k in m["rows"]]
    smaller = [100.0 * m["rows"][k]["smaller"] / n_nd for k in m["rows"]]
    assert all(s > 50 for s in shares) and max(shares) < 80                                      # eine Mehrheit bei jedem ρ, aber nirgends fast alle
    has(f"„kleiner“ gilt in {D(min(smaller), 1)} bis {D(max(smaller), 1)} %")
    # Band gegen eine frische Ziehung (5000 Probleme): Anteil „größer“ bei ρ = 50 in 68,4 ± 4 Prozentpunkten (Bandbreite der Datei)
    res = ev.analyse_random(ev.Settings(rho_z=50.0))
    assert abs(100.0 * res.stats.bigger / res.stats.n_nd - 68.4) < 4.0


def test_verteilungen(fz):
    d = fz["dists"]
    for name in C.DIST_ORDER:
        e = d[name]
        assert e["n"] == 100000
        has(f"| {name} | {e['n_nd'] // 1000} {e['n_nd'] % 1000} | " + " | ".join(D(100.0 * e["bigger"][str(float(r))] / e["n_nd"], 1) + " %" for r in C.FROZEN_DIST_RHOS) + " |")
    at50 = {name: 100.0 * d[name]["bigger"]["50.0"] / d[name]["n_nd"] for name in d}
    assert max(at50.values()) - min(at50.values()) >= 10.0                                       # die Anteile hängen an der Verteilung
    assert round(max(at50.values()) - min(at50.values())) == 31 and at50["G4"] == min(at50.values())
    others = sorted(v for k, v in at50.items() if k != "G4")
    has(f"{D(at50['G4'], 1)} % bei G4, {D(others[0], 1)} bis {D(others[-1], 1)} % bei den anderen vier", "31 Prozentpunkte")
    assert ev.frozen_spread_at(50.0) == pytest.approx((min(at50.values()), max(at50.values())))


def test_skalengesetz(fz):
    sc = fz["scale"]
    assert sc["n"] == 50000 and sc["seed"] == 700 and sc["rho"] == 50.0
    assert all(f["bigger"] == sc["bigger_unscaled"] for f in sc["factors"].values()) and set(sc["factors"]) == {"2.0", "0.1"}
    assert max(f["max_rel_dev"] for f in sc["factors"].values()) < 1e-12
    has(f"{sc['n_nd'] // 1000} {sc['n_nd'] % 1000} nicht dominiert", f"({sc['bigger_unscaled'] // 1000} {sc['bigger_unscaled'] % 1000} „größer“)", "relative Abweichung unter 1e-15")
    assert max(f["max_rel_dev"] for f in sc["factors"].values()) < 1e-15


def test_faustregel(fz):
    f = fz["main"]["faust"]
    r1 = [D(100.0 * f[str(float(r))]["r1"] / f[str(float(r))]["n_direction"], 1) for r in C.FROZEN_FAUST_RHOS]
    r2 = [D(100.0 * f[str(float(r))]["r2"] / f[str(float(r))]["n_direction"], 1) for r in C.FROZEN_FAUST_RHOS]
    has("bei ρ = 20 / 50 / 100 / 300 / 1000 / 10 000 in " + " / ".join(r1) + " %", " / ".join(r2) + " %")
    assert float(r1[-1].replace(",", ".")) >= 99.0                                                # Näherung für große ρ


def test_bandbreite(fz):
    b = fz["band"]
    assert set(b) == {"2000", "5000"} and len(b["5000"]["seeds"]) == 40 and b["5000"]["seeds"][0] == 9000 and b["5000"]["seeds"][-1] == 9039
    for n in ("2000", "5000"):
        assert all(abs(x - 68.4) < 4.0 for x in b[n]["bigger50"])                                # Band der Tests: 68,4 ± 4 Prozentpunkte
        assert all(abs(x - 42.3) < 5.0 for x in b[n]["ew_pos_ce0_20"])
    e5, e2 = b["5000"], b["2000"]
    has(f"{D(e5['bigger50_mean'], 1)} % im Mittel (Standardabweichung {D(e5['bigger50_sd'], 2)}, Spanne {D(e5['bigger50_min'], 1)} bis {D(e5['bigger50_max'], 1)} %) bei 5000 Problemen",
        f"{D(e2['bigger50_mean'], 1)} % ({D(e2['bigger50_sd'], 2)}; {D(e2['bigger50_min'], 1)} bis {D(e2['bigger50_max'], 1)} %) bei 2000",
        f"{D(e5['ew_pos_ce0_mean'], 1)} % ({D(e5['ew_pos_ce0_sd'], 2)}; {D(e5['ew_pos_ce0_min'], 1)} bis {D(e5['ew_pos_ce0_max'], 1)} %) bzw. {D(e2['ew_pos_ce0_mean'], 1)} % ({D(e2['ew_pos_ce0_sd'], 2)}; {D(e2['ew_pos_ce0_min'], 1)} bis {D(e2['ew_pos_ce0_max'], 1)} %)")
    has(f"die Bandbreite bei 5000 Problemen ist {D(e5['bigger50_min'], 1)} bis {D(e5['bigger50_max'], 1)} %")


# --- 5. Sichere Alternative -------------------------------------------------------------------------------------------------------------------

def test_sichere_alternative(fz):
    s = fz["sure"]
    assert s["seed"] == 503 and s["n"] == 100000 and s["dist"] == "G4"
    rows = s["rows"]
    assert set(rows) == {str(float(r)) for r in (10, 20, 50, 100, 300, 1000)}
    assert all(r["sure_bigger"] == 0 for r in rows.values())                                      # 0 Fälle mit größerem Wert bei allen sechs ρ
    sure_n = {r["sure_n"] for r in rows.values()}
    n_nd = {r["n_nd"] for r in rows.values()}
    risky_n = {r["risky_n"] for r in rows.values()}
    assert len(sure_n) == len(n_nd) == len(risky_n) == 1
    sn, nn, rn = sure_n.pop(), n_nd.pop(), risky_n.pop()
    shares = " / ".join(D(100.0 * rows[str(float(r))]["risky_bigger"] / rn, 1) for r in (10, 20, 50, 100, 300, 1000))
    has(f"{nn // 1000} {nn % 1000} nicht dominiert", f"In den **{sn // 1000} {sn % 1000}** Problemen", "in **0** größer", f"({rn // 1000} {rn % 1000} Probleme), ist er größer in {shares} %")
    rel = fz["main"]["relaxed"]
    assert rel["rho"] == 50.0 and 0 < rel["n_bigger"] < rel["n_smaller_variance"]
    has(f"gilt in {rel['n_smaller_variance'] // 1000} {rel['n_smaller_variance'] % 1000} Problemen", f"in {rel['n_bigger'] // 1000} {rel['n_bigger'] % 1000} ({D(100.0 * rel['n_bigger'] / rel['n_smaller_variance'], 1)} %)",
        f"gelockert: {D(100.0 * rel['n_bigger'] / rel['n_smaller_variance'], 1)} %")


# --- 6. Indifferenz ---------------------------------------------------------------------------------------------------------------------------

def test_indifferenz():
    cs = np.arange(-150.0, 200.5, 0.5)
    ev_ce, ev_ew = K.evpi_over_c(CAP, cs, 100.0)
    ce_g = K.ce_two_point(200.0, -100.0, 0.5, 100.0)
    assert ev_ce.max() == pytest.approx(60.249, abs=5e-4) and cs[ev_ce.argmax()] == -35.5 and ce_g == pytest.approx(-35.54, abs=5e-3)
    assert K.case_values(K.Case(200.0, -100.0, ce_g, 0.5), 100.0).evpi_ce == pytest.approx(60.25, abs=5e-3)
    assert cs[ev_ew.argmax()] == 50.0 and ev_ce[0] == pytest.approx(0.0, abs=1e-9) and ev_ce[-1] == pytest.approx(0.0, abs=1e-9)
    has("Maximum der Zahlungsbereitschaft 60,25 GE bei c = CE(G) = −35,54 GE", "bei c = −35,5 mit 60,249 GE", "bei c = E(G) = 50")
    ces = [round(K.ce_two_point(200.0, -100.0, 0.5, r), 2) for r in (50.0, 100.0, 300.0)]
    assert ces == [-65.47, -35.54, 13.97]
    has("CE(G) = −65,47 / −35,54 / 13,97 GE bei ρ = 50 / 100 / 300")
    # relativer Wert EVSI(0,8)/EVPI bei ρ = 100: Maximum 0,526 bei c = −35,5 (Raster)
    rel = []
    for c in cs:
        v = K.case_values(K.Case(200.0, -100.0, float(c), 0.5), 100.0, 0.8)
        rel.append(v.evsi_ce / v.evpi_ce if v.evpi_ce > 1e-9 else float("nan"))
    rel = np.array(rel)
    assert np.nanmax(rel) == pytest.approx(0.526, abs=5e-4) and cs[int(np.nanargmax(rel))] == -35.5
    has("Maximum 0,526 bei c = −35,5")


# --- 7. Potenznutzen ----------------------------------------------------------------------------------------------------------------------------

def test_potenznutzen():
    ws = (150.0, 300.0, 600.0, 1000.0, 1e4, 1e6)
    for g in (1.0, 2.0, 4.0):
        has(f"| t, γ = {g:g} | " + " | ".join(D(K.wtp_power(w, g)) for w in ws) + " |")
    t2 = [K.wtp_power(w, 2.0) for w in ws]
    assert max(t2) - min(t2) == pytest.approx(26.8, abs=0.05) and t2[0] == pytest.approx(51.2, abs=0.05) and max(t2) == pytest.approx(78.0, abs=0.05)
    has("etwa 26,8 GE (51,2 bis 78,0)")
    assert K.case_values(CAP, 300.0).evpi_ce == pytest.approx(73.116, abs=5e-4)
    has("Exponentialnutzen (ρ = 300): 73,116 GE bei jedem Vermögen")
    slope = (K.case_values(CAP, 300.0).evpi_ce - K.case_values(CAP, 150.0).evpi_ce) / 150.0
    assert slope == pytest.approx(0.073, abs=5e-4)
    has("im Mittel um 0,073 GE je GE Risikotoleranz")


# --- 8. Mini-Fall -------------------------------------------------------------------------------------------------------------------------------

def test_mini_fall():
    mini = K.Case(6.0, -2.0, 1.0, 0.5)
    v1 = K.case_values(mini, C.RHO_MINI_HALF, 0.75)
    v2 = K.case_values(mini, C.RHO_MINI_NINE_TENTHS, 0.75)
    assert v1.evpi_ce == pytest.approx(0.9556, abs=5e-5) and v1.ratio == pytest.approx(0.637, abs=5e-4) and v2.evpi_ce == pytest.approx(1.9935, abs=5e-5) and v2.ratio == pytest.approx(1.329, abs=5e-4)
    assert C.RHO_MINI_HALF == pytest.approx(1.44, abs=5e-3) and C.RHO_MINI_NINE_TENTHS == pytest.approx(9.49, abs=5e-3)
    assert K.case_values(mini, C.RHO_MINI_NINE_TENTHS, 0.6).evsi_ce == pytest.approx(0.291, abs=5e-4)
    rs = K.rho_star(mini)
    assert rs == pytest.approx(7.66, abs=5e-3) and math.exp(-1.0 / rs) == pytest.approx(0.8776, abs=5e-5)
    has("EVPI_SÄ = log₂(64/33) = 0,9556 < 3/2", "Verhältnis 0,637", "EVPI_SÄ = 1,9935 > 3/2", "Verhältnis 1,329", "EVSI_SÄ = 0,291", "b\\* = 0,8776 (ρ\\* = 7,66)", "ρ = 1,44 Einheiten", "ρ = 9,49 Einheiten",
        "M_G = 257/128, M_K = 1/2, M_perf = 33/128", "M_G = 0,8830 < M_K = 9/10")


# --- Texte ---------------------------------------------------------------------------------------------------------------------------------

PLANUNGSWOERTER = (r"\bStück\b", r"\bStücke\b", r"\bLinie\b", r"\bReihe\b", r"Vormessung", r"Plan Z", r"\bV1\b", r"ea_v", r"\bPhase 0\b", r"\bträgt\b", r"\btragen\b",r"läuft lokal", r"Saatwert", r"geplant")


def test_keine_planungswoerter_in_readme_app_und_modulen():
    for path in [ROOT / "README.md", ROOT / "app.py", *sorted(ROOT.glob("irv_*.py")), *sorted((ROOT / "tools").glob("*.py"))]:
        text = path.read_text(encoding="utf-8")
        # Der einheitliche Footer des Portfolios („Mehr zur Reihe: …“) wird von set_demo_footer.py erzeugt und ist kein Planungstext.
        text = "\n".join(z for z in text.splitlines() if "Mehr zur Reihe" not in z and "Konzepte-Reihe" not in z)
        for pattern in PLANUNGSWOERTER:
            assert not re.search(pattern, text), f"{path.name}: {pattern}"


def test_readme_nennt_die_erfundenen_auszahlungen_und_zeigt_keine_offene_einbindung():
    has("ausgedachtes Zahlenbeispiel (Kapazitätsfall), ein Modell, kein Fall: Die Auszahlungen sind erfunden")
    assert "Einbindung" not in README                                    # die Einbindung auf der Website steht nirgends als „offen“ in der README
