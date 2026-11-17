"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Das Vehikel ist ein ausgedachtes Zahlenbeispiel (Kapazitätsfall): G groß bauen zahlt +200 GE bei hoher und −100 GE bei niedriger Nachfrage, K klein/mieten zahlt sicher
+30 GE, P(hoch) = 1/2. Die Auszahlungen sind erfunden; das Beispiel ist ein Modell, kein Fall."""

import math

# Fall (Seitenleiste)
GH_MIN, GH_MAX, DEFAULT_GH = -100.0, 500.0, 200.0
GL_MIN, GL_MAX, DEFAULT_GL = -300.0, 300.0, -100.0
C_MIN, C_MAX, DEFAULT_C = -300.0, 400.0, 30.0
P_MIN, P_MAX, DEFAULT_P = 0.01, 0.99, 0.5
# Risikoeinstellung und Test (Seitenleiste)
RHO_MIN, RHO_MAX, DEFAULT_RHO = 1.0, 5000.0, 20.0
A_MIN, A_MAX, DEFAULT_A = 0.5, 1.0, 0.8
# Zufallsprobleme (Hauptbereich, Experiment 3)
RHO_Z_OPTIONS = (5.0, 10.0, 20.0, 50.0, 100.0, 300.0, 1000.0)
DEFAULT_RHO_Z = 20.0
N_PROB_MIN, N_PROB_MAX, DEFAULT_N_PROB, N_PROB_STEP = 1000, 50000, 5000, 1000
SEED_MAX, DEFAULT_SEED = 999999, 101

LIVE_DISTS = ("G1", "G4")
DIST_ORDER = ("G1", "G2", "G3", "G4", "G5")

# Vorgerechnete Messung (tools/irv_make_frozen.py)
FROZEN_FILE = "data/irv_frozen.json"
FROZEN_RHOS = (5.0, 10.0, 20.0, 50.0, 100.0, 300.0, 1000.0, 10000.0)
FROZEN_MAIN = {"dist": "G1", "n": 200000, "seed": 101, "a": 0.8}
FROZEN_DIST_SEEDS = {"G1": 500, "G2": 501, "G3": 502, "G4": 503, "G5": 504}
FROZEN_DIST_N = 100000
FROZEN_DIST_RHOS = (20.0, 50.0, 100.0, 300.0, 10000.0)
FROZEN_BAND_SEEDS = tuple(range(9000, 9040))      # 40 Wiederholungen
FROZEN_BAND_N = (2000, 5000)
FROZEN_SURE = {"dist": "G4", "n": 100000, "seed": 503, "rhos": (10.0, 20.0, 50.0, 100.0, 300.0, 1000.0)}
FROZEN_FAUST_RHOS = (20.0, 50.0, 100.0, 300.0, 1000.0, 10000.0)
FROZEN_SCALE = {"dist": "G1", "n": 50000, "seed": 700, "rho": 50.0, "factors": (2.0, 0.1)}

RHO_CAPACITY_STAR = 555.8014            # Kipppunkt des Kapazitätsfalls (irv_core.rho_star, auf vier Nachkommastellen)
RHO_MINI_HALF = 1.0 / math.log(2.0)     # Mini-Fall: b = e^(−1/ρ) = 1/2
RHO_MINI_NINE_TENTHS = 1.0 / math.log(10.0 / 9.0)   # b = 9/10

# Vermögenstabelle (Experiment 6)
WEALTH_LIST = (150.0, 300.0, 600.0, 1000.0, 10000.0, 1000000.0)
WEALTH_GAMMAS = (1.0, 2.0, 4.0)
WEALTH_RHO = 300.0

COLOR_SA = "#2F6B65"
COLOR_EW = "#c0504d"
COLOR_MARK = "#e8a33d"
COLOR_GREY = "rgba(150,150,150,0.6)"
COLOR_BLUE = "#4c78a8"

# Reihenfolge der Presets: das erste ist die Voreinstellung. Schlüssel wie in irv_presets.PRESET_KEYS; fehlende Schlüssel meinen den Standardwert.
_BASE = {"gh": DEFAULT_GH, "gl": DEFAULT_GL, "c": DEFAULT_C, "p": DEFAULT_P, "rho": DEFAULT_RHO, "neutral": False, "a": DEFAULT_A,
         "dist": "G1", "n_prob": DEFAULT_N_PROB, "seed": DEFAULT_SEED, "rho_z": DEFAULT_RHO_Z}

PRESETS = {
    "Kapazitätsfall, stark risikoscheu (ρ = 20)": dict(_BASE),
    "Kipppunkt (ρ = 555,8)": {**_BASE, "rho": RHO_CAPACITY_STAR},
    "Risikoneutral": {**_BASE, "neutral": True},
    "Erwartungswert nimmt die sichere": {**_BASE, "p": 0.2, "rho": 150.0},
    "Test unter 17/30 (a = 0,55) am Kipppunkt": {**_BASE, "rho": RHO_CAPACITY_STAR, "a": 0.55},
    "Test knapp über 17/30 (a = 0,57), risikoneutral": {**_BASE, "neutral": True, "a": 0.57},
    "Zufallsprobleme (ρ = 50)": {**_BASE, "rho_z": 50.0},
    "Mini-Fall b = 1/2": {**_BASE, "gh": 6.0, "gl": -2.0, "c": 1.0, "rho": RHO_MINI_HALF, "a": 0.75},
    "Mini-Fall b = 9/10": {**_BASE, "gh": 6.0, "gl": -2.0, "c": 1.0, "rho": RHO_MINI_NINE_TENTHS, "a": 0.6},
}
PRESET_HELP = {
    "Kapazitätsfall, stark risikoscheu (ρ = 20)": "G +200/−100 gegen K +30, P(hoch) = 1/2, ρ = 20 GE: die Information ist für den Risikoscheuen weniger wert als für den Risikoneutralen (65 GE).",
    "Kipppunkt (ρ = 555,8)": "Bei ρ = 555,8 GE ist der Risikoscheue zwischen G und K indifferent: dort ist der Wert der Information am größten (größer als 65 GE).",
    "Risikoneutral": "ρ = ∞: Zahlungsbereitschaft und Erwartungswert-Wert fallen zusammen (Verhältnis 1).",
    "Erwartungswert nimmt die sichere": "P(hoch) = 0,2: der Erwartungswert wählt K (sicher). Dann ist der Wert für den Risikoscheuen für jedes ρ höchstens so groß wie für den Risikoneutralen.",
    "Test unter 17/30 (a = 0,55) am Kipppunkt": "Ein Test mit Trefferquote 0,55 ist für den Risikoneutralen wertlos (Schwelle 17/30), am Kipppunkt aber nicht.",
    "Test knapp über 17/30 (a = 0,57), risikoneutral": "Trefferquote knapp über der Schwelle 17/30 des Risikoneutralen: der Test ändert die Wahl nur nach einem Signal („−“).",
    "Zufallsprobleme (ρ = 50)": "Experiment 3 mit ρ = 50 GE: wie oft ist die Zahlungsbereitschaft größer als der Erwartungswert-Wert (5000 Probleme, G1, Zufalls-Seed 101).",
    "Mini-Fall b = 1/2": "Zahlenwahl zum Nachrechnen von Hand (G +6/−2, K +1, P = 1/2, Einheit frei): stark risikoscheu, b = e^(−1/ρ) = 1/2. Der Wert der Information ist kleiner.",
    "Mini-Fall b = 9/10": "Derselbe Mini-Fall mit b = 9/10 (ρ = 9,49 Einheiten): schwach risikoscheu, der Wert der Information ist größer als im Erwartungswert.",
}
