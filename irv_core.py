"""Kern: Wert der Information bei Exponentialnutzen (zwei Alternativen, zwei Zustände, ein symmetrischer Test).

Modell. Auszahlungen x in GE (Gewinn, größer ist besser), Zustände H (hoch) und L (niedrig) mit P(H) = p, Exponentialnutzen u(x) = 1 − e^(−x/ρ) mit der
Risikotoleranz ρ in GE; Sicherheitsäquivalent CE = −ρ ln E[e^(−x/ρ)]; ρ = ∞ ist der Erwartungswert. Wert der Information als **Zahlungsbereitschaft**
(Howard): EVPI_SÄ = CE(mit Hellsicht) − CE(ohne Information), EVPI_EW dasselbe im Erwartungswert; EVSI entsprechend mit einem Test (Sensitivität = Spezifität = a).

Rechenweg: je Zustand und Alternative wird u = −e^(−(x − m)/ρ) mit der kleinsten Auszahlung m des Problems gebildet (der Exponent ist dann nie positiv, kein Überlauf);
der Erwartungsnutzen jeder Wahlregel ist eine Summe, die beste Wahl ein Maximum, das Sicherheitsäquivalent die Umkehrung m − ρ ln(−Eu). Alles ist elementweise über
N Probleme vektorisiert. Der Erwartungswert (ρ = ∞) läuft durch denselben Code mit u = x.

Eigener Rechenweg dieser Demo (nicht aus früheren Messskripten kopiert); die Gegenproben stehen in tests/test_oracle_information_risikoaversion.py."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize

TOL = 1e-9          # Schwelle für „exakt 0“ und „gleich“ (gemessen bei ρ = 20 bis 300: Rauschen der Nullwerte höchstens 1,4e-13, keine Werte zwischen 1e-12 und 1e-6; bei ρ = 10 000 Rauschen bis 3,3e-12)
INF = math.inf


# --- Fall: Alternative G (riskant) gegen K (sicher) -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    """G zahlt gh bei hoch und gl bei niedrig, K zahlt c sicher; p = P(hoch)."""

    gh: float = 200.0
    gl: float = -100.0
    c: float = 30.0
    p: float = 0.5

    def arrays(self):
        """(p, A) mit A[0, alternative, zustand]; Alternative 0 ist G, Alternative 1 ist K."""
        return np.array([self.p]), np.array([[[self.gh, self.gl], [self.c, self.c]]], dtype=float)

    def normalised(self) -> "Case":
        """Zustände so benannt, dass G bei „hoch“ mindestens so viel zahlt wie bei „niedrig“ (der Test ist symmetrisch, die Umbenennung ändert nichts)."""
        return self if self.gh >= self.gl else Case(self.gl, self.gh, self.c, 1.0 - self.p)

    @property
    def e_g(self) -> float:
        return self.p * self.gh + (1.0 - self.p) * self.gl

    @property
    def dominated(self) -> bool:
        """Eine Alternative ist in beiden Zuständen mindestens so gut wie die andere (Gleichheit zählt als dominiert)."""
        return (self.gh >= self.c and self.gl >= self.c) or (self.c >= self.gh and self.c >= self.gl)


CAPACITY = Case()   # ausgedachtes Zahlenbeispiel: G groß bauen +200/−100 GE, K klein/mieten sicher +30 GE, P(hoch) = 1/2


# --- Sicherheitsäquivalent --------------------------------------------------------------------------------------------------------------------

def ce_two_point(x_h: float, x_l: float, p: float, rho: float) -> float:
    """Sicherheitsäquivalent der Lotterie (x_h mit p, x_l mit 1 − p)."""
    if math.isinf(rho):
        return p * x_h + (1.0 - p) * x_l
    m = min(x_h, x_l)
    return m - rho * math.log(p * math.exp(-(x_h - m) / rho) + (1.0 - p) * math.exp(-(x_l - m) / rho))


def risk_premium_two_point(x_h: float, x_l: float, p: float, rho: float) -> float:
    return p * x_h + (1.0 - p) * x_l - ce_two_point(x_h, x_l, p, rho)


# --- Wert der Information, vektorisiert über N Probleme --------------------------------------------------------------------------------------

def dominated_mask(A: np.ndarray) -> np.ndarray:
    """A[i, alt, zustand]: True, wenn eine Alternative in beiden Zuständen mindestens so gut ist wie die andere."""
    a0h, a0l, a1h, a1l = A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1]
    return ((a0h >= a1h) & (a0l >= a1l)) | ((a1h >= a0h) & (a1l >= a0l))


@dataclass(frozen=True)
class Values:
    """Alle Größen je Problem (Felder der Länge N). e0/c0: bestes Erwartungswert- bzw. Sicherheitsäquivalent ohne Information; eperf/cperf: mit Hellsicht;
    etest/ctest: mit dem Test; k_ew/k_ce: gewählte Alternative ohne Information (Gleichstand: die kleinere Nummer)."""

    e0: np.ndarray
    eperf: np.ndarray
    etest: np.ndarray
    c0: np.ndarray
    cperf: np.ndarray
    ctest: np.ndarray
    k_ew: np.ndarray
    k_ce: np.ndarray

    @property
    def evpi_ew(self):
        return self.eperf - self.e0

    @property
    def evpi_ce(self):
        return self.cperf - self.c0

    @property
    def evsi_ew(self):
        return self.etest - self.e0

    @property
    def evsi_ce(self):
        return self.ctest - self.c0

    @property
    def pr0(self):
        """Risikoprämie der Entscheidung ohne Information: bester Erwartungswert minus bestes Sicherheitsäquivalent."""
        return self.e0 - self.c0

    @property
    def pr_perf(self):
        """Risikoprämie der Hellsicht-Lotterie."""
        return self.eperf - self.cperf

    @property
    def pr_test(self):
        """Risikoprämie der Lotterie mit dem Test."""
        return self.etest - self.ctest

    def at(self, i: int = 0) -> "Scalar":
        return Scalar(*(float(getattr(self, f)[i]) for f in ("e0", "eperf", "etest", "c0", "cperf", "ctest")), int(self.k_ew[i]), int(self.k_ce[i]))


@dataclass(frozen=True)
class Scalar:
    """Dieselben Größen für ein einzelnes Problem (Python-Zahlen)."""

    e0: float
    eperf: float
    etest: float
    c0: float
    cperf: float
    ctest: float
    k_ew: int
    k_ce: int

    @property
    def evpi_ew(self):
        return self.eperf - self.e0

    @property
    def evpi_ce(self):
        return self.cperf - self.c0

    @property
    def evsi_ew(self):
        return self.etest - self.e0

    @property
    def evsi_ce(self):
        return self.ctest - self.c0

    @property
    def pr0(self):
        return self.e0 - self.c0

    @property
    def pr_perf(self):
        return self.eperf - self.cperf

    @property
    def pr_test(self):
        return self.etest - self.ctest

    @property
    def ratio(self) -> float:
        """EVPI_SÄ / EVPI_EW (Nenner: der Erwartungswert-Wert); nan, wenn dieser 0 ist."""
        return self.evpi_ce / self.evpi_ew if self.evpi_ew > 0 else float("nan")


def _expected_utilities(U: np.ndarray, p: np.ndarray, se: float, sp: float):
    """U[i, alt, zustand] (höher ist besser). Rückgabe: Erwartungsnutzen ohne Information (bester), mit Hellsicht, mit dem Test, und die gewählte Alternative."""
    ph, pl = p, 1.0 - p
    per_alt = ph[:, None] * U[:, :, 0] + pl[:, None] * U[:, :, 1]
    eu0 = per_alt.max(axis=1)
    k = per_alt.argmax(axis=1)
    eup = ph * U[:, :, 0].max(axis=1) + pl * U[:, :, 1].max(axis=1)
    eut = np.zeros_like(eu0)
    for wh, wl in ((ph * se, pl * (1.0 - sp)), (ph * (1.0 - se), pl * sp)):      # Signal „+“ und „−“: gemeinsame Gewichte (Zustand, Signal)
        eut = eut + (wh[:, None] * U[:, :, 0] + wl[:, None] * U[:, :, 1]).max(axis=1)
    return eu0, eup, eut, k


def values(p, A, rho, se: float = 0.8, sp: float | None = None) -> Values:
    """Wert der Information für N Probleme. p: P(hoch) je Problem; A[i, alt, zustand]; rho: Zahl (auch inf) oder Feld der Länge N (endlich); Test: Sensitivität
    se = P(+|H), Spezifität sp = P(−|L) (Standard: sp = se, die „Trefferquote“)."""
    sp = se if sp is None else sp
    p = np.atleast_1d(np.asarray(p, dtype=float))
    A = np.asarray(A, dtype=float)
    rho_arr = np.asarray(rho, dtype=float)
    eu0, eup, eut, k_ew = _expected_utilities(A, p, se, sp)
    if rho_arr.ndim == 0 and math.isinf(float(rho_arr)):
        return Values(eu0, eup, eut, eu0, eup, eut, k_ew, k_ew)
    if np.any(np.isinf(rho_arr)):
        raise ValueError("rho = inf nur als einzelne Zahl")
    # Sicherheitsäquivalent im Logarithmus: log M = log E[e^(−x/ρ)] als logaddexp, kleiner ist besser; kein e^(+800) und kein Unterlauf auf 0 (ρ = 1, Auszahlungen −300 bis 500)
    r = rho_arr[:, None] if rho_arr.ndim else rho_arr
    with np.errstate(divide="ignore"):
        lph, lpl = np.log(p), np.log(1.0 - p)
        lw = [(lph + np.log(se), lpl + np.log(1.0 - sp)), (lph + np.log(1.0 - se), lpl + np.log(sp))]      # Signal „+“ und „−“: Gewichte (Zustand, Signal)
    xh, xl = -A[:, :, 0] / r, -A[:, :, 1] / r                           # −x/ρ je Alternative (N, 2)
    log_m0 = np.logaddexp(lph[:, None] + xh, lpl[:, None] + xl).min(axis=1)
    log_mp = np.logaddexp(lph + xh.min(axis=1), lpl + xl.min(axis=1))   # Hellsicht: je Zustand die beste Alternative, also die größte Auszahlung = kleinstes −x/ρ
    log_mt = np.logaddexp.reduce([np.logaddexp(wh[:, None] + xh, wl[:, None] + xl).min(axis=1) for wh, wl in lw], axis=0)
    k_ce = np.logaddexp(lph[:, None] + xh, lpl[:, None] + xl).argmin(axis=1)
    back = lambda log_m: -rho_arr * log_m
    return Values(eu0, eup, eut, back(log_m0), back(log_mp), back(log_mt), k_ew, k_ce)


def case_values(case: Case, rho: float, a: float = 0.8) -> Scalar:
    p, A = case.arrays()
    return values(p, A, rho, a).at(0)


def curve(case: Case, rhos: np.ndarray, a: float = 0.8) -> Values:
    """Werte des Falls für viele ρ auf einmal (Felder der Länge len(rhos))."""
    rhos = np.asarray(rhos, dtype=float)
    p, A = case.arrays()
    return values(np.full(rhos.shape, p[0]), np.repeat(A, len(rhos), axis=0), rhos, a)


# --- Kennpunkte des Falls ---------------------------------------------------------------------------------------------------------------------

def rho_star(case: Case) -> float | None:
    """Kipppunkt: ρ, bei dem das Sicherheitsäquivalent von G gleich c ist (darunter wählt der Risikoscheue K, darüber G). Es gibt ihn nur, wenn
    min(gh, gl) < c < E(G): sonst wählt jedes ρ dieselbe Alternative."""
    if not (0.0 < case.p < 1.0) or not (min(case.gh, case.gl) < case.c < case.e_g):
        return None
    f = lambda r: ce_two_point(case.gh, case.gl, case.p, r) - case.c
    return float(optimize.brentq(f, 1e-3, 1e9, xtol=1e-12, rtol=1e-14))


def ratio_curve_points(case: Case, lo: float = 1.0, hi: float = 5000.0, n: int = 400):
    """(ρ-Raster, EVPI_SÄ, Verhältnis zu EVPI_EW) auf einem logarithmischen Raster; Verhältnis nan, wenn EVPI_EW = 0."""
    grid = np.exp(np.linspace(math.log(lo), math.log(hi), n))
    v = curve(case, grid)
    ev = v.evpi_ce
    ew = float(case_values(case, INF).evpi_ew)
    return grid, ev, (ev / ew if ew > 0 else np.full(n, np.nan)), ew


def rho_crossings(case: Case, lo: float = 1.0, hi: float = 1e5, n: int = 1500) -> list[float]:
    """ρ-Werte im Raster [lo, hi], an denen EVPI_SÄ gleich EVPI_EW wird (Vorzeichenwechsel von EVPI_SÄ − EVPI_EW), verfeinert mit brentq."""
    ew = case_values(case, INF).evpi_ew
    if ew <= 0:
        return []
    grid = np.exp(np.linspace(math.log(lo), math.log(hi), n))
    d = curve(case, grid).evpi_ce - ew
    out = []
    for i in np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]:
        f = lambda r: case_values(case, r).evpi_ce - ew
        out.append(float(optimize.brentq(f, grid[i], grid[i + 1], xtol=1e-10)))
    return out


# --- Schwelle der Trefferquote (geschlossen) --------------------------------------------------------------------------------------------------

def switch_prob(case: Case, rho: float) -> float:
    """q*(ρ): Wahrscheinlichkeit von „hoch“, ab der G dem sicheren K vorgezogen wird (Sicherheitsäquivalent von G gleich c). Für gl < c < gh (normalisierter Fall)."""
    d_c = case.c - case.gl
    d_h = case.gh - case.gl
    if math.isinf(rho):
        return d_c / d_h
    return math.expm1(-d_c / rho) / math.expm1(-d_h / rho)


def a_star(case: Case, rho: float) -> float | None:
    """Mindest-Trefferquote a*(ρ): Der Test (Vorab p, Sensitivität = Spezifität = a) ändert die Wahl genau dann, wenn a > a*; sonst ist EVSI exakt 0.
    Herleitung: Posterior nach „+“ ist p·a / (p·a + (1−p)(1−a)); die Wahl kippt, wenn es q*(ρ) überschreitet (Vorab K) bzw. das Posterior nach „−“ q* unterschreitet
    (Vorab G); die Quoten gleichgesetzt ergeben o/(1+o) bzw. 1/(1+o) mit o = q*/(1−q*) · (1−p)/p. None, wenn der Fall dominiert ist (kein Test ändert die Wahl)."""
    cs = case.normalised()
    if not (cs.gl < cs.c < cs.gh) or not (0.0 < cs.p < 1.0):
        return None
    q = switch_prob(cs, rho)
    d_c, d_h = cs.c - cs.gl, cs.gh - cs.gl
    one_minus_q = (1.0 - q) if math.isinf(rho) else (math.exp(-d_c / rho) - math.exp(-d_h / rho)) / -math.expm1(-d_h / rho)   # ohne Auslöschung bei kleinem ρ
    if one_minus_q <= 0.0:
        return 1.0            # Grenzwert ρ → 0: nur ein fehlerfreier Test ändert die Wahl
    o = q / one_minus_q * (1.0 - cs.p) / cs.p
    return o / (1.0 + o) if cs.p < q else 1.0 / (1.0 + o)


def rho_zero(case: Case, a: float, lo: float = 1.0) -> float | None:
    """Mindest-Risikotoleranz ρ_0(a) unterhalb des Kipppunkts: darunter ist EVSI_SÄ exakt 0 (a*(ρ) > a). None, wenn es keinen Kipppunkt gibt oder schon bei ρ = lo
    ein Test dieser Güte die Wahl ändert."""
    rs = rho_star(case)
    if rs is None or a_star(case, lo) is None or a_star(case, lo) <= a or a_star(case, rs * (1 - 1e-9)) >= a:
        return None
    return float(optimize.brentq(lambda r: a_star(case, r) - a, lo, rs * (1 - 1e-9), xtol=1e-10))


def evsi_window(case: Case, a: float, lo: float = 1.0, hi: float = 1e8, n: int = 3000):
    """Bereiche der Risikotoleranz [(von, bis), …] in [lo, hi], in denen EVSI_SÄ > 0 ist (a*(ρ) < a). Ränder per brentq auf a*(ρ) − a."""
    if a_star(case, hi) is None:
        return []
    grid = np.exp(np.linspace(math.log(lo), math.log(hi), n))
    d = np.array([a_star(case, r) - a for r in grid])
    inside = d < 0
    windows, start = [], None
    for i in range(n):
        if inside[i] and start is None:
            start = i
        if start is not None and (not inside[i] or i == n - 1):
            end = i if inside[i] else i - 1
            left = grid[start] if start == 0 else float(optimize.brentq(lambda r: a_star(case, r) - a, grid[start - 1], grid[start], xtol=1e-9))
            right = grid[end] if end == n - 1 else float(optimize.brentq(lambda r: a_star(case, r) - a, grid[end], grid[end + 1], xtol=1e-9))
            windows.append((left, right))
            start = None
    return windows


# --- Wert über die sichere Auszahlung (Indifferenz) -------------------------------------------------------------------------------------------

def evpi_over_c(case: Case, cs: np.ndarray, rho: float):
    """(EVPI_SÄ, EVPI_EW) für eine Folge sicherer Auszahlungen c bei sonst gleichem Fall."""
    cs = np.asarray(cs, dtype=float)
    n = len(cs)
    A = np.empty((n, 2, 2))
    A[:, 0, 0], A[:, 0, 1] = case.gh, case.gl
    A[:, 1, 0] = A[:, 1, 1] = cs
    p = np.full(n, case.p)
    return values(p, A, rho).evpi_ce, values(p, A, INF).evpi_ew


# --- Potenznutzen: die Zahlungsbereitschaft hängt am Vermögen ----------------------------------------------------------------------------------

def _crra(z: float, gamma: float) -> float:
    return math.log(z) if abs(gamma - 1.0) < 1e-12 else z ** (1.0 - gamma) / (1.0 - gamma)


def wtp_power(w: float, gamma: float, case: Case = CAPACITY) -> float:
    """Zahlungsbereitschaft t für Hellsicht bei Vermögen w und Potenznutzen u(z) = z^(1−γ)/(1−γ) (γ = 1: Logarithmus):
    E[u(w − t + bester Auszahlung je Zustand)] = max_alt E[u(w + Auszahlung)]. Verlangt w + kleinste Auszahlung > 0."""
    pay = (case.gh, case.gl, case.c)
    if w + min(pay) <= 0:
        raise ValueError("Vermögen zu klein: Endvermögen muss positiv sein")
    eu0 = max(case.p * _crra(w + case.gh, gamma) + (1 - case.p) * _crra(w + case.gl, gamma), _crra(w + case.c, gamma))
    best_h, best_l = max(case.gh, case.c), max(case.gl, case.c)
    z_min = w + min(best_h, best_l)       # Endvermögen mit Hellsicht ist w − t + best; es muss positiv bleiben

    def f(t):
        return case.p * _crra(w - t + best_h, gamma) + (1 - case.p) * _crra(w - t + best_l, gamma) - eu0

    return float(optimize.brentq(f, -50.0, z_min - 1e-9 * max(1.0, abs(z_min)), xtol=1e-12))
