"""Auswertung: Einstellungen, Analysen der Experimente und Verdikte (reine Funktionen (Art, Text), DEMO-PLAYBOOK §12).

Jede Zahl eines Verdikts kommt aus den Argumenten; `tests/test_verdicts.py` setzt sie von Hand und prüft Schwellen und Wortlaut."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import irv_constants as C
import irv_core as K
import irv_scenario as S

ROOT = Path(__file__).resolve().parent
INF = math.inf
A_EW_CAPACITY = 17.0 / 30.0


# --- Formatierung (deutsche Dezimalkommas, echtes Minuszeichen) -------------------------------------------------------------------------------

def de(x: float, nd: int = 2, sign: bool = False) -> str:
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    s = s.replace(".", ",").replace("-", "−")
    return s


def de_int(x: float, nd: int = 0) -> str:
    """Tausendertrennung mit geschütztem Leerzeichen."""
    s = f"{abs(x):,.{nd}f}".replace(",", " ").replace(".", ",")
    return ("−" if x < 0 else "") + s


def pct(count: float, total: float, nd: int = 1) -> str:
    return f"{de(100.0 * count / total, nd)} %" if total else "–"


def rho_text(rho: float) -> str:
    if math.isinf(rho):
        return "∞"
    return de(rho, 0) if abs(rho - round(rho)) < 1e-9 else de(rho, 1)


# --- Einstellungen ---------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    gh: float = C.DEFAULT_GH
    gl: float = C.DEFAULT_GL
    c: float = C.DEFAULT_C
    p: float = C.DEFAULT_P
    rho: float = C.DEFAULT_RHO
    neutral: bool = False
    a: float = C.DEFAULT_A
    dist: str = "G1"
    n_prob: int = C.DEFAULT_N_PROB
    seed: int = C.DEFAULT_SEED
    rho_z: float = C.DEFAULT_RHO_Z

    @property
    def case(self) -> K.Case:
        return K.Case(self.gh, self.gl, self.c, self.p)

    @property
    def rho_eff(self) -> float:
        return INF if self.neutral else self.rho


# --- Experimente 1, 2, 4, 5: der Fall ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CaseAnalysis:
    case: K.Case
    rho: float                  # wirksames ρ (inf bei risikoneutral)
    a: float
    now: K.Scalar               # Werte beim eingestellten ρ
    neutral_vals: K.Scalar      # Werte bei ρ = ∞
    rho_star: float | None
    at_star: K.Scalar | None
    crossings: tuple
    grid: np.ndarray
    evpi_curve: np.ndarray
    ratio_curve: np.ndarray
    a_star_now: float | None
    a_star_ew: float | None
    rho_zero: float | None
    windows: tuple
    ce_g: float


def choice_name(k: int) -> str:
    return "G" if k == 0 else "K"


def analyse_case(s: Settings) -> CaseAnalysis:
    case, rho = s.case, s.rho_eff
    now = K.case_values(case, rho, s.a)
    neutral = K.case_values(case, INF, s.a)
    rs = K.rho_star(case)
    at_star = K.case_values(case, rs, s.a) if rs is not None else None
    grid, ev, ratio, _ = K.ratio_curve_points(case, 1.0, C.RHO_MAX, 300)
    return CaseAnalysis(
        case, rho, s.a, now, neutral, rs, at_star, tuple(K.rho_crossings(case)), grid, ev, ratio,
        K.a_star(case, rho), K.a_star(case, INF), K.rho_zero(case, s.a), tuple(K.evsi_window(case, s.a)), K.ce_two_point(case.gh, case.gl, case.p, rho),
    )


@dataclass(frozen=True)
class CurveOverC:
    cs: np.ndarray
    evpi_ce: np.ndarray
    evpi_ew: np.ndarray
    c_max_grid: float
    value_at_ce_g: float
    ce_g: float
    ew_indiff: float            # E(G): Indifferenz des Risikoneutralen


def analyse_over_c(s: Settings, n: int = 701) -> CurveOverC:
    case, rho = s.case, s.rho_eff
    lo, hi = min(case.gl, case.gh, case.c), max(case.gl, case.gh, case.c)
    span = max(hi - lo, 1.0)
    cs = np.linspace(lo - 0.25 * span, hi + 0.25 * span, n)
    ev_ce, ev_ew = K.evpi_over_c(case, cs, rho)
    ce_g = K.ce_two_point(case.gh, case.gl, case.p, rho)
    at = K.case_values(K.Case(case.gh, case.gl, ce_g, case.p), rho).evpi_ce
    return CurveOverC(cs, ev_ce, ev_ew, float(cs[int(np.argmax(ev_ce))]), at, ce_g, case.e_g)


# --- Experiment 3: Zufallsprobleme -----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RandomStats:
    """Zählungen über die nicht dominierten Probleme (Zähleinheit: ein Problem). Größer/kleiner/gleich vergleicht EVPI_SÄ mit EVPI_EW (Toleranz 1e-9)."""

    dist: str
    n: int
    seed: int
    rho: float
    a: float
    n_nd: int
    bigger: int
    smaller: int
    equal: int
    choice_differs: int
    differs_bigger: int
    same_bigger: int
    evsi_bigger: int
    evsi_smaller: int
    ew_pos_ce0: int
    ew0_ce_pos: int
    both0: int
    ce0: int
    ew0: int
    sure_n: int
    sure_bigger: int
    risky_n: int
    risky_bigger: int


@dataclass(frozen=True)
class RandomResult:
    stats: RandomStats
    ratios: np.ndarray                  # EVPI_SÄ / EVPI_EW je nicht dominiertem Problem
    examples: dict                      # "bigger"/"smaller": (p, A[2,2], evpi_ce, evpi_ew) des ersten Problems dieser Richtung


def random_stats(p, A, rho: float, a: float, dist: str = "", seed: int = 0) -> RandomResult:
    nd = ~K.dominated_mask(A)
    v = K.values(p, A, rho, a)
    ve = K.values(p, A, INF, a)
    d = v.evpi_ce - ve.evpi_ew
    big, small, eq = (d > K.TOL) & nd, (d < -K.TOL) & nd, (np.abs(d) <= K.TOL) & nd
    differs = (v.k_ce != ve.k_ew) & nd
    ds = v.evsi_ce - ve.evsi_ew
    e_ew, e_ce = ve.evsi_ew, v.evsi_ce
    ew_pos, ce_pos = e_ew > K.TOL, e_ce > K.TOL
    k = ve.k_ew
    rows = np.arange(len(k))
    sure = (A[rows, k, 0] == A[rows, k, 1]) & nd
    risky = nd & ~sure
    st = RandomStats(
        dist, len(p), seed, rho, a, int(nd.sum()), int(big.sum()), int(small.sum()), int(eq.sum()), int(differs.sum()), int((big & differs).sum()),
        int((big & ~differs).sum()), int(((ds > K.TOL) & nd).sum()), int(((ds < -K.TOL) & nd).sum()), int((ew_pos & ~ce_pos & nd).sum()),
        int((~ew_pos & ce_pos & nd).sum()), int((~ew_pos & ~ce_pos & nd).sum()), int((~ce_pos & nd).sum()), int((~ew_pos & nd).sum()),
        int(sure.sum()), int((big & sure).sum()), int(risky.sum()), int((big & risky).sum()),
    )
    ok = nd & (ve.evpi_ew > K.TOL)
    ratios = v.evpi_ce[ok] / ve.evpi_ew[ok]
    examples = {}
    for name, mask in (("bigger", big), ("smaller", small)):
        idx = np.flatnonzero(mask)
        if len(idx):
            i = int(idx[0])
            examples[name] = (float(p[i]), A[i].copy(), float(v.evpi_ce[i]), float(ve.evpi_ew[i]))
    return RandomResult(st, ratios, examples)


def analyse_random(s: Settings) -> RandomResult:
    p, A = S.draw(s.dist, s.n_prob, s.seed)
    return random_stats(p, A, s.rho_z, s.a, s.dist, s.seed)


def variance_rule(p, A, rho: float, a: float = 0.8):
    """Faustregel „Information senkt die Varianz“: Anteil der nicht dominierten Probleme mit eindeutiger Richtung, in denen sie die Richtung trifft.
    R1: EVPI_SÄ größer, wenn die Varianz der vom Risikoscheuen gewählten Alternative über der Varianz der Hellsicht-Lotterie liegt; R2 mit der nach Erwartungswert gewählten."""
    nd = ~K.dominated_mask(A)
    v = K.values(p, A, rho, a)
    ve = K.values(p, A, INF, a)
    d = v.evpi_ce - ve.evpi_ew
    big, small = d > K.TOL, d < -K.TOL
    mask = nd & (big | small)
    rows = np.arange(len(p))
    vh = p * (1 - p)
    var_alt = np.stack([vh * (A[:, k, 0] - A[:, k, 1]) ** 2 for k in (0, 1)], axis=1)
    best_h, best_l = A[:, :, 0].max(axis=1), A[:, :, 1].max(axis=1)
    var_perf = vh * (best_h - best_l) ** 2
    r1 = (var_alt[rows, v.k_ce] > var_perf) == big
    r2 = (var_alt[rows, ve.k_ew] > var_perf) == big
    return int(mask.sum()), int((r1 & mask).sum()), int((r2 & mask).sum())


# --- Vorgerechnete Messung -------------------------------------------------------------------------------------------------------------------

def load_frozen() -> dict | None:
    path = ROOT / C.FROZEN_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def frozen() -> dict | None:
    return load_frozen()


def frozen_spread_at(rho: float) -> tuple[float, float] | None:
    """Kleinster und größter Anteil „größer“ (in %) über die fünf Verteilungen der vorgerechneten Messung bei ρ."""
    fz = frozen()
    if fz is None:
        return None
    key = str(float(rho))
    shares = [100.0 * d["bigger"][key] / d["n_nd"] for d in fz["dists"].values() if key in d["bigger"]]
    return (min(shares), max(shares)) if shares else None


# --- Experiment 6: Vermögen ------------------------------------------------------------------------------------------------------------------

def wealth_table(wealths=C.WEALTH_LIST, gammas=C.WEALTH_GAMMAS, rho: float = C.WEALTH_RHO) -> dict:
    """Zahlungsbereitschaft im Kapazitätsfall: je Potenznutzen (γ) und Vermögen; Exponentialnutzen nach der Delta-Eigenschaft (unabhängig vom Vermögen)."""
    rows = {g: [K.wtp_power(w, g) for w in wealths] for g in gammas}
    return {"wealths": tuple(wealths), "power": rows, "exp": K.case_values(K.CAPACITY, rho).evpi_ce, "rho": rho}


# --- Verdikte ---------------------------------------------------------------------------------------------------------------------------------

LOOK = "Modell mit ausgedachten Auszahlungen (kein Fall), Exponentialnutzen, Zahlungsbereitschaft"


def verdict_curve(rho: float, evpi_ce: float, evpi_ew: float, rho_star: float | None, evpi_ce_star: float | None, crossings: tuple, dominated: bool):
    """Experiment 1: Wert der Information für den Risikoscheuen gegen den Risikoneutralen (Nenner: EVPI_EW)."""
    if dominated or evpi_ew <= 0:
        return "warning", "Eine Alternative ist in beiden Zuständen mindestens so gut wie die andere: Information ist für jedes ρ wertlos (EVPI = 0), das Verhältnis ist nicht definiert."
    if math.isinf(rho):
        return "info", f"Risikoneutral (ρ = ∞): Zahlungsbereitschaft und Erwartungswert-Wert sind gleich, **{de(evpi_ew)} GE**, Verhältnis 1,000. Es gibt keinen Unterschied; {LOOK}."
    r = evpi_ce / evpi_ew
    if abs(r - 1.0) < 5e-4:
        wort = "so viel wie"
    else:
        wort = "mehr als" if r > 1 else "weniger als"
    text = f"ρ = {rho_text(rho)} GE: vollständige Information ist **{de(evpi_ce)} GE** wert statt {de(evpi_ew)} GE im Erwartungswert (Verhältnis **{de(r, 3)}**): {wort} für den Risikoneutralen. "
    if rho_star is not None and evpi_ce_star is not None:
        text += f"Am Kipppunkt ρ* = {de(rho_star, 1)} GE: {de(evpi_ce_star)} GE (Verhältnis {de(evpi_ce_star / evpi_ew, 3)}). "
    if crossings:
        text += "Verhältnis 1 bei ρ = " + " und ".join(de(x, 1) for x in crossings) + " GE (Raster ρ = 1 bis 100 000). "
    else:
        text += "Im Raster ρ = 1 bis 100 000 erreicht die Kurve den Erwartungswert-Wert nicht. "
    return "info", text + f"Gilt für diesen Fall: {LOOK}."


def verdict_decomp(rho: float, evpi_ew: float, pr0: float, pr_perf: float, evpi_ce: float, ew_takes_sure: bool, dominated: bool):
    """Experiment 2: EVPI_SÄ = EVPI_EW + Pr0 − Pr_perf (Identität)."""
    if dominated or (evpi_ew <= 0 and evpi_ce <= 0):
        return "warning", "Eine Alternative dominiert: jede Information ist wertlos, beide Risikoprämien der Rechnung sind gleich und die Zerlegung hat nichts zu erklären."
    if math.isinf(rho):
        return "info", f"Risikoneutral: beide Risikoprämien sind 0, EVPI_SÄ = EVPI_EW = {de(evpi_ew)} GE."
    text = f"ρ = {rho_text(rho)} GE: {de(evpi_ew)} {'+' if pr0 >= 0 else '−'} {de(abs(pr0))} − {de(pr_perf)} = **{de(evpi_ce)} GE** (EVPI_EW + Pr0 − Pr_perf). "
    if pr0 > pr_perf + 5e-10:
        text += "Die Wahl ohne Information kostet mehr Risikoprämie als die Hellsicht-Lotterie: deshalb ist der Wert für den Risikoscheuen **größer**. "
    elif pr0 < pr_perf - 5e-10:
        text += "Die Hellsicht-Lotterie hat mehr Risikoprämie als die Wahl ohne Information: deshalb ist der Wert für den Risikoscheuen **kleiner**. "
    else:
        text += "Beide Risikoprämien sind gleich: kein Unterschied. "
    if ew_takes_sure:
        text += "Der Erwartungswert wählt hier die sichere Alternative: Pr0 = 0, der Wert ist für jedes ρ höchstens EVPI_EW. "
    return "info", text + "Die Gleichung ist eine Identität aus den Definitionen; sie nennt das Vorzeichen erst, wenn man Pr_perf gerechnet hat."


def verdict_test(rho: float, a: float, evsi_ew: float, evsi_ce: float, a_star_ew: float | None, a_star_now: float | None, windows: tuple, dominated: bool):
    """Experiment 4: ein Test mit Trefferquote a, wertlos für wen?"""
    if dominated or a_star_now is None:
        return "warning", "Eine Alternative dominiert: kein Test ändert die Wahl, EVSI = 0 für jede Risikoeinstellung."
    schwellen = f"Schwelle der Trefferquote: {de(a_star_ew, 3)} beim Risikoneutralen"
    if not math.isinf(rho):
        schwellen += f", {de(a_star_now, 3)} bei ρ = {rho_text(rho)} GE"
    schwellen += ". "
    ew_pos, ce_pos = evsi_ew > K.TOL, evsi_ce > K.TOL
    head = f"Trefferquote a = {de(a, 2)}: EVSI_EW = {de(evsi_ew)} GE, EVSI_SÄ = {de(evsi_ce)} GE. "
    if math.isinf(rho):
        return "info", head + schwellen + ("Der Test ändert die Wahl." if ew_pos else "Der Test ändert die Wahl nie: wertlos.")
    if not ew_pos and ce_pos:
        w = ""
        if windows:
            w = "EVSI_SÄ ist positiv für ρ zwischen " + " bzw. ".join(f"{de(lo, 1)} und {de(hi, 1)}" for lo, hi in windows) + " GE. "
        return "success", head + "Für den Risikoneutralen wertlos, für den Risikoscheuen nicht. " + w + schwellen
    if ew_pos and not ce_pos:
        return "warning", head + "Für den Risikoneutralen etwas wert, für den Risikoscheuen exakt wertlos: der Test ändert seine Wahl nicht. " + schwellen
    if not ew_pos and not ce_pos:
        return "info", head + "Für beide wertlos. " + schwellen
    return "info", head + f"Für beide etwas wert (Verhältnis {de(evsi_ce / evsi_ew, 3)}). " + schwellen


def verdict_random(st: RandomStats, spread: tuple[float, float] | None):
    """Experiment 3: Anteile über viele Zufallsprobleme."""
    if st.n_nd == 0:
        return "warning", "Alle gezogenen Probleme sind dominiert: kein Anteil zu bilden."
    text = (
        f"{de_int(st.n)} Probleme gezogen, {de_int(st.n_nd)} nicht dominiert ({st.dist}, ρ = {rho_text(st.rho)} GE, Zufalls-Seed {st.seed}): Zahlungsbereitschaft **größer** als der Erwartungswert-Wert in "
        f"{pct(st.bigger, st.n_nd)}, kleiner in {pct(st.smaller, st.n_nd)}, gleich in {pct(st.equal, st.n_nd)}. Die Wahl nach Sicherheitsäquivalent ist eine andere als nach Erwartungswert in {pct(st.choice_differs, st.n_nd)}. "
    )
    if st.sure_n:
        text += (
            f"In den {de_int(st.sure_n)} Problemen, in denen der Erwartungswert eine sichere Alternative wählt, ist der Wert größer in {de_int(st.sure_bigger)}; "
            f"wählt er eine riskante ({de_int(st.risky_n)} Probleme), in {pct(st.risky_bigger, st.risky_n)}. "
        )
    else:
        text += "Kein Problem hat eine sichere Alternative als Erwartungswert-Wahl. "
    if spread is not None and abs(st.rho - 50.0) < 1e-9:
        text += f"Die Anteile hängen an der Verteilung der Probleme: bei ρ = 50 liegt „größer“ je nach Verteilung zwischen {de(spread[0], 1)} und {de(spread[1], 1)} % (vorgerechnete Messung unten). "
    return "info", text + "Die Anteile gelten für diese Verteilung der Zufallsprobleme, sie sind keine Rate in der Welt."


def verdict_random_test(st: RandomStats):
    """Experiment 4, Zählung: Test für den einen wertlos, für den anderen nicht (Zähleinheit: nicht dominierte Probleme)."""
    if st.n_nd == 0:
        return "warning", "Alle gezogenen Probleme sind dominiert."
    return "info", (
        f"Zufallsprobleme aus Experiment 3 ({st.dist}, {de_int(st.n)} gezogen, {de_int(st.n_nd)} nicht dominiert, ρ = {rho_text(st.rho)} GE, Trefferquote {de(st.a, 2)}): "
        f"EVSI_EW > 0 und EVSI_SÄ = 0 in {pct(st.ew_pos_ce0, st.n_nd)}; EVSI_EW = 0 und EVSI_SÄ > 0 in {pct(st.ew0_ce_pos, st.n_nd)}; beide 0 in {pct(st.both0, st.n_nd)}. "
        f"EVSI_SÄ ist insgesamt in {pct(st.ce0, st.n_nd)} der Probleme exakt 0, EVSI_EW in {pct(st.ew0, st.n_nd)}."
    )


def verdict_indifference(rho: float, ce_g: float, value_at_ce_g: float, c_max_grid: float, ew_indiff: float, step: float, dominated: bool):
    """Experiment 5: bei Indifferenz am größten."""
    if dominated:
        return "warning", "Eine Alternative dominiert: der Wert ist 0."
    if math.isinf(rho):
        return "info", f"Risikoneutral: beide Kurven fallen zusammen, das Maximum ({de(value_at_ce_g)} GE) liegt bei c = E(G) = {de(ew_indiff, 1)}."
    return "info", (
        f"ρ = {rho_text(rho)} GE: Maximum der Zahlungsbereitschaft **{de(value_at_ce_g)} GE** bei sicherer Auszahlung c = CE(G) = {de(ce_g, 2)} (die Kurve im Raster hat es bei {de(c_max_grid, 1)}, Rasterweite {de(step, 2)}); "
        f"der Risikoneutrale hat es bei c = E(G) = {de(ew_indiff, 1)}. Am Rand des Bereichs ist der Wert 0, dort ist die Wahl klar."
    )


def verdict_wealth(table: dict):
    """Experiment 6: Zahlungsbereitschaft über das Vermögen."""
    w = table["wealths"]
    def ws(x):
        return de_int(x, 0)
    parts = [f"Exponentialnutzen (ρ = {de(table['rho'], 0)} GE): **{de(table['exp'])} GE** bei jedem Vermögen"]
    g2 = table["power"].get(2.0)
    if g2:
        parts.append(f"Potenznutzen γ = 2: {de(g2[0], 1)} (w = {ws(w[0])}) bis {de(max(g2), 1)} GE (größter Wert der Tabelle bei w = {ws(w[g2.index(max(g2))])}), {de(g2[-1], 2)} bei w = {ws(w[-1])}")
    return "info", "; ".join(parts) + ". Nur für diese Auszahlungen, diese drei Werte von γ und diese Vermögen."


def verdict_core(rho: float, ratio: float | None, pr0: float, pr_perf: float, evsi_ew: float, evsi_ce: float, dominated: bool):
    """Kernfragen: eine Zeile für die eingestellte Risikoeinstellung."""
    if dominated or ratio is None:
        return "warning", "Eine Alternative dominiert: Information ist wertlos."
    if math.isinf(rho):
        return "info", "Risikoneutral: der Wert der Information ist der Erwartungswert-Wert; es gibt nichts zu vergleichen."
    wort = "mehr" if ratio > 1.0005 else "weniger" if ratio < 0.9995 else "gleich viel"
    return "info", (
        f"Bei ρ = {rho_text(rho)} GE ist die Information für den Risikoscheuen **{wort}** wert als für den Risikoneutralen (Verhältnis {de(ratio, 3)}). "
        f"Entscheidend ist Pr0 = {de(pr0)} gegen Pr_perf = {de(pr_perf)} GE. Der Test mit der eingestellten Trefferquote ist {de(evsi_ew)} GE (Erwartungswert) gegen {de(evsi_ce)} GE (Sicherheitsäquivalent) wert."
    )
