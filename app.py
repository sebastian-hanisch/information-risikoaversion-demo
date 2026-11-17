"""Information unter Risikoaversion – mehr wert oder weniger? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein ausgedachter Kapazitätsfall (Modell, kein Fall): wie ändert die Risikoeinstellung den Wert der Information? Aufbau und Regeln: DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import math

import pandas as pd
import streamlit as st

import irv_constants as C
import irv_core as K
import irv_evaluation as ev
import irv_scenario as S
from irv_layout import dunkles_design, kopf_css
from irv_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from irv_visualization import (
    build_curve,
    build_evsi_bars,
    build_over_c,
    build_ratio_hist,
    build_shares,
    build_threshold,
    build_waterfall,
    build_wealth,
)

st.set_page_config(page_title="Information unter Risikoaversion – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _case(settings):
    return ev.analyse_case(settings)


@st.cache_data(show_spinner=False)
def _over_c(settings):
    return ev.analyse_over_c(settings)


@st.cache_data(show_spinner=False)
def _random(settings):
    return ev.analyse_random(settings)


@st.cache_data(show_spinner=False)
def _wealth():
    return ev.wealth_table()


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in irv_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎲 Information unter Risikoaversion – mehr wert oder weniger?")
st.markdown(
    """
Was ist eine Auskunft wert, die einem die Wahl zwischen einer sicheren und einer riskanten Alternative erleichtert? Für einen **risikoneutralen** Entscheider ist es der
**Erwartungswert-Wert** (EVPI bei vollständiger Information, EVSI bei einem Test). Hier wird der Wert als **Zahlungsbereitschaft** eines **risikoscheuen** Entscheiders
gerechnet (Exponentialnutzen, Risikotoleranz ρ) und mit dem Erwartungswert-Wert verglichen: Er kann **kleiner** sein und **größer**, je nach ρ. Das Vehikel ist ein
**ausgedachtes Zahlenbeispiel** (Kapazitätsfall: G groß bauen +200 GE bei hoher, −100 GE bei niedriger Nachfrage; K klein/mieten sicher +30 GE; P(hoch) = 1/2): ein
**Modell mit erfundenen Auszahlungen, kein Fall**. Zweiter Teil der Frage: Wann ist ein **Test** für den einen wertlos und für den anderen nicht?

Weiter unten: **❓ Kernfragen**, fünf Experimente (**🔬**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**. Die Seite gehört zur
Entscheidungsanalyse und verbindet den Wert eines Tests im Erwartungswert mit der Risikoeinstellung.
"""
)

with st.expander("So funktioniert die Rechnung", expanded=True):
    st.markdown(
        """
1. **Nutzen und Sicherheitsäquivalent.** Der Entscheider bewertet Auszahlungen x mit u(x) = 1 − e^(−x/ρ); das **Sicherheitsäquivalent** einer Lotterie ist der sichere Betrag mit demselben
   Erwartungsnutzen. Je kleiner die Risikotoleranz ρ (in GE), desto stärker die Risikoscheu; ρ = ∞ ist der Erwartungswert.
2. **Wert der Information als Zahlungsbereitschaft.** EVPI_SÄ = Sicherheitsäquivalent mit Hellsicht minus Sicherheitsäquivalent der besten Wahl ohne Information; EVPI_EW dasselbe mit Erwartungswerten.
   **Verhältnis = EVPI_SÄ / EVPI_EW**; der Nenner ist der Erwartungswert-Wert.
3. **Warum es kein Gesetz gibt:** EVPI_SÄ − EVPI_EW = Pr0 − Pr_perf, die Risikoprämie der Wahl ohne Information minus die der Hellsicht-Lotterie. Welche größer ist, hängt an ρ und am Fall.
4. **Test:** symmetrisch, Trefferquote a (Sensitivität = Spezifität), Vorab P(hoch). EVSI ist genau dann positiv, wenn der Test die Wahl ändern kann, also ab einer Schwelle a*(ρ).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Fall (ausgedacht, in GE)**")
    gh = st.slider("G bei hoher Nachfrage", *bounds("gh_input"), key="gh_input", step=1.0, help="Auszahlung der riskanten Alternative G im Zustand „hoch“.")
    gl = st.slider("G bei niedriger Nachfrage", *bounds("gl_input"), key="gl_input", step=1.0, help="Auszahlung von G im Zustand „niedrig“.")
    c = st.slider("K (sicher)", *bounds("c_input"), key="c_input", step=1.0, help="Sichere Auszahlung der Alternative K, in beiden Zuständen gleich.")
    p = st.slider("P(hoch)", *bounds("p_input"), key="p_input", step=0.01, help="Vorab-Wahrscheinlichkeit des Zustands „hoch“.")
    st.markdown("**Risikoeinstellung und Test**")
    neutral = st.toggle("Risikoneutral (ρ = ∞)", key="neutral_toggle", help="Erwartungswert statt Sicherheitsäquivalent; dann ist die Risikotoleranz ohne Wirkung.")
    rho = st.number_input("Risikotoleranz ρ (GE)", *bounds("rho_input"), key="rho_input", step=1.0, format="%.2f", disabled=neutral,
                          help="Je kleiner, desto stärker die Risikoscheu. Bei ρ = ∞ (Schalter oben) ist der Regler ohne Wirkung.")
    a = st.slider("Trefferquote a des Tests", *bounds("a_input"), key="a_input", step=0.01, help="Sensitivität = Spezifität; 0,5 ist ein Test ohne Aussage, 1 ist Hellsicht.")

sync_query_params({
    "gh_input": float(gh), "gl_input": float(gl), "c_input": float(c), "p_input": float(p), "rho_input": float(rho), "neutral_toggle": bool(neutral), "a_input": float(a),
    "dist_select": st.session_state.get("dist_select", "G1"), "nprob_input": int(st.session_state.get("nprob_input", C.DEFAULT_N_PROB)),
    "rhoz_select": float(st.session_state.get("rhoz_select", C.DEFAULT_RHO_Z)), "seed_input": int(st.session_state.get("seed_input", C.DEFAULT_SEED)),
})

settings = ev.Settings(
    float(gh), float(gl), float(c), float(p), float(rho), bool(neutral), float(a),
    st.session_state.get("dist_select", "G1"), int(st.session_state.get("nprob_input", C.DEFAULT_N_PROB)), int(st.session_state.get("seed_input", C.DEFAULT_SEED)),
    float(st.session_state.get("rhoz_select", C.DEFAULT_RHO_Z)),
)
an = _case(settings)
case = an.case
dominated = case.dominated
now, ne = an.now, an.neutral_vals

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
st.caption(f"Eingestellter Fall: G = {ev.de(case.gh, 0)} / {ev.de(case.gl, 0)} GE (hoch / niedrig), K = {ev.de(case.c, 0)} GE sicher, P(hoch) = {ev.de(case.p, 2)}; ρ = {ev.rho_text(an.rho)} GE. Ausgedachte Auszahlungen.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Wahl ohne Information", f"{ev.choice_name(now.k_ce)} (Sicherheitsäquivalent)", delta=f"Erwartungswert wählt {ev.choice_name(ne.k_ew)}", delta_color="off")
m2.metric("Erwartungswert-Wert EVPI_EW", f"{ev.de(ne.evpi_ew)} GE", delta="Nenner des Verhältnisses", delta_color="off")
m3.metric("Zahlungsbereitschaft EVPI_SÄ", f"{ev.de(now.evpi_ce)} GE", delta=f"{ev.de(now.evpi_ce - ne.evpi_ew, 2, sign=True)} GE gegen EVPI_EW", delta_color="off")
m4.metric("Verhältnis EVPI_SÄ / EVPI_EW", ev.de(now.ratio, 3) if ne.evpi_ew > 0 else "–", delta="1 = Erwartungswert", delta_color="off")

# --- Kernfragen ----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfragen")
st.markdown("**1. Ist Information bei Risikoaversion mehr oder weniger wert?** (Experiment 1)  **2. Woran hängt das?** (Experimente 2, 3, 5)  **3. Und ein Test?** (Experiment 4)")
kind, text = ev.verdict_core(an.rho, now.ratio if ne.evpi_ew > 0 else None, now.pr0, now.pr_perf, now.evsi_ew, now.evsi_ce, dominated)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Eine Zahl, zwei Richtungen")
st.caption("Regler in der Seitenleiste: Fall, ρ. Die Kurve zeigt die Zahlungsbereitschaft für vollständige Information über ρ (1 bis 5000 GE); Zähleinheit der Kurve: ein Wert von ρ.")
st.plotly_chart(build_curve(an.grid, an.evpi_curve, ne.evpi_ew, an.rho, an.rho_star, an.crossings, now.evpi_ce, dominated), width="stretch", key="curve_chart")
tab = pd.DataFrame({
    "Größe": ["Wahl ohne Information (Sicherheitsäquivalent)", "Sicherheitsäquivalent von G (GE)", "Sicherheitsäquivalent von K (GE)", "Sicherheitsäquivalent mit Hellsicht (GE)",
              "Zahlungsbereitschaft EVPI_SÄ (GE)", "Erwartungswert-Wert EVPI_EW (GE)", "Verhältnis EVPI_SÄ / EVPI_EW"],
    "Wert": [ev.choice_name(now.k_ce), ev.de(an.ce_g), ev.de(case.c), ev.de(now.cperf), ev.de(now.evpi_ce), ev.de(ne.evpi_ew), ev.de(now.ratio, 3) if ne.evpi_ew > 0 else "–"],
})
st.dataframe(tab, hide_index=True, width="stretch")
star_val = an.at_star.evpi_ce if an.at_star is not None else None
kind, text = ev.verdict_curve(an.rho, now.evpi_ce, ne.evpi_ew, an.rho_star, star_val, an.crossings, dominated)
getattr(st, kind)(text)
st.caption("Ändert man die Auszahlungen, rechnet die App ρ* und die Kreuzung neu; die Zahlen der README gelten nur für die Voreinstellung.")

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Warum? Zwei Risikoprämien")
st.caption("Regler in der Seitenleiste: ρ (und der Fall; Voreinstellung „Erwartungswert nimmt die sichere“ zeigt den Fall Pr0 = 0). Pr0 = bester Erwartungswert minus bestes Sicherheitsäquivalent ohne Information; Pr_perf = dasselbe für die Hellsicht-Lotterie.")
st.plotly_chart(build_waterfall(ne.evpi_ew, now.pr0, now.pr_perf, now.evpi_ce), width="stretch", key="waterfall_chart")
ew_takes_sure = case.e_g <= case.c
kind, text = ev.verdict_decomp(an.rho, ne.evpi_ew, now.pr0, now.pr_perf, now.evpi_ce, ew_takes_sure and not dominated, dominated)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Wie oft ist es mehr, wie oft weniger? Zufallsprobleme")
st.caption(
    "Zufällig gezogene Probleme mit zwei Alternativen und zwei Zuständen; gezählt werden nur **nicht dominierte** Probleme (keine Alternative ist in beiden Zuständen mindestens so gut wie die andere). "
    "Rechenzeit unter einer Sekunde; Trefferquote a aus der Seitenleiste."
)
r1, r2, r3, r4 = st.columns(4)
r1.selectbox("Verteilung der Probleme", C.LIVE_DISTS, key="dist_select", format_func=lambda k: S.DISTS[k].label)
r2.slider("Zahl der Probleme", *bounds("nprob_input"), key="nprob_input", step=C.N_PROB_STEP)
r3.select_slider("Risikotoleranz ρ der Probleme (GE)", options=C.RHO_Z_OPTIONS, key="rhoz_select", format_func=lambda x: f"{x:g}")
r4.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
r4.button("🎲 Neue Zufallsprobleme", on_click=randomize_seed, width="stretch")
with st.spinner("Ziehe Probleme und rechne …"):
    rr = _random(settings)
stt = rr.stats
if stt.n_nd:
    st.plotly_chart(build_shares(stt), width="stretch", key="shares_chart")
    st.plotly_chart(build_ratio_hist(rr.ratios), width="stretch", key="ratio_hist")
    ex_rows = []
    for name, label in (("bigger", "Wert größer"), ("smaller", "Wert kleiner")):
        if name in rr.examples:
            pp, AA, e_ce, e_ew = rr.examples[name]
            ex_rows.append({"Richtung": label, "P(hoch)": ev.de(pp, 3), "Alternative 1 (hoch; niedrig)": f"{ev.de(AA[0, 0], 0)}; {ev.de(AA[0, 1], 0)}", "Alternative 2 (hoch; niedrig)": f"{ev.de(AA[1, 0], 0)}; {ev.de(AA[1, 1], 0)}",
                            "EVPI_SÄ (GE)": ev.de(e_ce), "EVPI_EW (GE)": ev.de(e_ew)})
    if ex_rows:
        st.markdown("**Je ein Beispielproblem (das erste dieser Richtung in der Ziehung):**")
        st.dataframe(pd.DataFrame(ex_rows), hide_index=True, width="stretch")
kind, text = ev.verdict_random(stt, ev.frozen_spread_at(50.0))
getattr(st, kind)(text)

with st.expander("📊 Vorgerechnete Messung: alle fünf Verteilungen, 200 000 Probleme, Faustregel"):
    fz = ev.frozen()
    if fz is None:
        st.warning("Die vorgerechnete Messung (data/irv_frozen.json) fehlt.")
    else:
        st.caption("**Vorgerechnet** mit `tools/irv_make_frozen.py` (nicht live gerechnet); Zähleinheit: nicht dominierte Probleme; Test mit Trefferquote 0,8.")
        rows = []
        for name in C.DIST_ORDER:
            e = fz["dists"][name]
            row = {"Verteilung": S.DISTS[name].label.split(":")[0], "Probleme (gezogen / nicht dominiert)": f"{ev.de_int(e['n'])} / {ev.de_int(e['n_nd'])}", "Zufalls-Seed": e["seed"]}
            for r in C.FROZEN_DIST_RHOS:
                row[f"größer bei ρ = {r:g} (%)"] = round(100.0 * e["bigger"][str(float(r))] / e["n_nd"], 1)
            rows.append(row)
        cfg = {f"größer bei ρ = {r:g} (%)": st.column_config.NumberColumn(format="%.1f %%") for r in C.FROZEN_DIST_RHOS}
        st.markdown("**Anteil „Zahlungsbereitschaft größer als Erwartungswert-Wert“ nach Verteilung** (je 100 000 gezogene Probleme):")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config=cfg)
        for name in C.DIST_ORDER:
            st.caption(S.DISTS[name].label)
        m = fz["main"]
        rows = []
        for r in C.FROZEN_RHOS:
            d = m["rows"][str(float(r))]
            n = d["n_nd"]
            rows.append({"ρ (GE)": r, "größer": 100.0 * d["bigger"] / n, "kleiner": 100.0 * d["smaller"] / n, "Wahl kippt": 100.0 * d["choice_differs"] / n,
                         "EVSI_EW > 0, EVSI_SÄ = 0": 100.0 * d["ew_pos_ce0"] / n, "EVSI_EW = 0, EVSI_SÄ > 0": 100.0 * d["ew0_ce_pos"] / n, "beide 0": 100.0 * d["both0"] / n})
        st.markdown(f"**Verteilung G1, {ev.de_int(m['n'])} gezogene Probleme, {ev.de_int(m['rows']['20.0']['n_nd'])} nicht dominiert, Zufalls-Seed {m['seed']}, Trefferquote {ev.de(m['a'], 1)}:**")
        pcols = {k: st.column_config.NumberColumn(format="%.1f %%") for k in rows[0] if k != "ρ (GE)"}
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={**pcols, "ρ (GE)": st.column_config.NumberColumn(format="%g")})
        faust = []
        for r in C.FROZEN_FAUST_RHOS:
            d = m["faust"][str(float(r))]
            faust.append({"ρ (GE)": r, "Regel R1 trifft": 100.0 * d["r1"] / d["n_direction"], "Regel R2 trifft": 100.0 * d["r2"] / d["n_direction"]})
        st.markdown("**Faustregel „Information senkt die Varianz“** (R1: Varianz der vom Risikoscheuen gewählten Alternative über der Varianz der Hellsicht-Lotterie ⇒ Wert größer; R2: mit der nach Erwartungswert gewählten Alternative); Anteil der Probleme, in denen die Regel die Richtung trifft:")
        st.dataframe(pd.DataFrame(faust), hide_index=True, width="stretch", column_config={"ρ (GE)": st.column_config.NumberColumn(format="%g"),
                     "Regel R1 trifft": st.column_config.NumberColumn(format="%.1f %%"), "Regel R2 trifft": st.column_config.NumberColumn(format="%.1f %%")})
        st.caption("Die Regel ist eine Näherung für große ρ (Entwicklung zweiter Ordnung des Sicherheitsäquivalents), keine Regel für alle ρ.")

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Ein Test, wertlos für wen?")
st.caption("Regler in der Seitenleiste: Trefferquote a, ρ und der Fall. Zähleinheit der Kurve: ein Wert von ρ; die Zählung darunter nimmt die Zufallsprobleme aus Experiment 3.")
cc1, cc2 = st.columns([3, 2])
cc1.plotly_chart(build_threshold(case, an.rho, a, an.rho_star), width="stretch", key="threshold_chart")
cc2.plotly_chart(build_evsi_bars(ne.evsi_ew, now.evsi_ce), width="stretch", key="evsi_chart")
kind, text = ev.verdict_test(an.rho, a, ne.evsi_ew, now.evsi_ce, an.a_star_ew, an.a_star_now, an.windows, dominated)
getattr(st, kind)(text)
kind, text = ev.verdict_random_test(stt)
getattr(st, kind)(text)
if an.rho_zero is not None:
    st.caption(f"Unter ρ = {ev.de(an.rho_zero, 1)} GE ist EVSI_SÄ für diese Trefferquote exakt 0.")

st.markdown("---")

# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Bei Indifferenz am größten")
st.caption("Regler in der Seitenleiste: sichere Auszahlung K (die Kurve läuft über alle c), ρ. Der Wert der Information, wenn die sichere Auszahlung c wäre; Raster mit 701 Punkten über die Auszahlungen des Falls plus je ein Viertel der Spanne an jedem Rand.")
oc = _over_c(settings)
st.plotly_chart(build_over_c(oc, case.c), width="stretch", key="over_c_chart")
step = float(oc.cs[1] - oc.cs[0])
kind, text = ev.verdict_indifference(an.rho, oc.ce_g, oc.value_at_ce_g, oc.c_max_grid, oc.ew_indiff, step, dominated)
getattr(st, kind)(text)

st.markdown("---")

with st.expander("🔎 Voraussetzung: Vermögen (Delta-Eigenschaft)"):
    st.markdown(
        "Beim Exponentialnutzen hängt die Zahlungsbereitschaft **nicht** am Vermögen (Delta-Eigenschaft). Bei einem Potenznutzen u(z) = z^(1−γ)/(1−γ) (γ = 1: Logarithmus) auf dem Endvermögen z "
        "ist das anders: Die Tabelle zeigt die Zahlungsbereitschaft für Hellsicht im Kapazitätsfall der Voreinstellung (+200/−100 gegen +30, P(hoch) = 1/2), **nicht** den Fall aus der Seitenleiste."
    )
    wt = _wealth()
    wrows = [{"Vermögen w (GE)": w, **{f"Potenznutzen γ = {g:g}": wt["power"][g][i] for g in wt["power"]}, f"Exponentialnutzen ρ = {wt['rho']:g}": wt["exp"]} for i, w in enumerate(wt["wealths"])]
    wcfg = {k: st.column_config.NumberColumn(format="%.2f") for k in wrows[0] if k != "Vermögen w (GE)"}
    st.dataframe(pd.DataFrame(wrows), hide_index=True, width="stretch", column_config={**wcfg, "Vermögen w (GE)": st.column_config.NumberColumn(format="%g")})
    st.plotly_chart(build_wealth(wt), width="stretch", key="wealth_chart")
    kind, text = ev.verdict_wealth(wt)
    getattr(st, kind)(text)
    st.caption("Der Exponentialwert ist nach der Delta-Eigenschaft eingetragen; die Rechnung mit explizitem Vermögen läuft ab etwa w = 1000 GE bei ρ = 300 in den Unterlauf von e^(−w/ρ) und wird in den Tests bis w = 1000 geprüft.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Exponentialnutzen** (konstante absolute Risikoscheu) | Bei Potenznutzen hängt die Zahlungsbereitschaft am Vermögen (Expander oben, drei Werte von γ, ein Beispiel); andere Nutzenfamilien sind nicht gerechnet. | Nachbar-Demos zu Nutzenfunktion und Risikoeinstellung |
| **Zwei Alternativen, zwei Zustände, symmetrischer Test** | Mehr Zustände, mehr Alternativen und asymmetrische Tests sind nicht gezählt; die Zerlegung gilt dort per Definition, die Anteile sind nicht gemessen. | – |
| **Sicheres Vermögen** | Bei unsicherem Anfangsvermögen gilt keine allgemeine Monotonie (nur als Suchtreffer bekannt, nicht nachgerechnet). | – |
| **Verteilung der Zufallsprobleme** | Der Anteil „größer“ hängt an der Verteilung (bei ρ = 50 je nach Verteilung etwa 41 bis 72 %); er ist eine Eigenschaft der Ziehung, keine Rate in der Welt. | – |
| **Ein Test, nicht mehrere** | Mehrere Tests zugleich unter Risikoaversion sind nicht gerechnet. | Nachbar-Demo zum Wert eines Tests |
| **Erwartungsnutzen selbst** | Jede Rechnung bleibt im Erwartungsnutzen; wo er an Grenzen stößt, steht in einer Nachbar-Demo. | Nachbar-Demo zur Grenze des Erwartungsnutzens |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben:** zwei Alternativen $G$ (zahlt $g_h$ bei „hoch“, $g_l$ bei „niedrig“) und $K$ (zahlt $c$ sicher), $P(\text{hoch}) = p$, Risikotoleranz $\rho > 0$, ein Test mit Trefferquote $a$.
**Gesucht:** der Wert der Information für den Risikoscheuen (Zahlungsbereitschaft) im Vergleich zum Risikoneutralen, die Richtung des Unterschieds und die Schwelle der Trefferquote.

| Symbol | Bedeutung |
|---|---|
| $x$ | Auszahlung in GE (Gewinn, größer ist besser) |
| $\rho$ | Risikotoleranz in GE; $\rho \to \infty$ ist der Erwartungswert |
| $u(x)$ | Nutzen $1 - e^{-x/\rho}$ |
| $CE(L)$ | Sicherheitsäquivalent der Lotterie $L$ |
| $E_0,\ C_0$ | bester Erwartungswert bzw. bestes Sicherheitsäquivalent **ohne** Information |
| $E_{\mathrm{perf}},\ C_{\mathrm{perf}}$ | Erwartungswert bzw. Sicherheitsäquivalent der Hellsicht-Lotterie (je Zustand die beste Alternative) |
| $\mathrm{Pr}_0 = E_0 - C_0$ | Risikoprämie der Wahl ohne Information |
| $\mathrm{Pr}_{\mathrm{perf}} = E_{\mathrm{perf}} - C_{\mathrm{perf}}$ | Risikoprämie der Hellsicht-Lotterie |
| $\mathrm{EVPI}_{S\ddot A},\ \mathrm{EVPI}_{EW}$ | Wert der Hellsicht als Zahlungsbereitschaft bzw. im Erwartungswert (**Nenner des Verhältnisses: $\mathrm{EVPI}_{EW}$**) |
| $a,\ a^*(\rho)$ | Trefferquote (Sensitivität = Spezifität), Schwelle, ab der der Test die Wahl ändert |
| $\rho^*$ | Kipppunkt: $CE(G) = c$; darunter wählt der Risikoscheue $K$, darüber $G$ |
| dominiert | eine Alternative ist in beiden Zuständen mindestens so gut wie die andere (Gleichheit zählt); dort ist jeder Informationswert 0 |

**Nutzen und Sicherheitsäquivalent:**
$$u(x) = 1 - e^{-x/\rho}, \qquad CE(L) = -\rho \ln \mathbb{E}\!\left[e^{-x/\rho}\right], \qquad \mathrm{Pr}(L) = \mathbb{E}[x] - CE(L) \ge 0 .$$

**Wert der Information als Zahlungsbereitschaft** (Howard und Matheson 2005, Abschn. 15; unter Risikoaversion nur mit dieser Definition sinnvoll):
$$\mathrm{EVPI}_{S\ddot A} = C_{\mathrm{perf}} - C_0, \qquad \mathrm{EVPI}_{EW} = E_{\mathrm{perf}} - E_0, \qquad \mathrm{EVSI}_{S\ddot A} = C_{\mathrm{test}} - C_0 .$$

**Zerlegung (Identität aus den Definitionen, kein Satz mit Bedingungen):**
$$\mathrm{EVPI}_{S\ddot A} - \mathrm{EVPI}_{EW} = (E_0 - C_0) - (E_{\mathrm{perf}} - C_{\mathrm{perf}}) = \mathrm{Pr}_0 - \mathrm{Pr}_{\mathrm{perf}} .$$
Für den Test steht $\mathrm{Pr}_{\mathrm{test}} = E_{\mathrm{test}} - C_{\mathrm{test}}$ an der Stelle von $\mathrm{Pr}_{\mathrm{perf}}$. Ist die nach Erwartungswert beste Alternative sicher, so ist $\mathrm{Pr}_0 = 0$ und der Unterschied $-\mathrm{Pr}_{\mathrm{perf}} \le 0$.

**Schwelle der Trefferquote** (Vorab $p$, Posterior nach „+“: $\frac{pa}{pa + (1-p)(1-a)}$, nach „−“: $\frac{p(1-a)}{p(1-a) + (1-p)a}$; normiert so, dass $g_l < c < g_h$):
$$q^*(\rho) = \frac{1 - e^{-(c - g_l)/\rho}}{1 - e^{-(g_h - g_l)/\rho}}, \qquad o = \frac{q^*}{1 - q^*} \cdot \frac{1 - p}{p}, \qquad a^*(\rho) = \begin{cases} \dfrac{o}{1 + o} & p < q^* \\[2mm] \dfrac{1}{1 + o} & p > q^* \end{cases}$$
$\mathrm{EVSI}_{S\ddot A} > 0$ genau dann, wenn $a > a^*(\rho)$. Für $\rho \to \infty$ ist $q^*$ der Erwartungswert-Schwellenwert $(c - g_l)/(g_h - g_l)$.

**Potenznutzen** $u(z) = \frac{z^{1-\gamma}}{1-\gamma}$ ($\gamma = 1$: $\ln z$) auf dem Endvermögen $z$: die Zahlungsbereitschaft $t$ löst
$$\mathbb{E}\big[u(w - t + x_{\mathrm{perf}})\big] = \max_{\text{Alternative}} \mathbb{E}\big[u(w + x)\big] .$$

**Der Modellblock ist vollständig für zwei Alternativen und zwei Zustände;** Grenzen für mehr Zustände und Alternativen stehen oben unter „Wo die Annahmen enden“.

**Literatur und Quellenstand.** Howard/Matheson, „Influence Diagrams“, Decision Analysis 2(3), 127–143 (2005), Abschn. 15 (gelesen): Hellsicht als Obergrenze der Zahlungsbereitschaft.
Bickel, Decision Analysis 5(3), 116–128 (2008), Einleitung S. 116–117 (gelesen): berichtet, Hilton (1981) habe gezeigt, dass es keinen allgemein monotonen Zusammenhang zwischen Risikoaversion und Informationswert gibt;
Mehrez (1985) und Delquié (2008) werden dort nur zitiert (die Primärquellen sind **nicht** gelesen). Abbas u. a. (2013) ist nur als Suchtreffer bekannt. Alle Aussagen dieser Seite sind eigene Rechnungen in diesem Modell, die Quellen sind Anlass und Richtung, kein Beleg der Zahlen. Es wird keine Neuheit behauptet.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Entscheidungsanalyse: Information, Risiko, Grenzen](https://sebastianhanisch.net/konzepte-entscheidungsanalyse.html)."
)
