"""Plotly-Figuren (alle Achsen fest, `fixedrange`, damit Touch-Scrollen nicht am Diagramm hängen bleibt)."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

import irv_constants as C
import irv_core as K

_MARGIN = dict(l=60, r=20, t=30, b=55)


def _layout(fig, xtitle, ytitle, height=380, xlog=False, xrange=None, yrange=None):
    fig.update_layout(height=height, margin=_MARGIN, legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), hovermode="x unified")
    fig.update_xaxes(title=xtitle, fixedrange=True, type="log" if xlog else "linear", range=xrange)
    fig.update_yaxes(title=ytitle, fixedrange=True, range=yrange)
    return fig


def build_curve(grid, evpi_curve, evpi_ew, rho, rho_star, crossings, evpi_now, dominated=False):
    """Zahlungsbereitschaft für Hellsicht über ρ (logarithmisch) mit der Geraden des Erwartungswert-Werts, den Kennpunkten ρ_× und ρ* und dem eingestellten Punkt."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=evpi_curve, mode="lines", name="Zahlungsbereitschaft (Sicherheitsäquivalent)", line=dict(color=C.COLOR_SA, width=3)))
    fig.add_trace(go.Scatter(x=[grid[0], grid[-1]], y=[evpi_ew, evpi_ew], mode="lines", name="Erwartungswert (ρ = ∞)", line=dict(color=C.COLOR_EW, dash="dash")))
    if rho_star is not None and grid[0] <= rho_star <= grid[-1]:
        y = float(np.interp(rho_star, grid, evpi_curve))
        fig.add_trace(go.Scatter(x=[rho_star], y=[y], mode="markers", name="Kipppunkt ρ*", marker=dict(color=C.COLOR_MARK, size=12, symbol="diamond")))
    for x in crossings:
        if grid[0] <= x <= grid[-1]:
            fig.add_trace(go.Scatter(x=[x], y=[evpi_ew], mode="markers", name="Verhältnis 1 (ρ×)", marker=dict(color="black", size=9, symbol="x"), showlegend=x == crossings[0]))
    if not math.isinf(rho) and grid[0] <= rho <= grid[-1]:
        fig.add_trace(go.Scatter(x=[rho], y=[evpi_now], mode="markers", name="eingestelltes ρ", marker=dict(color=C.COLOR_BLUE, size=11, line=dict(color="white", width=1))))
    top = max(float(np.nanmax(evpi_curve)), evpi_ew, 1.0) * 1.12
    return _layout(fig, "Risikotoleranz ρ (GE, logarithmisch)", "Wert der Information (GE)", xlog=True, xrange=[math.log10(grid[0]), math.log10(grid[-1])], yrange=[0, top])


def build_waterfall(evpi_ew, pr0, pr_perf, evpi_ce):
    """EVPI_EW + Pr0 − Pr_perf = EVPI_SÄ als Wasserfall."""
    fig = go.Figure(go.Waterfall(
        x=["Erwartungswert-Wert", "+ Risikoprämie ohne Information", "− Risikoprämie der Hellsicht-Lotterie", "Zahlungsbereitschaft"],
        measure=["absolute", "relative", "relative", "total"], y=[evpi_ew, pr0, -pr_perf, evpi_ce],
        text=[f"{evpi_ew:.2f}", f"{pr0:+.2f}", f"{-pr_perf:+.2f}", f"{evpi_ce:.2f}"], textposition="outside",
        increasing=dict(marker=dict(color=C.COLOR_EW)), decreasing=dict(marker=dict(color=C.COLOR_BLUE)), totals=dict(marker=dict(color=C.COLOR_SA)),
    ))
    top = max(evpi_ew + pr0, evpi_ew, evpi_ce, 1.0) * 1.25
    lo = min(0.0, evpi_ew + pr0 - pr_perf) * 1.1
    fig.update_layout(height=360, margin=_MARGIN, showlegend=False)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(title="GE", fixedrange=True, range=[lo, top])
    return fig


def build_shares(st):
    """Anteile „größer / kleiner / gleich“ als liegende Balken (Zähleinheit: nicht dominierte Probleme)."""
    n = max(st.n_nd, 1)
    labels = ["Zahlungsbereitschaft größer", "kleiner", "gleich"]
    vals = [100.0 * st.bigger / n, 100.0 * st.smaller / n, 100.0 * st.equal / n]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker=dict(color=[C.COLOR_SA, C.COLOR_EW, C.COLOR_GREY]), text=[f"{v:.1f} %" for v in vals], textposition="outside"))
    fig.update_layout(height=230, margin=dict(l=60, r=40, t=20, b=45), showlegend=False)
    fig.update_xaxes(title="Anteil der nicht dominierten Probleme (%)", range=[0, 110], fixedrange=True)
    fig.update_yaxes(autorange="reversed", fixedrange=True)
    return fig


def build_ratio_hist(ratios, cap=3.0):
    """Histogramm des Verhältnisses EVPI_SÄ / EVPI_EW; Werte über `cap` stehen in der letzten Säule."""
    r = np.minimum(np.asarray(ratios), cap - 1e-9)
    fig = go.Figure(go.Histogram(x=r, xbins=dict(start=0, end=cap, size=0.1), marker=dict(color=C.COLOR_BLUE), name="Probleme"))
    fig.add_vline(x=1.0, line_dash="dash", line_color=C.COLOR_EW)
    fig.update_layout(height=260, margin=_MARGIN, showlegend=False, bargap=0.05)
    fig.update_xaxes(title=f"Verhältnis Zahlungsbereitschaft / Erwartungswert-Wert (Werte über {cap:g} in der letzten Säule)", range=[0, cap], fixedrange=True)
    fig.update_yaxes(title="Probleme", fixedrange=True)
    return fig


def build_threshold(case, rho, a, rho_star):
    """Schwelle der Trefferquote a*(ρ) über ρ mit der Geraden 17/30 (bzw. der Schwelle des Risikoneutralen) und dem eingestellten Punkt (ρ, a)."""
    grid = np.exp(np.linspace(math.log(1.0), math.log(C.RHO_MAX), 300))
    vals = np.array([K.a_star(case, float(r)) for r in grid], dtype=float)
    a_ew = K.a_star(case, K.INF)
    fig = go.Figure()
    if a_ew is None:                                                       # dominiert: kein Test ändert die Wahl, es gibt keine Schwelle
        fig.add_annotation(text="Eine Alternative dominiert: kein Test ändert die Wahl, es gibt keine Schwelle.", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        return _layout(fig, "Risikotoleranz ρ (GE, logarithmisch)", "Trefferquote a", height=360, xlog=True, xrange=[0, math.log10(C.RHO_MAX)], yrange=[0.48, 1.0])
    fig.add_trace(go.Scatter(x=grid, y=vals, mode="lines", name="Schwelle a*(ρ): darüber ändert der Test die Wahl", line=dict(color=C.COLOR_SA, width=3)))
    fig.add_trace(go.Scatter(x=[grid[0], grid[-1]], y=[a_ew, a_ew], mode="lines", name=f"Risikoneutral: {a_ew:.3f}", line=dict(color=C.COLOR_EW, dash="dash")))
    if rho_star is not None and grid[0] <= rho_star <= grid[-1]:
        fig.add_trace(go.Scatter(x=[rho_star], y=[0.5], mode="markers", name="Kipppunkt ρ*", marker=dict(color=C.COLOR_MARK, size=12, symbol="diamond")))
    if not math.isinf(rho):
        fig.add_trace(go.Scatter(x=[rho], y=[a], mode="markers", name="eingestellt (ρ, a)", marker=dict(color=C.COLOR_BLUE, size=11, line=dict(color="white", width=1))))
    else:
        fig.add_hline(y=a, line_color=C.COLOR_BLUE, line_dash="dot", annotation_text="eingestelltes a", annotation_position="top right")
    return _layout(fig, "Risikotoleranz ρ (GE, logarithmisch)", "Trefferquote a", height=360, xlog=True, xrange=[0, math.log10(C.RHO_MAX)], yrange=[0.48, 1.0])


def build_evsi_bars(evsi_ew, evsi_ce):
    fig = go.Figure(go.Bar(x=["Risikoneutral (EVSI_EW)", "Risikoscheu (EVSI_SÄ)"], y=[evsi_ew, evsi_ce], marker=dict(color=[C.COLOR_EW, C.COLOR_SA]), text=[f"{evsi_ew:.2f}", f"{evsi_ce:.2f}"], textposition="outside"))
    fig.update_layout(height=300, margin=_MARGIN, showlegend=False)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(title="Wert des Tests (GE)", fixedrange=True, range=[0, max(evsi_ew, evsi_ce, 1.0) * 1.3])
    return fig


def build_over_c(data, c_now):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.cs, y=data.evpi_ce, mode="lines", name="Zahlungsbereitschaft (Sicherheitsäquivalent)", line=dict(color=C.COLOR_SA, width=3)))
    fig.add_trace(go.Scatter(x=data.cs, y=data.evpi_ew, mode="lines", name="Erwartungswert", line=dict(color=C.COLOR_EW, dash="dash")))
    fig.add_vline(x=data.ce_g, line_color=C.COLOR_SA, line_dash="dot", annotation_text="c = CE(G)", annotation_position="top left")
    fig.add_vline(x=data.ew_indiff, line_color=C.COLOR_EW, line_dash="dot", annotation_text="c = E(G)", annotation_position="top right")
    fig.add_vline(x=c_now, line_color=C.COLOR_BLUE, annotation_text="eingestellt", annotation_position="bottom right")
    top = max(float(data.evpi_ce.max()), float(data.evpi_ew.max()), 1.0) * 1.15
    return _layout(fig, "sichere Auszahlung c (GE)", "Wert der Information (GE)", yrange=[0, top], xrange=[float(data.cs[0]), float(data.cs[-1])])


def build_wealth(table):
    fig = go.Figure()
    w = list(table["wealths"])
    palette = {1.0: "#4c78a8", 2.0: "#e8a33d", 4.0: "#8d6bb8"}
    for g, vals in table["power"].items():
        name = "Potenznutzen, γ = 1 (Logarithmus)" if g == 1.0 else f"Potenznutzen, γ = {g:g}"
        fig.add_trace(go.Scatter(x=w, y=vals, mode="lines+markers", name=name, line=dict(color=palette.get(g))))
    fig.add_trace(go.Scatter(x=[w[0], w[-1]], y=[table["exp"], table["exp"]], mode="lines", name=f"Exponentialnutzen (ρ = {table['rho']:g}), jedes Vermögen", line=dict(color=C.COLOR_SA, width=3)))
    fig.add_trace(go.Scatter(x=[w[0], w[-1]], y=[65.0, 65.0], mode="lines", name="Erwartungswert (65)", line=dict(color=C.COLOR_EW, dash="dash")))
    return _layout(fig, "Vermögen w (GE, logarithmisch)", "Zahlungsbereitschaft (GE)", xlog=True, xrange=[math.log10(w[0]), math.log10(w[-1])], yrange=[0, 95])
