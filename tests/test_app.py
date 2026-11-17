"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# --- weitere Regler und Zustände (Zahlenfelder, Schalter, Auswahllisten, Randfälle) -----------------------------------------------------------

def test_number_inputs_toggle_and_selects_at_their_limits_do_not_raise():
    import irv_constants as C
    import irv_presets as P

    for key in ("rho_input", "seed_input"):
        spec = P.SETTING_SPECS[key]
        for value in (spec.lo, spec.hi):
            at = _fresh_app()
            (at.sidebar.number_input(key=key) if key == "rho_input" else at.main.number_input(key=key)).set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (key, value, [str(e) for e in at.exception])
    at = _fresh_app()
    at.sidebar.toggle(key="neutral_toggle").set_value(True).run(timeout=TIMEOUT)
    assert not at.exception and at.sidebar.number_input(key="rho_input").disabled
    at = _fresh_app()
    at.main.selectbox(key="dist_select").set_value("G4").run(timeout=TIMEOUT)
    assert not at.exception
    for option in C.RHO_Z_OPTIONS:
        at = _fresh_app()
        at.main.select_slider(key="rhoz_select").set_value(option).run(timeout=TIMEOUT)
        assert not at.exception, option


def test_dominated_and_extreme_cases_do_not_raise_and_say_so():
    """G dominiert K, K dominiert G, gleiche Auszahlungen, P(hoch) am Rand: kein Fehler, kein Nenner 0 (DEMO-PLAYBOOK §3)."""
    for settings in ({"gl_input": 300.0}, {"c_input": 400.0}, {"c_input": -300.0}, {"gh_input": 30.0, "gl_input": 30.0}, {"p_input": 0.01}, {"p_input": 0.99},
                     {"gh_input": -100.0, "gl_input": 300.0}, {"neutral_toggle": True, "a_input": 1.0}, {"rho_input": 1.0, "gh_input": 500.0, "gl_input": -300.0}):
        at = _fresh_app()
        for key, value in settings.items():
            widget = at.sidebar.toggle(key=key) if key == "neutral_toggle" else (at.sidebar.number_input(key=key) if key == "rho_input" else at.sidebar.slider(key=key))
            widget.set_value(value)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (settings, [str(e) for e in at.exception])


def test_the_page_says_the_payoffs_are_invented_and_the_example_is_a_model():
    at = _fresh_app()
    text = " ".join(m.value for m in at.markdown)
    assert "ausgedachtes Zahlenbeispiel" in text and "kein Fall" in text


def test_default_metrics_and_core_verdict():
    at = _fresh_app()
    values = {m.label: m.value for m in at.metric}
    assert values["Erwartungswert-Wert EVPI_EW"] == "65,00 GE" and values["Zahlungsbereitschaft EVPI_SÄ"] == "13,86 GE" and values["Verhältnis EVPI_SÄ / EVPI_EW"] == "0,213"
    assert any("**weniger** wert" in i.value for i in at.info)
