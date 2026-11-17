"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import math
import random
from dataclasses import dataclass

import streamlit as st

import irv_constants as C


def _to_bool(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "ja", "yes")


def _to_dist(v) -> str:
    v = str(v)
    return v if v in C.LIVE_DISTS else "G1"


def _to_rho_z(v) -> float:
    x = float(v)
    return min(C.RHO_Z_OPTIONS, key=lambda o: abs(o - x))


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: object
    default: object
    lo: float | None = None
    hi: float | None = None


SETTING_SPECS = {
    "gh_input": SettingSpec("gh", float, C.DEFAULT_GH, C.GH_MIN, C.GH_MAX),
    "gl_input": SettingSpec("gl", float, C.DEFAULT_GL, C.GL_MIN, C.GL_MAX),
    "c_input": SettingSpec("c", float, C.DEFAULT_C, C.C_MIN, C.C_MAX),
    "p_input": SettingSpec("p", float, C.DEFAULT_P, C.P_MIN, C.P_MAX),
    "rho_input": SettingSpec("rho", float, C.DEFAULT_RHO, C.RHO_MIN, C.RHO_MAX),
    "neutral_toggle": SettingSpec("neutral", _to_bool, False),
    "a_input": SettingSpec("a", float, C.DEFAULT_A, C.A_MIN, C.A_MAX),
    "dist_select": SettingSpec("dist", _to_dist, "G1"),
    "nprob_input": SettingSpec("nprob", int, C.DEFAULT_N_PROB, C.N_PROB_MIN, C.N_PROB_MAX),
    "rhoz_select": SettingSpec("rhoz", _to_rho_z, C.DEFAULT_RHO_Z),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"gh": "gh_input", "gl": "gl_input", "c": "c_input", "p": "p_input", "rho": "rho_input", "neutral": "neutral_toggle", "a": "a_input",
               "dist": "dist_select", "n_prob": "nprob_input", "rho_z": "rhoz_select", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = "1" if value is True else "0" if value is False else str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    return a == b


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State.
    Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS, dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das
    für jeden Regler, in der Seitenleiste und im Hauptbereich)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(_same(st.session_state.get(state_key, spec.default), preset.get(preset_key_of.get(state_key), spec.default)) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
