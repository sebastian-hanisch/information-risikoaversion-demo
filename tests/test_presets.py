"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; je Preset die erwartete Verdikt-Zeile (DEMO-PLAYBOOK §11a Punkt 7)."""

import math

import pytest

import irv_constants as C
import irv_core as K
import irv_evaluation as ev
import irv_presets as P


def settings_of(name):
    return ev.Settings(**{k: v for k, v in C.PRESETS[name].items()})


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds():
    for name, pr in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.lo is not None:
                assert spec.lo <= pr[key] <= spec.hi, (name, key)
        assert pr["dist"] in C.LIVE_DISTS and pr["rho_z"] in C.RHO_Z_OPTIONS


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS["Kapazitätsfall, stark risikoscheu (ρ = 20)"]) == ev.Settings()


def test_setting_specs_cover_every_preset_key_and_defaults_match_the_constants():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    base = C.PRESETS[next(iter(C.PRESETS))]
    for key, state_key in P.PRESET_KEYS.items():
        assert P.SETTING_SPECS[state_key].default == base[key], key


def test_kipp_constant_equals_the_computed_kipp_point_and_mini_rho_values():
    assert K.rho_star(K.CAPACITY) == pytest.approx(C.RHO_CAPACITY_STAR, abs=5e-5)
    assert math.exp(-1.0 / C.RHO_MINI_HALF) == pytest.approx(0.5, abs=1e-15) and math.exp(-1.0 / C.RHO_MINI_NINE_TENTHS) == pytest.approx(0.9, abs=1e-15)


def test_permalink_casters_clamp_and_snap():
    assert P._to_bool("1") and P._to_bool("true") and not P._to_bool("0") and not P._to_bool("x")
    assert P._to_dist("G4") == "G4" and P._to_dist("G2") == "G1" and P._to_dist("zzz") == "G1"          # G2, G3, G5 sind nicht live wählbar
    assert P._to_rho_z("48") == 50.0 and P._to_rho_z("1e9") == 1000.0


# --- je Preset die erwartete Verdikt-Zeile -----------------------------------------------------------------------------------------------------

def verdict_of(name):
    s = settings_of(name)
    an = ev.analyse_case(s)
    star = an.at_star.evpi_ce if an.at_star else None
    return an, ev.verdict_curve(an.rho, an.now.evpi_ce, an.neutral_vals.evpi_ew, an.rho_star, star, an.crossings, an.case.dominated)[1]


def test_preset_standard_reports_smaller():
    an, text = verdict_of("Kapazitätsfall, stark risikoscheu (ρ = 20)")
    assert "13,86 GE" in text and "weniger als für den Risikoneutralen" in text and an.now.ratio == pytest.approx(0.2132, abs=5e-4)


def test_preset_kipp_point_reports_the_maximum_larger():
    an, text = verdict_of("Kipppunkt (ρ = 555,8)")
    assert "mehr als für den Risikoneutralen" in text and "78,53 GE" in text and an.now.ratio == pytest.approx(1.208, abs=5e-4)


def test_preset_risk_neutral_reports_no_effect():
    an, text = verdict_of("Risikoneutral")
    assert "Verhältnis 1,000" in text and "keinen Unterschied" in text and an.now.ratio == pytest.approx(1.0, abs=1e-12)
    assert "weniger" not in text and "mehr als" not in text


def test_preset_sure_expectation_choice_never_reports_larger():
    s = settings_of("Erwartungswert nimmt die sichere")
    an = ev.analyse_case(s)
    assert an.case.e_g <= an.case.c and an.now.ratio < 1.0 and an.crossings == () and an.rho_star is None
    assert "weniger als für den Risikoneutralen" in verdict_of("Erwartungswert nimmt die sichere")[1]


def test_preset_tests_around_17_30():
    kind, text = (lambda an: ev.verdict_test(an.rho, an.a, an.neutral_vals.evsi_ew, an.now.evsi_ce, an.a_star_ew, an.a_star_now, an.windows, False))(ev.analyse_case(settings_of("Test unter 17/30 (a = 0,55) am Kipppunkt")))
    assert kind == "success" and "EVSI_EW = 0,00 GE" in text and "Für den Risikoneutralen wertlos, für den Risikoscheuen nicht" in text and "7,37 GE" in text
    an = ev.analyse_case(settings_of("Test knapp über 17/30 (a = 0,57), risikoneutral"))
    kind, text = ev.verdict_test(an.rho, an.a, an.neutral_vals.evsi_ew, an.now.evsi_ce, an.a_star_ew, an.a_star_now, an.windows, False)
    assert kind == "info" and "Der Test ändert die Wahl." in text and an.neutral_vals.evsi_ew > 0


def test_preset_random_problems_uses_rho_50_and_g1():
    s = settings_of("Zufallsprobleme (ρ = 50)")
    assert s.rho_z == 50.0 and s.dist == "G1" and s.n_prob == 5000 and s.seed == 101


def test_preset_mini_cases_report_both_directions():
    an1, t1 = verdict_of("Mini-Fall b = 1/2")
    an2, t2 = verdict_of("Mini-Fall b = 9/10")
    assert "weniger als" in t1 and an1.now.ratio == pytest.approx(0.637, abs=5e-4)
    assert "mehr als" in t2 and an2.now.ratio == pytest.approx(1.329, abs=5e-4)
    assert an1.now.k_ce == 1 and an2.now.k_ce == 0


def test_every_preset_runs_through_both_analyses_without_error():
    for name in C.PRESETS:
        s = settings_of(name)
        an = ev.analyse_case(s)
        assert math.isfinite(an.now.evpi_ce) and an.grid.shape == an.evpi_curve.shape
        oc = ev.analyse_over_c(s)
        assert math.isfinite(oc.value_at_ce_g)
