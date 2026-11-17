"""Die vorgerechnete Messung (`data/irv_frozen.json`) passt zum Code: `tools/irv_make_frozen.py --check` rechnet Teile neu (Hauptziehung bei zwei ρ, die sichere Alternative,
zwei Verteilungen, fünf Wiederholungen der Bandbreite) und vergleicht sie mit der Datei (Zählungen ± 2, Anteile ± 0,01, Floats relativ 1e-9); dazu Konsistenz der Datei.
Die ganze Messung (rund 1,1 Millionen gezogene Probleme, etwa fünf Sekunden) rechnet nur `python tools/irv_make_frozen.py` neu."""

import importlib.util
from pathlib import Path

import pytest

import irv_constants as C
import irv_evaluation as ev

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def fz():
    return ev.load_frozen()


def test_file_exists_and_has_all_blocks(fz):
    assert fz is not None
    assert set(fz) == {"_hinweis", "main", "dists", "scale", "sure", "band"}
    assert set(fz["main"]["rows"]) == {str(float(r)) for r in C.FROZEN_RHOS}
    assert set(fz["dists"]) == set(C.DIST_ORDER)
    for d in fz["dists"].values():
        assert set(d["bigger"]) == {str(float(r)) for r in C.FROZEN_DIST_RHOS}


def test_counts_are_consistent(fz):
    for row in fz["main"]["rows"].values():
        assert row["bigger"] + row["smaller"] + row["equal"] == row["n_nd"]
        assert row["differs_bigger"] + row["same_bigger"] == row["bigger"]
        assert row["ew_pos_ce0"] + row["ew0_ce_pos"] + row["both0"] <= row["n_nd"]
        assert row["sure_n"] + row["risky_n"] == row["n_nd"]
    for row in fz["sure"]["rows"].values():
        assert row["sure_n"] + row["risky_n"] == row["n_nd"] and row["sure_bigger"] <= row["sure_n"]


def test_check_mode_of_the_tool_recomputes_and_agrees(capsys):
    spec = importlib.util.spec_from_file_location("irv_make_frozen", ROOT / "tools" / "irv_make_frozen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.pruefen() == 0
    assert "0 Fehler" in capsys.readouterr().out


def test_file_is_valid_json_with_the_documented_seeds(fz):
    assert fz["main"]["seed"] == 101 and fz["main"]["n"] == 200000 and fz["main"]["dist"] == "G1"
    assert {k: v["seed"] for k, v in fz["dists"].items()} == C.FROZEN_DIST_SEEDS
    assert fz["sure"]["seed"] == 503 and fz["sure"]["dist"] == "G4"
