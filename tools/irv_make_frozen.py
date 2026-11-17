"""Erzeugt data/irv_frozen.json: die vorgerechneten Messreihen über Zufallsprobleme (Experiment 3 und die Tabellen der README).

Aufruf (aus dem Repo-Ordner, Python des Test-venv):
  python tools/irv_make_frozen.py            erzeugt die Datei (200 000 + 5 x 100 000 + 100 000 gezogene Probleme, 40 Zufalls-Seeds x 2 Größen; etwa eine Minute)
  python tools/irv_make_frozen.py --check    rechnet Teile neu (Hauptziehung bei zwei ρ, die sichere Alternative, zwei Verteilungen, fünf Wiederholungen der Bandbreite)
                                             und vergleicht sie mit der Datei: Zählungen ± 2, Anteile ± 0,01 Prozentpunkte, Floats relativ 1e-9
Der Strom kommt aus SplitMix64 (`irv_rng`), ganzzahlige Auszahlungen sind reine Ganzzahlarithmetik; Zählungen können sich zwischen Plattformen nur durch die letzte
Binärstelle von exp/log an Gleichständen (Toleranz 1e-9) ändern, daher das Band von ± 2 Zählungen."""

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import irv_constants as C  # noqa: E402
import irv_core as K  # noqa: E402
import irv_evaluation as ev  # noqa: E402
import irv_scenario as S  # noqa: E402

COUNT_BAND = 2


def key(rho: float) -> str:
    return str(float(rho))


def stats_dict(res) -> dict:
    return dataclasses.asdict(res.stats)


def main_block(rhos=C.FROZEN_RHOS, dev_rhos=(20.0, 50.0, 100.0, 300.0)) -> dict:
    m = C.FROZEN_MAIN
    p, A = S.draw(m["dist"], m["n"], m["seed"])
    out = {"dist": m["dist"], "n": m["n"], "seed": m["seed"], "a": m["a"], "rows": {}, "decomp_maxdev": {}, "gap": {}}
    for rho in rhos:
        out["rows"][key(rho)] = stats_dict(ev.random_stats(p, A, rho, m["a"], m["dist"], m["seed"]))
    nd = ~K.dominated_mask(A)
    for rho in dev_rhos:
        v, ve = K.values(p, A, rho, m["a"]), K.values(p, A, K.INF, m["a"])
        d_evpi = (v.evpi_ce - ve.evpi_ew) - (v.pr0 - v.pr_perf)
        d_evsi = (v.evsi_ce - ve.evsi_ew) - (v.pr0 - v.pr_test)
        out["decomp_maxdev"][key(rho)] = {"evpi": float(np.abs(d_evpi).max()), "evsi": float(np.abs(d_evsi).max()),
                                          "pr0_min": float(v.pr0.min()), "pr_perf_min": float(v.pr_perf.min())}
        e_ce, e_ew = v.evsi_ce[nd], ve.evsi_ew[nd]
        out["gap"][key(rho)] = {"evsi_ce_between": int(((e_ce > 1e-12) & (e_ce < 1e-6)).sum()), "evsi_ew_between": int(((e_ew > 1e-12) & (e_ew < 1e-6)).sum()),
                                "noise_ce_max": float(e_ce[e_ce < 1e-6].max()), "noise_ew_max": float(e_ew[e_ew < 1e-6].max())}
    out["faust"] = {}
    for rho in C.FROZEN_FAUST_RHOS:
        n_dir, r1, r2 = ev.variance_rule(p, A, rho, m["a"])
        out["faust"][key(rho)] = {"n_direction": n_dir, "r1": r1, "r2": r2}
    # gelockerte Gegenprobe: zwei riskante Alternativen, die nach Erwartungswert gewählte hat die kleinere Varianz (rho = 50)
    ve = K.values(p, A, K.INF, m["a"])
    v = K.values(p, A, 50.0, m["a"])
    vh = p * (1 - p)
    var_alt = np.stack([vh * (A[:, k, 0] - A[:, k, 1]) ** 2 for k in (0, 1)], axis=1)
    rows = np.arange(len(p))
    sel = nd & (var_alt[rows, ve.k_ew] < var_alt[rows, 1 - ve.k_ew])
    big = (v.evpi_ce - ve.evpi_ew) > K.TOL
    out["relaxed"] = {"rho": 50.0, "n_smaller_variance": int(sel.sum()), "n_bigger": int((sel & big).sum())}
    return out


def dists_block(dists=C.DIST_ORDER, rhos=C.FROZEN_DIST_RHOS) -> dict:
    out = {}
    for name in dists:
        seed = C.FROZEN_DIST_SEEDS[name]
        p, A = S.draw(name, C.FROZEN_DIST_N, seed)
        e = {"n": C.FROZEN_DIST_N, "seed": seed, "bigger": {}}
        for rho in rhos:
            st = ev.random_stats(p, A, rho, 0.8, name, seed).stats
            e["n_nd"] = st.n_nd
            e["bigger"][key(rho)] = st.bigger
        out[name] = e
    return out


def scale_block() -> dict:
    sc = C.FROZEN_SCALE
    p, A = S.draw(sc["dist"], sc["n"], sc["seed"])
    nd = ~K.dominated_mask(A)
    out = {"dist": sc["dist"], "n": sc["n"], "seed": sc["seed"], "rho": sc["rho"], "n_nd": int(nd.sum()), "factors": {}}
    base = K.values(p, A, sc["rho"], 0.8)
    base_big = int((((base.evpi_ce - K.values(p, A, K.INF, 0.8).evpi_ew) > K.TOL) & nd).sum())
    for s in sc["factors"]:
        vs = K.values(p, A * s, sc["rho"] * s, 0.8)
        big = int((((vs.evpi_ce - K.values(p, A * s, K.INF, 0.8).evpi_ew) > K.TOL * s) & nd).sum())
        out["factors"][key(s)] = {"bigger": big, "max_rel_dev": float(np.abs(vs.evpi_ce - s * base.evpi_ce).max() / (s * 300.0))}
    out["bigger_unscaled"] = base_big
    return out


def sure_block(rhos=None) -> dict:
    sr = C.FROZEN_SURE
    p, A = S.draw(sr["dist"], sr["n"], sr["seed"])
    out = {"dist": sr["dist"], "n": sr["n"], "seed": sr["seed"], "rows": {}}
    for rho in (rhos or sr["rhos"]):
        st = ev.random_stats(p, A, rho, 0.8, sr["dist"], sr["seed"]).stats
        out["rows"][key(rho)] = {"n_nd": st.n_nd, "sure_n": st.sure_n, "sure_bigger": st.sure_bigger, "risky_n": st.risky_n, "risky_bigger": st.risky_bigger}
    return out


def band_one(n: int, seed: int) -> tuple[float, float]:
    p, A = S.draw("G1", n, seed)
    r50 = ev.random_stats(p, A, 50.0, 0.8).stats
    r20 = ev.random_stats(p, A, 20.0, 0.8).stats
    return 100.0 * r50.bigger / r50.n_nd, 100.0 * r20.ew_pos_ce0 / r20.n_nd


def band_block(seeds=C.FROZEN_BAND_SEEDS) -> dict:
    out = {}
    for n in C.FROZEN_BAND_N:
        pairs = [band_one(n, sd) for sd in seeds]
        big = np.array([a for a, _ in pairs])
        ew = np.array([b for _, b in pairs])
        out[str(n)] = {"seeds": list(seeds), "bigger50": [float(x) for x in big], "ew_pos_ce0_20": [float(x) for x in ew],
                       "bigger50_mean": float(big.mean()), "bigger50_sd": float(big.std(ddof=1)), "bigger50_min": float(big.min()), "bigger50_max": float(big.max()),
                       "ew_pos_ce0_mean": float(ew.mean()), "ew_pos_ce0_sd": float(ew.std(ddof=1)), "ew_pos_ce0_min": float(ew.min()), "ew_pos_ce0_max": float(ew.max())}
    return out


def erzeugen():
    t0 = time.time()
    out = {"_hinweis": "erzeugt von tools/irv_make_frozen.py; Zufalls-Seed, Verteilung und Zahl der Probleme stehen je Eintrag; Zähleinheit: nicht dominierte Probleme"}
    for name, fn in (("main", main_block), ("dists", dists_block), ("scale", scale_block), ("sure", sure_block), ("band", band_block)):
        out[name] = fn()
        print(f"  {name} fertig ({time.time() - t0:.0f} s)", flush=True)
    path = ROOT / C.FROZEN_FILE
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path} geschrieben ({time.time() - t0:.0f} s)")


def _close(a, b) -> bool:
    return abs(a - b) <= COUNT_BAND if isinstance(a, int) and isinstance(b, int) else abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def pruefen() -> int:
    path = ROOT / C.FROZEN_FILE
    if not path.exists():
        print("Datei fehlt")
        return 1
    fz = json.loads(path.read_text(encoding="utf-8"))
    bad = total = 0

    def vergleiche(name, neu, alt):
        nonlocal bad, total
        for k, v in neu.items():
            total += 1
            ok = _close(v, alt[k]) if isinstance(v, (int, float)) and not isinstance(v, bool) else v == alt[k]
            if not ok:
                bad += 1
                print(f"ABWEICHUNG {name}.{k}: neu {v}, Datei {alt[k]}")

    m = fz["main"]
    p, A = S.draw(m["dist"], m["n"], m["seed"])
    for rho in (20.0, 300.0):
        neu = stats_dict(ev.random_stats(p, A, rho, m["a"], m["dist"], m["seed"]))
        vergleiche(f"main.rows.{key(rho)}", neu, m["rows"][key(rho)])
    neu_sure = sure_block()
    for k, row in neu_sure["rows"].items():
        vergleiche(f"sure.{k}", row, fz["sure"]["rows"][k])
    neu_d = dists_block(("G3", "G4"), (50.0,))
    for name, e in neu_d.items():
        total += 1
        if not _close(e["bigger"][key(50.0)], fz["dists"][name]["bigger"][key(50.0)]):
            bad += 1
            print(f"ABWEICHUNG dists.{name}")
    for n in C.FROZEN_BAND_N:
        for i, sd in enumerate(C.FROZEN_BAND_SEEDS[:5]):
            a, b = band_one(n, sd)
            total += 2
            if abs(a - fz["band"][str(n)]["bigger50"][i]) > 0.01 or abs(b - fz["band"][str(n)]["ew_pos_ce0_20"][i]) > 0.01:
                bad += 1
                print(f"ABWEICHUNG band.{n}.{sd}")
    print(f"GESAMT: {total} Prüfungen, {bad} Fehler")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(pruefen())
    erzeugen()
