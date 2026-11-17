"""Zufallsprobleme: zwei Alternativen, zwei Zustände, Auszahlungen und P(hoch) aus dem eigenen SplitMix64-Strom (`irv_rng`).

Jedes Problem i verbraucht feste neun Werte des Stroms (Platz 0: P(hoch); Plätze 1 bis 4: die vier Auszahlungen als ganze Zahlen bzw. erste Gleichverteilte der
Normalzahl; Plätze 5 bis 8: zweite Gleichverteilte der Normalzahl). Dadurch ändern sich die ersten Probleme nicht, wenn man mehr ziehen lässt.
Die Verteilungen heißen G1, G4 (live in der App) und G2, G3, G5 (nur in der vorgerechneten Messung)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import irv_rng as RNG

STRIDE = 9


@dataclass(frozen=True)
class Dist:
    key: str
    label: str
    p_lo: float
    p_hi: float
    kind: str                 # "int" (ganzzahlig gleichverteilt in [lo, hi]) oder "normal" (Mittel lo, Standardabweichung hi)
    lo: float
    hi: float
    sure_second: bool = False  # Alternative 2 zahlt in beiden Zuständen dasselbe (G4)


DISTS = {
    "G1": Dist("G1", "G1: ganzzahlige Auszahlungen in [−100; 200], P(hoch) in [0,1; 0,9]", 0.1, 0.9, "int", -100, 200),
    "G2": Dist("G2", "G2: wie G1, aber P(hoch) in [0,02; 0,2] (seltener guter Zustand)", 0.02, 0.2, "int", -100, 200),
    "G3": Dist("G3", "G3: Auszahlungen normalverteilt (Mittel 50, Standardabweichung 80), P(hoch) in [0,1; 0,9]", 0.1, 0.9, "normal", 50.0, 80.0),
    "G4": Dist("G4", "G4: wie G1, aber Alternative 2 ist sicher (gleiche Auszahlung in beiden Zuständen)", 0.1, 0.9, "int", -100, 200, True),
    "G5": Dist("G5", "G5: wie G1, Auszahlungen in [0; 300] (nur Gewinne)", 0.1, 0.9, "int", 0, 300),
}
LIVE_DISTS = ("G1", "G4")


def draw(dist: str, n: int, seed: int):
    """(p, A): P(hoch) je Problem (Länge n) und Auszahlungen A[i, alternative, zustand] als float."""
    d = DISTS[dist]
    raw = RNG.splitmix_array(seed, STRIDE * n).reshape(n, STRIDE)
    u = (raw >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    p = d.p_lo + (d.p_hi - d.p_lo) * u[:, 0]
    if d.kind == "int":
        pay = RNG.integers_array(raw[:, 1:5], int(d.lo), int(d.hi)).astype(float)
    else:
        pay = d.lo + d.hi * RNG.normal_from_uniforms(u[:, 1:5], u[:, 5:9])
    A = pay.reshape(n, 2, 2)                          # Spalten 1, 2: Alternative 1 (hoch, niedrig); Spalten 3, 4: Alternative 2
    if d.sure_second:
        A[:, 1, 1] = A[:, 1, 0]
    return p, A
