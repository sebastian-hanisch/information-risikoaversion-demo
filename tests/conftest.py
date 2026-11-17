"""Gemeinsame Fixtures: der Mini-Fall, an dem jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import irv_core as K  # noqa: E402


@pytest.fixture
def mini():
    """Mini-Fall zum Nachrechnen von Hand: G zahlt +6 bei hoch und −2 bei niedrig, K zahlt +1 sicher, P(hoch) = 1/2 (Einheit frei)."""
    return K.Case(6.0, -2.0, 1.0, 0.5)
