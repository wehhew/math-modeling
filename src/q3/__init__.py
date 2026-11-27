"""
Question 3 (2026 APMCM Problem B): Causal Prefix Spectral-Gas Modeling Package.

Exports canonical competition constants and package-level identifiers without
importing optional visualization or ML libraries at module import time.
"""
from __future__ import annotations

import numpy as np

SEED_DEFAULT: int = 2026

EXPECTED_TAGS: list[str] = [
    "Att01_6B03205",
    "Att02_6B03206",
    "Att03_6B03270",
    "Att04_6B03271",
    "Att05_6C02057",
    "Att06_6C02058",
    "Att07_6C02059",
    "Att08_6C02060",
    "Att09_6C02107",
    "Att10_6C02108",
]

COMMON_WL_EXPECTED: np.ndarray = np.linspace(343.0, 1022.5, 1360, dtype=np.float64)

__all__ = [
    "SEED_DEFAULT",
    "EXPECTED_TAGS",
    "COMMON_WL_EXPECTED",
]
