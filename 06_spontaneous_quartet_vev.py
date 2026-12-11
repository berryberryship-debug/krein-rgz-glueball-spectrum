#!/usr/bin/env python3
"""
Module exploratoire 06 : VEV scalaire (modèle quartique), échelle induite gamma^4(v)
et vérification algébrique de la combinaison quadratique sur (a, b, M_1^2).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class QuartetVEVModel:
    """Potentiel modèle V(phi) = 0.5 * mu2 * phi^2 + 0.25 * lam * phi^4."""
    mu2: float
    lam: float
    g_eff: float = 1.0
    m1_sq: float = 0.0
    label: str = "quartet_vev"

    def validate(self) -> None:
        if self.lam <= 0.0:
            raise ValueError("lam doit être strictement positif.")
        if self.g_eff < 0.0:
            raise ValueError("g_eff doit être positif ou nul.")

    def vev(self) -> float:
        """Retourne v = sqrt(-mu2 / lam) si mu2 < 0, sinon 0.0."""
        self.validate()
        if self.mu2 >= 0.0:
            return 0.0
        return math.sqrt(-self.mu2 / self.lam)

    def gamma4_induced(self) -> float:
        """Échelle modèle gamma^4 = (g_eff * v)^4."""
        v = self.vev()
        return (self.g_eff * v) ** 4

    def poles_k_sq(self) -> tuple[complex, complex]:
        """Racines complexes/réelles de k^4 + m1_sq * k^2 + gamma4 = 0."""
        g4 = self.gamma4_induced()
        disc = complex((self.m1_sq ** 2) - 4.0 * g4)
        root = np.sqrt(disc)
        return (-self.m1_sq + root) / 2.0, (-self.m1_sq - root) / 2.0

    def propagator_mod(self, k_sq: np.ndarray) -> np.ndarray:
        """Évalue (k^2 + m1_sq) / (k^4 + m1_sq * k^2 + gamma4)."""
        k_sq = np.asarray(k_sq, dtype=float)
        g4 = self.gamma4_induced()
        denom = (k_sq ** 2) + self.m1_sq * k_sq + g4
        safe_denom = np.where(np.abs(denom) > 1e-30, denom, np.nan)
        return (k_sq + self.m1_sq) / safe_denom

    def summary(self) -> dict:
        v = self.vev()
        g4 = self.gamma4_induced()
        p_plus, p_minus = self.poles_k_sq()
        d0 = float(self.propagator_mod(np.array([0.0]))[0])
        return {
            "label": self.label,
            "mu2": self.mu2,
            "lam": self.lam,
            "vev": v,
            "gamma4_induced": g4,
            "D_mod_at_k2_0": d0,
            "poles_k_sq": {
                "plus": [float(p_plus.real), float(p_plus.imag)],
                "minus": [float(p_minus.real), float(p_minus.imag)],
            },
        }


def delta_quad_check(a: float, b: float, m1_sq: float, Z: float = 1.0) -> dict:
    """Évalue Re[R_+ * (m_+^2)^2] et delta_quad pour un triplet (a, b, m1_sq)."""
    if b <= 0.0:
        raise ValueError("b doit être strictement positif.")
    re_term = 0.5 * Z * (3.0 * (a ** 2) - (b ** 2) - 2.0 * a * m1_sq)
    denom = (a ** 2) + (b ** 2)
    d_quad = abs(3.0 * (a ** 2) - (b ** 2) - 2.0 * a * m1_sq) / denom
    b_crit_sq = a * (3.0 * a - 2.0 * m1_sq)
    return {
        "a": a,
        "b": b,
        "m1_sq": m1_sq,
        "Re_R_plus_m_plus_sq2": re_term,
        "delta_quad": d_quad,
        "b_crit_sq": b_crit_sq,
        "b_crit_is_real": b_crit_sq >= 0.0,
    }


if __name__ == "__main__":
    models = {
        "symmetric_phase": QuartetVEVModel(mu2=0.5, lam=0.4, g_eff=1.0, m1_sq=0.0, label="symmetric"),
        "broken_gribov_toy": QuartetVEVModel(mu2=-0.4, lam=0.5, g_eff=0.8, m1_sq=0.0, label="broken_gribov"),
        "broken_rgz_like_toy": QuartetVEVModel(mu2=-0.4, lam=0.5, g_eff=0.8, m1_sq=0.35, label="broken_rgz_like"),
    }
    quad_tests = {
        "dudal_2011_config": delta_quad_check(a=0.385, b=0.546, m1_sq=2.510, Z=1.0),
        "oliveira_silva_2012_config": delta_quad_check(a=0.354, b=0.612, m1_sq=2.180, Z=1.0),
    }
    output = {
        "vev_models": {k: v.summary() for k, v in models.items()},
        "quad_identity_checks": quad_tests,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
