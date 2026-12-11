#!/usr/bin/env python3
"""
Module exploratoire 06 (Branche B) :
  1. Modèle jouet de brisure spontanée scalaire / quartet : potentiel effectif
     V(phi) = 0.5 * mu2 * phi^2 + 0.25 * lam * phi^4, émergence d'une valeur
     moyenne dans le vide v != 0 et d'une échelle induite gamma^4(v) = (g_eff * v)^4.
  2. Audit algébrique de la combinaison quadratique Re[R_+ (m_+^2)^2] et de
     l'indicateur adimensionnel delta_quad sur les jeux de config_lattice_su3.json.

Statut : module exploratoire distinct des théorèmes certifiés T1-T15 (modules 01-05).
Ne constitue pas une dérivation de la constante cosmologique Lambda.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np

try:
    from rgz_param_bridge import lambda_form_to_config_schema
except ImportError:
    lambda_form_to_config_schema = None  # type: ignore[assignment]


FALLBACK_LATTICE_DATASETS: dict[str, dict[str, Any]] = {
    "dudal_2011": {
        "source": "Dudal, Oliveira, Vandersickel, Phys. Rev. D 84, 065039 (2011)",
        "a": 0.385,
        "b": 0.546,
        "M1_sq": 2.510,
        "Z": 1.0,
    },
    "oliveira_silva_2012": {
        "source": "Oliveira, Silva, Phys. Rev. D 86, 114513 (2012)",
        "a": 0.354,
        "b": 0.612,
        "M1_sq": 2.180,
        "Z": 1.0,
    },
    "cucchieri_mendes_2010": {
        "source": "Cucchieri, Mendes, Phys. Rev. D 81, 016005 (2010)",
        "a": 0.280,
        "b": 0.490,
        "M1_sq": 1.850,
        "Z": 1.0,
    },
}


@dataclass(frozen=True)
class QuartetVEVModel:
    """Potentiel effectif jouet V(phi) = 0.5 * mu2 * phi^2 + 0.25 * lam * phi^4."""
    mu2: float
    lam: float
    g_eff: float = 1.0
    m1_sq: float = 0.0
    label: str = "quartet_vev"

    def validate(self) -> None:
        if self.lam <= 0.0:
            raise ValueError("Le couplage quartique lam doit être strictement positif.")
        if self.g_eff < 0.0:
            raise ValueError("Le couplage effectif g_eff doit être positif ou nul.")

    def vev(self) -> float:
        """Retourne v = sqrt(-mu2 / lam) si mu2 < 0, sinon 0.0."""
        self.validate()
        if self.mu2 >= 0.0:
            return 0.0
        return math.sqrt(-self.mu2 / self.lam)

    def gamma4_induced(self) -> float:
        """Échelle induite gamma^4(v) = (g_eff * v)^4."""
        v = self.vev()
        return (self.g_eff * v) ** 4

    def poles_k_sq(self) -> tuple[complex, complex]:
        """Racines complexes ou réelles de k^4 + m1_sq * k^2 + gamma^4(v) = 0."""
        g4 = self.gamma4_induced()
        disc = complex((self.m1_sq ** 2) - 4.0 * g4)
        root = np.sqrt(disc)
        return (-self.m1_sq + root) / 2.0, (-self.m1_sq - root) / 2.0

    def propagator_mod(self, k_sq: np.ndarray) -> np.ndarray:
        """Évalue D_mod(k^2) = (k^2 + m1_sq) / (k^4 + m1_sq * k^2 + gamma^4(v))."""
        k_sq_arr = np.asarray(k_sq, dtype=float)
        g4 = self.gamma4_induced()
        denom = (k_sq_arr ** 2) + self.m1_sq * k_sq_arr + g4
        safe_denom = np.where(np.abs(denom) > 1e-30, denom, np.nan)
        return (k_sq_arr + self.m1_sq) / safe_denom

    def summary(self) -> dict[str, Any]:
        v = self.vev()
        g4 = self.gamma4_induced()
        p_plus, p_minus = self.poles_k_sq()
        d0_val = float(self.propagator_mod(np.array([0.0]))[0])
        return {
            "label": self.label,
            "mu2": self.mu2,
            "lam": self.lam,
            "g_eff": self.g_eff,
            "m1_sq": self.m1_sq,
            "vev": v,
            "gamma4_induced": g4,
            "D_mod_at_k2_0": None if math.isnan(d0_val) else d0_val,
            "has_complex_conjugate_poles": abs(p_plus.imag) > 1e-12,
            "poles_k_sq": {
                "plus": [float(p_plus.real), float(p_plus.imag)],
                "minus": [float(p_minus.real), float(p_minus.imag)],
            },
        }


def delta_quad_check(a: float, b: float, m1_sq: float, Z: float = 1.0) -> dict[str, Any]:
    """
    Évalue l'identité algébrique Re[R_+ (m_+^2)^2] = (Z/2)*(3a^2 - b^2 - 2a*M1_sq)
    et l'indicateur adimensionnel delta_quad = |3a^2 - b^2 - 2a*M1_sq| / (a^2 + b^2).
    """
    if b <= 0.0:
        raise ValueError("Le paramètre b doit être strictement positif (b > 0).")
    if Z <= 0.0:
        raise ValueError("Le facteur Z doit être strictement positif.")

    comb = 3.0 * (a ** 2) - (b ** 2) - 2.0 * a * m1_sq
    re_term = 0.5 * Z * comb
    denom = (a ** 2) + (b ** 2)
    d_quad = abs(comb) / denom
    b_crit_sq = a * (3.0 * a - 2.0 * m1_sq)

    return {
        "a": float(a),
        "b": float(b),
        "M1_sq": float(m1_sq),
        "Z": float(Z),
        "Re_R_plus_m_plus_sq2": float(re_term),
        "delta_quad": float(d_quad),
        "b_crit_sq": float(b_crit_sq),
        "b_crit_is_real": bool(b_crit_sq >= 0.0),
    }


def load_lattice_datasets(config_path: str = "config_lattice_su3.json") -> dict[str, dict[str, Any]]:
    """Charge config_lattice_su3.json (hors limite GZ sans masse a=0) ou utilise le fallback."""
    path = Path(config_path)
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        datasets = raw.get("datasets", raw)
        return {
            k: v for k, v in datasets.items()
            if k != "gz_minimal_limit" and float(v.get("b", 0.0)) > 0.0
        }
    return FALLBACK_LATTICE_DATASETS


def run_exploratory_vev_audit(config_path: str = "config_lattice_su3.json") -> dict[str, Any]:
    """Exécute les scénarios VEV jouets et l'audit algébrique delta_quad."""
    vev_scenarios = {
        "symmetric_phase": QuartetVEVModel(
            mu2=+0.50, lam=0.40, g_eff=1.0, m1_sq=0.0, label="symmetric_phase"
        ),
        "broken_gribov_toy": QuartetVEVModel(
            mu2=-0.40, lam=0.50, g_eff=0.8, m1_sq=0.0, label="broken_gribov_toy"
        ),
        "broken_rgz_like_toy": QuartetVEVModel(
            mu2=-0.40, lam=0.50, g_eff=0.8, m1_sq=0.35, label="broken_rgz_like_toy"
        ),
    }

    datasets = load_lattice_datasets(config_path=config_path)
    quad_results: dict[str, Any] = {}
    for name, cfg in datasets.items():
        m1_val = cfg.get("M1_sq", cfg.get("m1_sq"))
        if m1_val is not None:
            quad_results[name] = delta_quad_check(
                a=float(cfg["a"]),
                b=float(cfg["b"]),
                m1_sq=float(m1_val),
                Z=float(cfg.get("Z", 1.0)),
            )

    if lambda_form_to_config_schema is not None:
        conv_cfg = lambda_form_to_config_schema(
            lambda2=1.902,
            m2=-1.471,
            M2=2.278,
            A=1.234,
            source="Test passerelle rationnelle (parametres illustratifs)",
        )
        quad_results["converted_rational_example"] = delta_quad_check(
            a=conv_cfg["a"],
            b=conv_cfg["b"],
            m1_sq=conv_cfg["M1_sq"],
            Z=conv_cfg["Z"],
        )

    return {
        "module": "06_spontaneous_quartet_vev (exploratory - Branch B)",
        "vev_models": {k: m.summary() for k, m in vev_scenarios.items()},
        "quad_identity_checks": quad_results,
    }


if __name__ == "__main__":
    rapport = run_exploratory_vev_audit()
    print(json.dumps(rapport, indent=2, ensure_ascii=False))
