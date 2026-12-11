#!/usr/bin/env python3
"""
Passerelle algébrique isolée entre la paramétrisation rationnelle (lambda2, m2, M2, A)
et le schéma standard (a, b, M1_sq, Z) de config_lattice_su3.json.
"""

from __future__ import annotations

import json
import math
from typing import Any


def lambda_form_to_config_schema(
    lambda2: float,
    m2: float,
    M2: float,
    A: float = 1.0,
    source: str = "Converted rational RGZ parameterization",
    n_c: int = 3,
) -> dict[str, Any]:
    """
    Convertit exactement :
        D(k^2) = A * (k^2 + M2) / [k^4 + (M2 + m2) * k^2 + lambda2^2]
    vers le format :
        D(k^2) = Z * (k^2 + M1_sq) / [(k^2 + a)^2 + b^2].
    """
    lam4 = float(lambda2) ** 2
    a = 0.5 * (float(M2) + float(m2))
    b_sq = lam4 - (a ** 2)
    if b_sq <= 0.0:
        raise ValueError(
            f"Pôles non complexes : lambda^4 ({lam4}) <= a^2 ({a**2})."
        )
    b = math.sqrt(b_sq)

    return {
        "source": source,
        "a": a,
        "b": b,
        "M1_sq": float(M2),
        "Z": float(A),
        "d_A": int(n_c**2 - 1),
        "N_c": int(n_c),
    }


def verify_exact_rational_equivalence(
    lambda2: float,
    m2: float,
    M2: float,
    A: float = 1.0,
    k_sq_grid: tuple[float, ...] = (0.0, 0.1, 0.5, 1.0, 4.0, 16.0),
) -> float:
    """Retourne l'écart absolu maximal entre les deux écritures de D(k^2)."""
    cfg = lambda_form_to_config_schema(lambda2, m2, M2, A=A)
    lam4 = float(lambda2) ** 2
    max_err = 0.0
    for k_sq in k_sq_grid:
        d_lam = A * (k_sq + M2) / (k_sq**2 + (M2 + m2) * k_sq + lam4)
        d_cfg = cfg["Z"] * (k_sq + cfg["M1_sq"]) / ((k_sq + cfg["a"]) ** 2 + cfg["b"] ** 2)
        err = abs(d_lam - d_cfg)
        if err > max_err:
            max_err = err
    return max_err


if __name__ == "__main__":
    exemple_cfg = lambda_form_to_config_schema(
        lambda2=1.902,
        m2=-1.471,
        M2=2.278,
        A=1.234,
        source="Paramètres rationnels illustratifs (à vérifier sur source)",
    )
    err_max = verify_exact_rational_equivalence(1.902, -1.471, 2.278, A=1.234)
    print(json.dumps({"config_schema": exemple_cfg, "max_equivalence_error": err_max}, indent=2))
