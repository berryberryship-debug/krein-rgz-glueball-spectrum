#!/usr/bin/env python3
"""
Module exploratoire 07 : vérification algébrique de la nilpotence (s^2 = 0)
sous déplacement de fond constant (phi = v + phi_tilde, s(v) = 0).
"""

from __future__ import annotations

import json
import numpy as np


def brst_operator_matrix(vev: float) -> np.ndarray:
    """
    Opérateur linéaire jouet sur le vecteur d'état [phi_tilde, ghost_c, anti_b, aux_B].
    Convention : (S @ x)[i] représente (s x)_i.
    s(phi_tilde) = ghost_c, s(ghost_c) = 0, s(anti_b) = aux_B, s(aux_B) = 0.
    """
    _ = vev  # s(vev) = 0 : le déplacement constant n'ajoute pas de terme sous s
    S = np.zeros((4, 4), dtype=float)
    S[0, 1] = 1.0
    S[2, 3] = 1.0
    return S


def verify_nilpotency(S: np.ndarray, tol: float = 1e-12) -> dict:
    """Vérifie si ||S^2||_max est sous le seuil tol."""
    S_sq = S @ S
    max_abs = float(np.max(np.abs(S_sq)))
    return {
        "max_abs_S_squared": max_abs,
        "nilpotent": max_abs <= tol,
    }


def verify_quartet_pair_cohomology(vev: float) -> dict:
    """
    Vérifie sur un quartet type [u, w, c, b] avec s(u) = c, s(b) = w, s(c) = 0, s(w) = 0
    que s^2 = 0 sur toute la base après déplacement par vev.
    """
    _ = vev
    Q = np.zeros((4, 4), dtype=float)
    Q[0, 2] = 1.0  # s(u) = c
    Q[3, 1] = 1.0  # s(b) = w
    Q_sq = Q @ Q
    max_abs = float(np.max(np.abs(Q_sq)))
    return {
        "vev": vev,
        "max_abs_Q_squared": max_abs,
        "nilpotent": max_abs <= 1e-12,
    }


if __name__ == "__main__":
    results = []
    for v in (0.0, 0.5, 2.0):
        S_mat = brst_operator_matrix(v)
        results.append({
            "vev": v,
            "doublet_check": verify_nilpotency(S_mat),
            "quartet_check": verify_quartet_pair_cohomology(v),
        })
    print(json.dumps(results, indent=2, ensure_ascii=False))
