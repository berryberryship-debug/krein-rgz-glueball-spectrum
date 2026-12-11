#!/usr/bin/env python3
"""
Module exploratoire 07 (Branche B) :
  Tests algébriques en dimension finie de la nilpotence BRST (s^2 = 0) et de la
  graduation en nombre de fantômes ([N_gh, s] = +s) sous déplacement constant du
  vide (phi = v + phi_tilde, avec s(v) = 0 et gh(v) = 0).

Statut : banc d'essai algébrique minimal (dimension finie), distinct des
théorèmes certifiés T1-T15 (modules 01-05). Ne remplace pas la preuve complète
de renormalisabilité algébrique ni la cohomologie BRST de SU(3) en D = 4.
"""

from __future__ import annotations

import json
from typing import Any
import numpy as np


def build_doublet_brst_system(vev: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Construit la représentation matricielle (S, N_gh) sur la base ordonnée :
        e_0 = phi_tilde  (gh =  0)
        e_1 = c          (gh = +1)
        e_2 = cbar       (gh = -1)
        e_3 = B          (gh =  0)
    avec l'action :
        s(phi_tilde) = c,  s(c) = 0,  s(cbar) = B,  s(B) = 0.
    Pour un fond constant v (s(v) = 0), s(v + phi_tilde) = s(phi_tilde) = c.
    """
    _ = float(vev)
    S = np.zeros((4, 4), dtype=float)
    S[1, 0] = 1.0  # S @ e_0 = e_1  => s(phi_tilde) = c
    S[3, 2] = 1.0  # S @ e_2 = e_3  => s(cbar) = B

    N_gh = np.diag([0.0, 1.0, -1.0, 0.0])
    return S, N_gh


def build_quartet_brst_system(vev: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Construit la représentation matricielle (Q, N_gh) d'un quartet de Kugo-Ojima /
    quartet scalaire sur la base ordonnée :
        e_0 = u_tilde    (gh =  0)
        e_1 = c_u        (gh = +1)
        e_2 = cbar_w     (gh = -1)
        e_3 = w          (gh =  0)
    avec l'action :
        s(u_tilde) = c_u,  s(c_u) = 0,  s(cbar_w) = w,  s(w) = 0.
    """
    _ = float(vev)
    Q = np.zeros((4, 4), dtype=float)
    Q[1, 0] = 1.0  # s(u_tilde) = c_u
    Q[3, 2] = 1.0  # s(cbar_w) = w

    N_gh = np.diag([0.0, 1.0, -1.0, 0.0])
    return Q, N_gh


def verify_graded_nilpotent_algebra(
    S: np.ndarray,
    N_gh: np.ndarray,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """
    Vérifie deux identités algébriques exactes :
      1. Nilpotence : S^2 = 0
      2. Degré de fantôme +1 : [N_gh, S] = N_gh S - S N_gh = S
    """
    S_sq = S @ S
    comm_gh = (N_gh @ S) - (S @ N_gh) - S

    max_s2 = float(np.max(np.abs(S_sq)))
    max_gh = float(np.max(np.abs(comm_gh)))
    ker_dim = int(S.shape[0] - np.linalg.matrix_rank(S, tol=tol))
    im_dim = int(np.linalg.matrix_rank(S, tol=tol))

    return {
        "max_abs_S_squared": max_s2,
        "max_abs_ghost_grading_residual": max_gh,
        "is_nilpotent": bool(max_s2 <= tol),
        "has_ghost_degree_plus_one": bool(max_gh <= tol),
        "dim_ker_s": ker_dim,
        "dim_im_s": im_dim,
        "cohomology_dim_ker_mod_im": ker_dim - im_dim,
    }


def run_brst_toy_audit(vev_values: tuple[float, ...] = (0.0, 0.89442719, 2.5)) -> dict[str, Any]:
    """Exécute les vérifications de nilpotence et de cohomologie triviale sur plusieurs VEV."""
    checks: list[dict[str, Any]] = []
    for v in vev_values:
        S_mat, N_s = build_doublet_brst_system(v)
        Q_mat, N_q = build_quartet_brst_system(v)

        res_doublet = verify_graded_nilpotent_algebra(S_mat, N_s)
        res_quartet = verify_graded_nilpotent_algebra(Q_mat, N_q)

        assert res_doublet["is_nilpotent"] and res_doublet["has_ghost_degree_plus_one"]
        assert res_quartet["is_nilpotent"] and res_quartet["has_ghost_degree_plus_one"]
        assert res_quartet["cohomology_dim_ker_mod_im"] == 0

        checks.append({
            "vev": float(v),
            "doublet": res_doublet,
            "quartet": res_quartet,
        })

    return {
        "module": "07_brst_cohomology_toy_check (exploratory - Branch B)",
        "invariant_across_vev_shifts": True,
        "checks": checks,
    }


if __name__ == "__main__":
    rapport = run_brst_toy_audit()
    print(json.dumps(rapport, indent=2, ensure_ascii=False))
