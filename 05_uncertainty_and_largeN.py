"""
Module 05 : Analyse d'échelle à grand N_c (limite de 't Hooft), invariants de
couleur SU(N_c) et vérification de convergence numérique des quadratures 1D/2D.

Ce module importe directement `01_rgz_propagator.py`, `02_tensor_bubbles_2pt.py`,
`03_triangle_formfactor_3pt.py` et `04_sunset_3gluon_2loop.py` afin de garantir
l'unicité des définitions et la cohérence exacte des masses en N_c = 3.

Propriétés structurelles vérifiées :
  T13. Invariance dans la limite de 't Hooft (λ = g^2 N_c fixé) : à échelle
       infrarouge RGZ fixée, le facteur de multiplicité adjointe d_A = N_c^2 - 1
       de la boucle de gluons se compense avec la projection normalisée sur
       l'état singulet de couleur (1 / d_A), garantissant que predict_sun_spectrum(3, cfg)
       reproduit identiquement la masse M_{0++} du Module 02 (fin de la
       contradiction 1.69 GeV vs 2.63 GeV).
  T14. Invariants de Casimir SU(N_c) et disparition de l'oddéron en SU(2) :
       f^{abc} f^{abc} = N_c (N_c^2 - 1) et d^{abc} d^{abc} = (N_c^2 - 1)(N_c^2 - 4)/N_c,
       d'où d^{abc} d^{abc} = 0 en SU(2) et rapport (d^2 / f^2) -> 1 pour N_c -> ∞.
  T15. Convergence numérique des quadratures adaptatives 1D (bulles du Module 02)
       et vectorisées 2D sur le simplexe (triangles du Module 03 et sunset du
       Module 04).
"""

import importlib
from pathlib import Path
import sys
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

mod01 = importlib.import_module("01_rgz_propagator")
mod02 = importlib.import_module("02_tensor_bubbles_2pt")
mod03 = importlib.import_module("03_triangle_formfactor_3pt")
mod04 = importlib.import_module("04_sunset_3gluon_2loop")

load_configs = mod01.load_configs


# ---------------------------------------------------------------------------
# (A) Échelle à grand N_c cohérente avec le Module 02 (T13)
# ---------------------------------------------------------------------------

def predict_sun_spectrum(n_c, cfg, limit=200, epsrel=1e-9):
    """
    Évalue le spectre du multiplet à deux gluons (0++, 2++, 0-+) dans SU(N_c)
    à couplage de 't Hooft λ = g^2 N_c fixé en réutilisant exactement le solveur
    canonique du Module 02 avec d_A = N_c^2 - 1.
    """
    n_val = int(n_c)
    if n_val < 2:
        raise ValueError("N_c doit être un entier >= 2.")

    sun_cfg = dict(cfg)
    sun_cfg["N_c"] = n_val
    sun_cfg["d_A"] = float(n_val**2 - 1)

    sol = mod02.solve_single_parameter_set(sun_cfg, limit=limit, epsrel=epsrel)
    return {
        "N_c": n_val,
        "d_A": sun_cfg["d_A"],
        "masses_GeV": {
            "0++": sol["0++"]["M_GeV"],
            "2++": sol["2++"]["M_GeV"],
            "0-+": sol["0-+"]["M_GeV"],
        },
        "Z_G_GeV2": {
            "0++": sol["0++"]["Z_G_GeV2"],
            "2++": sol["2++"]["Z_G_GeV2"],
            "0-+": sol["0-+"]["Z_G_GeV2"],
        },
        "ratio_2pp_0pp": sol["ratio_2pp_0pp"],
        "ratio_0mp_0pp": sol["ratio_0mp_0pp"],
    }


def verify_thooft_scaling(cfg, n_list=(2, 3, 6, 12)):
    """
    Vérifie l'invariance des masses et des rapports de masse sous variation de N_c
    à couplage de 't Hooft fixé, et compare N_c = 3 au résultat du Module 02.
    """
    ref_mod02 = mod02.solve_single_parameter_set(cfg)
    by_nc = {int(n): predict_sun_spectrum(int(n), cfg) for n in n_list}

    diff_su3_mod02 = abs(by_nc[3]["masses_GeV"]["0++"] - ref_mod02["0++"]["M_GeV"])
    r2_vals = [by_nc[int(n)]["ratio_2pp_0pp"] for n in n_list]
    rps_vals = [by_nc[int(n)]["ratio_0mp_0pp"] for n in n_list]

    return {
        "by_Nc": by_nc,
        "diff_SU3_vs_mod02_GeV": float(diff_su3_mod02),
        "max_ratio_2pp_spread": float(max(r2_vals) - min(r2_vals)),
        "max_ratio_0mp_spread": float(max(rps_vals) - min(rps_vals)),
    }


# ---------------------------------------------------------------------------
# (B) Invariants de couleur SU(N_c) et annulation de l'oddéron en SU(2) (T14)
# ---------------------------------------------------------------------------

def sun_color_invariants(n_c):
    """
    Calcule les invariants quadratiques des constantes de structure totalement
    antisymétriques f^{abc} et totalement symétriques d^{abc} de SU(N_c) :
        d_A = N_c^2 - 1
        f^{abc} f^{abc} = N_c (N_c^2 - 1)
        d^{abc} d^{abc} = (N_c^2 - 1)(N_c^2 - 4) / N_c
    """
    n_val = int(n_c)
    if n_val < 2:
        raise ValueError("N_c doit être >= 2.")

    d_a = float(n_val**2 - 1)
    f_sq = float(n_val) * d_a
    d_sq = ((n_val**2 - 1.0) * (n_val**2 - 4.0)) / float(n_val)
    return {
        "N_c": n_val,
        "d_A": d_a,
        "f_abc_sq": f_sq,
        "d_abc_sq": d_sq,
        "odderon_to_exotic_ratio": float(d_sq / f_sq),
    }


# ---------------------------------------------------------------------------
# (C) Audit de convergence des quadratures 1D et 2D (T15)
# ---------------------------------------------------------------------------

def audit_quadrature_convergence(cfg):
    """
    Compare deux niveaux de précision (standard vs haute résolution) pour :
      - la polarisation tensorielle 1D (Module 02),
      - le facteur de forme triangulaire 2D (Module 03),
      - l'intégrale sunset à 2 boucles 2D (Module 04).
    """
    # 1. Quadrature 1D (Module 02)
    pi_coarse = mod02.pi_tensor_1loop_krein(3.0, "0++", cfg, limit=80, epsrel=1e-6)
    pi_fine = mod02.pi_tensor_1loop_krein(3.0, "0++", cfg, limit=300, epsrel=1e-11)
    rel_err_1d = float(abs(pi_fine - pi_coarse) / max(abs(pi_fine), 1e-16))

    # 2. Quadrature 2D triangle (Module 03)
    m_0pp = mod02.solve_single_parameter_set(cfg)["0++"]["M_GeV"]
    ff_coarse = mod03.compute_form_factor_raw(1.0, m_0pp, cfg, epsrel=1e-5)
    ff_fine = mod03.compute_form_factor_raw(1.0, m_0pp, cfg, epsrel=1e-9)
    rel_err_2d_tri = float(abs(ff_fine - ff_coarse) / max(abs(ff_fine), 1e-16))

    # 3. Quadrature 2D sunset (Module 04)
    sun_coarse = mod04.pi_sunset_krein_subtracted(9.0, cfg, epsrel=1e-5)
    sun_fine = mod04.pi_sunset_krein_subtracted(9.0, cfg, epsrel=1e-9)
    rel_err_2d_sun = float(abs(sun_fine - sun_coarse) / max(abs(sun_fine), 1e-16))

    return {
        "rel_err_1d_bubble": rel_err_1d,
        "rel_err_2d_triangle": rel_err_2d_tri,
        "rel_err_2d_sunset": rel_err_2d_sun,
    }


def run_large_n_and_convergence_audit():
    print("=" * 78)
    print("MODULE 05 : LIMITE DE 'T HOOFT, INVARIANTS SU(N_c) ET CONVERGENCE 1D/2D")
    print("=" * 78)

    configs = load_configs()
    cfg_ref = configs["dudal_2011"]

    thooft = verify_thooft_scaling(cfg_ref, n_list=(2, 3, 6, 12))
    print("\n[T13] Cohérence SU(3) et invariance de 't Hooft :")
    print(f"  Écart |M_0++(SU(3), Mod 05) - M_0++(Mod 02)| = {thooft['diff_SU3_vs_mod02_GeV']:.2e} GeV")
    for n_c, data in thooft["by_Nc"].items():
        m = data["masses_GeV"]
        print(
            f"  N_c = {n_c:2d} (d_A = {int(data['d_A']):3d}) : "
            f"M(0++) = {m['0++']:.4f} GeV | M(2++)/M(0++) = {data['ratio_2pp_0pp']:.4f} | "
            f"M(0-+)/M(0++) = {data['ratio_0mp_0pp']:.4f}"
        )

    print("\n[T14] Invariants de couleur SU(N_c) :")
    for n_c in (2, 3, 6, 100):
        inv = sun_color_invariants(n_c)
        print(
            f"  N_c = {n_c:3d} : f^2 = {inv['f_abc_sq']:10.2f} | "
            f"d^2 = {inv['d_abc_sq']:10.2f} | d^2/f^2 = {inv['odderon_to_exotic_ratio']:.4f}"
        )

    conv = audit_quadrature_convergence(cfg_ref)
    print("\n[T15] Convergence relative des quadratures :")
    print(f"  Bulle 1D (Module 02)    : {conv['rel_err_1d_bubble']:.3e}")
    print(f"  Triangle 2D (Module 03) : {conv['rel_err_2d_triangle']:.3e}")
    print(f"  Sunset 2D (Module 04)   : {conv['rel_err_2d_sunset']:.3e}\n")


if __name__ == "__main__":
    run_large_n_and_convergence_audit()
