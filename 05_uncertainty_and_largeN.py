"""
Module 05 : Analyse d'échelle en SU(N_c), invariants quadratiques de structure
f^{abc}f^{abc} et d^{abc}d^{abc}, et comparaison de précisions d'intégration.
"""

import importlib
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

mod01 = importlib.import_module("01_rgz_propagator")
mod02 = importlib.import_module("02_tensor_bubbles_2pt")
mod03 = importlib.import_module("03_triangle_formfactor_3pt")
mod04 = importlib.import_module("04_sunset_3gluon_2loop")

load_configs = mod01.load_configs


def predict_sun_spectrum(n_c, cfg, limit=200, epsrel=1e-9):
    """Évalue le spectre pour SU(N_c) avec d_A = N_c^2 - 1 via le solveur du Module 02."""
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
    """Compare SU(3) au Module 02 et mesure l'écart des rapports sur n_list."""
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


def sun_color_invariants(n_c):
    """Calcule d_A, f^{abc}f^{abc} et d^{abc}d^{abc} pour SU(N_c)."""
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


def audit_quadrature_convergence(cfg):
    """Compare deux niveaux de tolérance d'intégration sur les modules 02, 03 et 04."""
    pi_coarse = mod02.pi_tensor_1loop_krein(3.0, "0++", cfg, limit=80, epsrel=1e-6)
    pi_fine = mod02.pi_tensor_1loop_krein(3.0, "0++", cfg, limit=300, epsrel=1e-11)
    rel_err_1d = float(abs(pi_fine - pi_coarse) / max(abs(pi_fine), 1e-16))

    m_0pp = mod02.solve_single_parameter_set(cfg)["0++"]["M_GeV"]
    ff_coarse = mod03.compute_form_factor_raw(1.0, m_0pp, cfg, epsrel=1e-5)
    ff_fine = mod03.compute_form_factor_raw(1.0, m_0pp, cfg, epsrel=1e-9)
    rel_err_2d_tri = float(abs(ff_fine - ff_coarse) / max(abs(ff_fine), 1e-16))

    sun_coarse = mod04.pi_sunset_krein_subtracted(2.5, cfg, epsrel=1e-5)
    sun_fine = mod04.pi_sunset_krein_subtracted(2.5, cfg, epsrel=1e-9)
    rel_err_2d_sun = float(abs(sun_fine - sun_coarse) / max(abs(sun_fine), 1e-16))

    return {
        "rel_err_1d_bubble": rel_err_1d,
        "rel_err_2d_triangle": rel_err_2d_tri,
        "rel_err_2d_sunset": rel_err_2d_sun,
    }


def run_large_n_and_convergence_audit():
    configs = load_configs()
    cfg_ref = configs["dudal_2011"]
    verify_thooft_scaling(cfg_ref, n_list=(2, 3, 6, 12))
    for n_c in (2, 3, 6, 100):
        sun_color_invariants(n_c)
    audit_quadrature_convergence(cfg_ref)


if __name__ == "__main__":
    run_large_n_and_convergence_audit()
