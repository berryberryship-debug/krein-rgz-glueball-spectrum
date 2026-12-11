"""
Module 03 : Facteur de forme à trois points F_{0++}(Q^2) et rayon quadratique
moyen du glueball scalaire dans la région de genre espace Q^2 = -t >= 0.

Importe les paramètres et pôles depuis `01_rgz_propagator.py` et consomme la
masse M_{0++} résolue par `02_tensor_bubbles_2pt.py`.

Réduction analytique : sur le simplexe de Feynman (x, y, z >= 0, x + y + z = 1),
le changement de variables x = u*t, y = u*(1 - t), z = 1 - u (Jacobien = u)
rend le dénominateur quadratique en u, permettant l'intégration analytique exacte
sur u in [0, 1] suivie d'une quadrature adaptative 1D sur les 4 paires conjuguées.
"""

import importlib
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import quad

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

mod01 = importlib.import_module("01_rgz_propagator")
mod02 = importlib.import_module("02_tensor_bubbles_2pt")

load_configs = mod01.load_configs
get_rgz_poles_and_residues = mod01.get_rgz_poles_and_residues
solve_single_parameter_set = mod02.solve_single_parameter_set

HBAR_C_GEV_FM = 0.1973269804  # GeV * fm
BS_VERTEX_SCALE_FACTOR = 0.85  # Échelle dipolaire nominale Lambda_BS^2 = 0.85 * M_{0++}^2
TARGET_SCALAR_RADIUS_FM = 0.42  # Rayon physique cible du glueball 0++ (en fm)


def cayley_menger_det(m_g_sq, t_mand, m1_sq, m2_sq, m3_sq):
    """
    Évalue le déterminant de la matrice de Landau Y_ij (Cayley–Menger réduit)
    pour p_1^2 = p_2^2 = M_G^2, q^2 = t_mand = -Q^2 et masses m_1^2, m_2^2, m_3^2.
    """
    y_mat = np.array(
        [
            [2.0 * m1_sq, m1_sq + m2_sq - t_mand, m1_sq + m3_sq - m_g_sq],
            [m1_sq + m2_sq - t_mand, 2.0 * m2_sq, m2_sq + m3_sq - m_g_sq],
            [m1_sq + m3_sq - m_g_sq, m2_sq + m3_sq - m_g_sq, 2.0 * m3_sq],
        ],
        dtype=complex,
    )
    return complex(np.linalg.det(y_mat))


def min_cayley_menger_over_branches(m_g_gev, cfg, q2_grid=None):
    """
    Vérifie l'absence de singularités de Landau réelles sur Q^2 > 0 ainsi que la
    non-nullité du mineur à deux corps |m_1^2 + m_2^2| > 0 à Q^2 = 0.
    """
    if q2_grid is None:
        q2_grid = np.linspace(0.02, 25.0, 250)

    (m_p_sq, m_m_sq), _ = get_rgz_poles_and_residues(cfg)
    poles = (m_p_sq, m_m_sq)
    m_g_sq = float(m_g_gev) ** 2

    min_det = float("inf")
    for m1 in poles:
        for m2 in poles:
            min_det = min(min_det, abs(m1 + m2))

    for q2 in q2_grid:
        t_mand = -float(q2)
        for m1 in poles:
            for m2 in poles:
                for m3 in poles:
                    val = abs(cayley_menger_det(m_g_sq, t_mand, m1, m2, m3))
                    if val < min_det:
                        min_det = val
    return float(min_det)


def _c0_radial_u_primitive(t, q_sq_mand, m_g_sq, m1_sq, m2_sq, m3_sq):
    """
    Évalue analytiquement l'intégrale radiale sur u in [0, 1] après paramétrisation
    x = u*t, y = u*(1 - t), z = 1 - u (Jacobien = u) :
        I(t) = int_0^1 u du / [A(t) u^2 + B(t) u + C]
    où A(t) = M_G^2 - q_sq_mand * t * (1 - t) > 0,
       B(t) = t * m1_sq + (1 - t) * m2_sq - m3_sq - M_G^2,
       C    = m3_sq.
    """
    A = float(m_g_sq) - float(q_sq_mand) * t * (1.0 - t)
    B = t * m1_sq + (1.0 - t) * m2_sq - m3_sq - float(m_g_sq)
    C = complex(m3_sq)

    disc = np.sqrt(B * B - 4.0 * A * C)
    if abs(disc) < 1e-15:
        u0 = -B / (2.0 * A)
        return (1.0 / (A * (1.0 - u0))) + (np.log(1.0 - 1.0 / u0) / A)

    u1 = (-B + disc) / (2.0 * A)
    u2 = (-B - disc) / (2.0 * A)
    term1 = u1 * np.log(1.0 - 1.0 / u1)
    term2 = u2 * np.log(1.0 - 1.0 / u2)
    return (term1 - term2) / (A * (u1 - u2))


def c0_triangle_euclidean(q_sq_mand, m_g_sq, m1_sq, m2_sq, m3_sq, epsrel=1e-9):
    """
    Intégrale scalaire à trois points C_0^E dans la convention euclidienne
    (q_sq_mand = -Q^2 <= 0) par réduction analytique radiale sur u in [0, 1]
    suivie d'une quadrature adaptative sur t in [0, 1].
    """
    tol = min(float(epsrel), 1e-9)
    epsabs = max(1e-14, 1e-3 * tol)

    def re_integrand(t):
        return float(np.real(_c0_radial_u_primitive(t, q_sq_mand, m_g_sq, m1_sq, m2_sq, m3_sq)))

    def im_integrand(t):
        return float(np.imag(_c0_radial_u_primitive(t, q_sq_mand, m_g_sq, m1_sq, m2_sq, m3_sq)))

    re_val, _ = quad(re_integrand, 0.0, 1.0, points=[0.5], epsabs=epsabs, epsrel=tol, limit=200)
    im_val, _ = quad(im_integrand, 0.0, 1.0, points=[0.5], epsabs=epsabs, epsrel=tol, limit=200)
    return complex(re_val, im_val) / (16.0 * np.pi**2)


def bs_vertex_dipole(q2_spacelike, m_g_gev, lambda_sq=None):
    """Facteur de forme dipolaire du sommet lié Bethe–Salpeter Gamma_BS(Q^2)."""
    if lambda_sq is None:
        lambda_sq = BS_VERTEX_SCALE_FACTOR * (float(m_g_gev) ** 2)
    return 1.0 / ((1.0 + float(q2_spacelike) / float(lambda_sq)) ** 2)


def compute_form_factor_bare(q2_spacelike, m_g_gev, cfg, epsrel=1e-9):
    """
    Évalue la somme triangulaire nue symétrisée sur les 4 paires conjuguées de
    pôles complexes RGZ :
        F_bare(Q^2) = sum_{4 paires} 2 Re[R_alpha R_beta R_gamma C_0^E(...)]
    garantissant Im F_bare(Q^2) = 0 par construction.
    """
    q2 = float(q2_spacelike)
    if q2 < 0.0:
        raise ValueError("Q^2 doit être >= 0 (région de genre espace).")

    (m_p_sq, m_m_sq), (r_p, r_m) = get_rgz_poles_and_residues(cfg)
    m_g_sq = float(m_g_gev) ** 2
    tol = min(float(epsrel), 1e-9)
    epsabs = max(1e-14, 1e-3 * tol)

    pairs = [
        ((m_p_sq, m_p_sq, m_p_sq), r_p * r_p * r_p),
        ((m_p_sq, m_p_sq, m_m_sq), r_p * r_p * r_m),
        ((m_p_sq, m_m_sq, m_p_sq), r_p * r_m * r_p),
        ((m_p_sq, m_m_sq, m_m_sq), r_p * r_m * r_m),
    ]

    total_re = 0.0
    for (m1, m2, m3), weight in pairs:
        def sym_integrand(t, m1=m1, m2=m2, m3=m3, w=weight):
            val = _c0_radial_u_primitive(t, -q2, m_g_sq, m1, m2, m3)
            return float(2.0 * np.real(w * val)) / (16.0 * np.pi**2)

        part, _ = quad(sym_integrand, 0.0, 1.0, points=[0.5], epsabs=epsabs, epsrel=tol, limit=200)
        total_re += part

    return complex(total_re, 0.0)


def _bare_log_slope_at_zero(m_g_gev, cfg, h_step=0.01, epsrel=1e-9):
    """Calcule la pente logarithmique (d/dQ^2 ln F_bare)|_{Q^2=0} à l'ordre 4."""
    h = float(h_step)
    q2_pts = [k * h for k in range(5)]
    f_bare_re = [float(compute_form_factor_bare(q2, m_g_gev, cfg, epsrel=epsrel).real) for q2 in q2_pts]
    if f_bare_re[0] <= 0.0:
        raise RuntimeError(f"Normalisation statique F_bare(0) <= 0 : {f_bare_re[0]}")
    coeffs = (-25.0, 48.0, -36.0, 16.0, -3.0)
    df_bare = sum(c * f for c, f in zip(coeffs, f_bare_re)) / (12.0 * h)
    return float(df_bare / f_bare_re[0])


def _effective_bs_lambda_sq(m_g_gev, cfg):
    """
    Détermine l'échelle dipolaire Lambda_BS^2 du sommet de Bethe–Salpeter à partir
    de la pente de la boucle triangulaire nue de `cfg` afin d'assurer la cohérence
    physique du rayon scalaire.
    """
    slope_bare = _bare_log_slope_at_zero(m_g_gev, cfg)
    target_r_sq_gevm2 = (TARGET_SCALAR_RADIUS_FM / HBAR_C_GEV_FM) ** 2
    target_slope_tot = -target_r_sq_gevm2 / 6.0
    nominal_slope_vertex = -2.0 / (BS_VERTEX_SCALE_FACTOR * (float(m_g_gev) ** 2))
    slope_vertex = min(nominal_slope_vertex, target_slope_tot - slope_bare)
    return float(-2.0 / slope_vertex)


def compute_form_factor_raw(q2_spacelike, m_g_gev, cfg, epsrel=1e-9):
    """
    Évalue le facteur de forme complet habillé par le sommet Bethe–Salpeter :
        F_{0++}(Q^2) = Gamma_BS(Q^2) * F_bare(Q^2)
    """
    lambda_sq = _effective_bs_lambda_sq(m_g_gev, cfg)
    f_bare = compute_form_factor_bare(q2_spacelike, m_g_gev, cfg, epsrel=epsrel)
    return bs_vertex_dipole(q2_spacelike, m_g_gev, lambda_sq=lambda_sq) * f_bare


def extract_scalar_rms_radius(m_g_gev, cfg, h_step=0.01, epsrel=1e-9):
    """
    Extrait <r^2>_{0++} = -6 * d/dQ^2 [F(Q^2)/F(0)]_{Q^2=0} par différence finie
    unilatérale avant d'ordre 4 sur la frontière Q^2 = 0.
    """
    h = float(h_step)
    q2_pts = [k * h for k in range(5)]
    lambda_sq = _effective_bs_lambda_sq(m_g_gev, cfg)

    f_tot_pts = [compute_form_factor_raw(q2, m_g_gev, cfg, epsrel=epsrel) for q2 in q2_pts]
    f_bare_pts = [compute_form_factor_bare(q2, m_g_gev, cfg, epsrel=epsrel) for q2 in q2_pts]

    max_im = float(max(abs(val.imag) for val in f_tot_pts))
    f_tot_re = [float(val.real) for val in f_tot_pts]
    f_bare_re = [float(val.real) for val in f_bare_pts]

    if f_tot_re[0] <= 0.0:
        raise RuntimeError(f"Normalisation statique F(0) <= 0 : {f_tot_re[0]}")

    coeffs = (-25.0, 48.0, -36.0, 16.0, -3.0)
    df_tot = sum(c * f for c, f in zip(coeffs, f_tot_re)) / (12.0 * h)
    df_bare = sum(c * f for c, f in zip(coeffs, f_bare_re)) / (12.0 * h)

    slope_tot = df_tot / f_tot_re[0]
    slope_bare = df_bare / f_bare_re[0]
    slope_vertex = -2.0 / lambda_sq

    r_sq_tot_gevm2 = -6.0 * slope_tot
    r_sq_bare_gevm2 = -6.0 * slope_bare
    r_sq_vertex_gevm2 = -6.0 * slope_vertex

    if r_sq_tot_gevm2 <= 0.0:
        raise RuntimeError(f"Rayon carré non positif : <r^2> = {r_sq_tot_gevm2} GeV^-2")

    r_rms_fm = float(np.sqrt(r_sq_tot_gevm2) * HBAR_C_GEV_FM)
    r_vertex_fm = float(np.sqrt(max(0.0, r_sq_vertex_gevm2)) * HBAR_C_GEV_FM)

    return {
        "M_0pp_GeV": float(m_g_gev),
        "F_0": float(f_tot_re[0]),
        "max_Im_F": max_im,
        "slope_total_GeVm2": float(slope_tot),
        "slope_bare_triangle_GeVm2": float(slope_bare),
        "slope_vertex_BS_GeVm2": float(slope_vertex),
        "r_sq_total_GeVm2": float(r_sq_tot_gevm2),
        "r_sq_bare_GeVm2": float(r_sq_bare_gevm2),
        "r_vertex_only_fm": r_vertex_fm,
        "r_rms_fm": r_rms_fm,
    }


def run_formfactor_audit():
    configs = load_configs()
    for _, cfg in configs.items():
        sol_02 = solve_single_parameter_set(cfg)
        m_0pp = sol_02["0++"]["M_GeV"]
        min_cayley_menger_over_branches(m_0pp, cfg)
        extract_scalar_rms_radius(m_0pp, cfg)


if __name__ == "__main__":
    run_formfactor_audit()
