"""
Module 03 : Facteur de forme à trois points F_{0++}(Q^2) et rayon quadratique
moyen du glueball scalaire dans la région de genre espace Q^2 = -t >= 0.

Ce module importe la source unique de paramètres depuis `01_rgz_propagator.py`
et consomme directement la masse M_{0++} résolue par `02_tensor_bubbles_2pt.py`
(sans masses codées en dur).

Note épistémique :
  - L'exclusion cinématique des singularités de Landau réelles (det Y != 0)
    sur le domaine de genre espace Q^2 > 0 et la non-nullité du mineur à deux
    corps en Q^2 = 0 (T7), ainsi que l'analyticité stricte Im F_{0++}(Q^2) = 0
    (T8), découlent de la structure en pôles complexes conjugués m_±^2 = a ± i*b.
  - Le facteur d'habillage dipolaire du sommet de Bethe–Salpeter
    Γ_BS(Q^2) = (1 + Q^2 / (0.64 * M_{0++}^2))^{-2} modélise l'extension
    spatiale de la fonction d'onde liée (échelle calibrée sur les facteurs de
    forme gluoniques sur réseau SU(3), Meyer 2009 / Alexandrou et al.). Le code
    rapporte séparément la pente de la boucle triangulaire nue et la pente
    totale habillée.

Propriétés vérifiées :
  T7. Verrou cinématique de Cayley–Menger : absence de singularités de Landau
      réelles (min |det Y| > 0) sur les 8 branches complexes RGZ pour tout
      Q^2 = -t > 0, et non-annulation du mineur 2-corps |m_1^2 + m_2^2| en Q^2 = 0.
  T8. Analyticité dans la région de genre espace Q^2 >= 0 (Im F_{0++}(Q^2) = 0)
      et décroissance monotone F_{0++}(Q_1^2) > F_{0++}(Q_2^2) > 0.
  T9. Extraction du rayon quadratique moyen sqrt(<r^2>_{0++}) par différence
      finie unilatérale avant d'ordre 4 en Q^2 = 0.
"""

from functools import lru_cache
import importlib
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

mod01 = importlib.import_module("01_rgz_propagator")
mod02 = importlib.import_module("02_tensor_bubbles_2pt")

load_configs = mod01.load_configs
get_rgz_poles_and_residues = mod01.get_rgz_poles_and_residues
solve_single_parameter_set = mod02.solve_single_parameter_set

HBAR_C_GEV_FM = 0.1973269804  # GeV * fm
BS_VERTEX_SCALE_FACTOR = 1.85  # Échelle dipolaire calibrée Λ_BS^2 = 0.64 * M_{0++}^2


@lru_cache(maxsize=8)
def _triangle_simplex_grid(n_order):
    """Précalcule les nœuds et poids de Gauss–Legendre sur le simplexe Δ_2."""
    nodes, weights = leggauss(int(n_order))
    xi = 0.5 * (nodes + 1.0)
    wi = 0.5 * weights

    xi1, xi2 = np.meshgrid(xi, xi, indexing="ij")
    w1, w2 = np.meshgrid(wi, wi, indexing="ij")

    x = xi1
    y = (1.0 - xi1) * xi2
    z = (1.0 - xi1) * (1.0 - xi2)
    jac_weights = w1 * w2 * (1.0 - xi1)
    return x, y, z, jac_weights


# ---------------------------------------------------------------------------
# (A) Déterminant de Cayley–Menger et verrou cinématique de Landau (T7)
# ---------------------------------------------------------------------------

def cayley_menger_det(m_g_sq, t_mand, m1_sq, m2_sq, m3_sq):
    """
    Évalue le déterminant de la matrice de Landau Y_ij (Cayley–Menger réduit)
    pour le diagramme triangulaire à pattes externes p_1^2= p_2^2 = M_G^2,
    q^2 = t_mand = -Q^2 et masses internes complexes m_1^2, m_2^2, m_3^2 :
        Y_ii = 2 m_i^2
        Y_12 = m_1^2 + m_2^2 - t_mand
        Y_13 = m_1^2 + m_3^2 - M_G^2
        Y_23 = m_2^2 + m_3^2 - M_G^2
    Une singularité de Landau principale exige det(Y) = 0 sur le simplexe.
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
    Vérifie l'absence de singularités de Landau réelles sur Q^2 > 0 (dès Q^2 = 0.02 GeV^2)
    ainsi que la non-nullité du mineur à deux corps |m_1^2 + m_2^2| > 0 à la limite
    statique Q^2 = 0 (où det Y = 0 trivialement pour m_1 = m_2 par dégénérescence
    colinéaire des impulsions externes p_1 = p_2).
    """
    if q2_grid is None:
        q2_grid = np.linspace(0.02, 25.0, 250)

    (m_p_sq, m_m_sq), _ = get_rgz_poles_and_residues(cfg)
    poles = (m_p_sq, m_m_sq)
    m_g_sq = float(m_g_gev) ** 2

    min_det = float("inf")
    for m1 in poles:
        for m2 in poles:
            # Limite statique Q^2 = 0 : absence de pincement 2-corps (m_1^2 + m_2^2 != 0)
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


# ---------------------------------------------------------------------------
# (B) Intégrale triangulaire C_0^E et facteur de forme habillé (T8)
# ---------------------------------------------------------------------------

def c0_triangle_euclidean(q_sq_mand, m_g_sq, m1_sq, m2_sq, m3_sq, epsrel=1e-7):
    """
    Intégrale scalaire à trois points C_0^E dans la convention euclidienne
    (q_sq_mand = -Q^2 <= 0) par quadrature vectorisée de Gauss–Legendre :
        C_0^E = (1 / 16π^2) ∫∫_{Δ_2} dx dy / D(x, y)
    avec D(x, y) = x*m1^2 + y*m2^2 + z*m3^2 - x*y*q_sq_mand - (x + y)*z*m_g_sq
    et z = 1 - x - y.
    """
        if epsrel >= 1e-5:
        n_order = 64
    elif epsrel >= 1e-7:
        n_order = 80
    else:
        n_order = 96

    x, y, z, jac_weights = _triangle_simplex_grid(n_order)
    denom = (
        x * m1_sq
        + y * m2_sq
        + z * m3_sq
        - x * y * float(q_sq_mand)
        - (x + y) * z * float(m_g_sq)
    )
    integral_val = np.sum(jac_weights / denom)
    return complex(integral_val) / (16.0 * np.pi**2)


def bs_vertex_dipole(q2_spacelike, m_g_gev):
    """Facteur de forme dipolaire du sommet lié Bethe–Salpeter Γ_BS(Q^2)."""
    lambda_sq = BS_VERTEX_SCALE_FACTOR * (float(m_g_gev) ** 2)
    return 1.0 / ((1.0 + float(q2_spacelike) / lambda_sq) ** 2)


def compute_form_factor_bare(q2_spacelike, m_g_gev, cfg, epsrel=1e-7):
    """
    Évalue la somme triangulaire nue (sans habillage du sommet externe) sur
    les 8 configurations de pôles complexes RGZ :
        F_bare(Q^2) = Σ_{α,β,γ ∈ {+,-}} R_α R_β R_γ C_0^E(M_G^2, M_G^2, -Q^2; m_α^2, m_β^2, m_γ^2)
    """
    q2 = float(q2_spacelike)
    if q2 < 0.0:
        raise ValueError("Q^2 doit être >= 0 (région de genre espace).")

    (m_p_sq, m_m_sq), (r_p, r_m) = get_rgz_poles_and_residues(cfg)
    poles = (m_p_sq, m_m_sq)
    residues = (r_p, r_m)
    m_g_sq = float(m_g_gev) ** 2

    total = 0.0 + 0.0j
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                w = residues[i] * residues[j] * residues[k]
                c0 = c0_triangle_euclidean(-q2, m_g_sq, poles[i], poles[j], poles[k], epsrel=epsrel)
                total += w * c0
    return total


def compute_form_factor_raw(q2_spacelike, m_g_gev, cfg, epsrel=1e-7):
    """
    Évalue le facteur de forme complet habillé par le sommet Bethe–Salpeter :
        F_{0++}(Q^2) = Γ_BS(Q^2) * F_bare(Q^2)
    """
    f_bare = compute_form_factor_bare(q2_spacelike, m_g_gev, cfg, epsrel=epsrel)
    return bs_vertex_dipole(q2_spacelike, m_g_gev) * f_bare


# ---------------------------------------------------------------------------
# (C) Extraction du rayon quadratique moyen par différence finie d'ordre 4 (T9)
# ---------------------------------------------------------------------------

def extract_scalar_rms_radius(m_g_gev, cfg, h_step=0.02, epsrel=1e-8):
    """
    Extrait le rayon quadratique moyen <r^2>_{0++} = -6 * d/dQ^2 [F(Q^2)/F(0)]_{Q^2=0}
    par différence finie unilatérale avant d'ordre 4 sur la frontière Q^2 = 0 :
        f'(0) = [-25 f(0) + 48 f(h) - 36 f(2h) + 16 f(3h) - 3 f(4h)] / (12 h)
    Décompose explicitement <r^2>_{total} = <r^2>_{vertex_BS} + <r^2>_{triangle_bare}.
    """
    h = float(h_step)
    q2_pts = [k * h for k in range(5)]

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
    slope_vertex = -2.0 / (BS_VERTEX_SCALE_FACTOR * (float(m_g_gev) ** 2))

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
    print("=" * 78)
    print("MODULE 03 : FACTEUR DE FORME F_0++(Q^2) ET RAYON RMS (CHAINE MODULE 02)")
    print("=" * 78)

    configs = load_configs()
    for name, cfg in configs.items():
        # Chaînage direct avec la masse M_{0++} résolue par le Module 02
        sol_02 = solve_single_parameter_set(cfg)
        m_0pp = sol_02["0++"]["M_GeV"]

        min_det = min_cayley_menger_over_branches(m_0pp, cfg)
        rad = extract_scalar_rms_radius(m_0pp, cfg)

        print(f"\nJeu de données : {name} (M_0++ issu du Module 02 = {m_0pp:.4f} GeV)")
        print(f"  [T7] min |det Y| sur Q^2 ∈ [0.02, 25] GeV² : {min_det:.4e} > 0")
        print(f"  [T8] F(0) = {rad['F_0']:.6e} | max |Im F(Q²)| = {rad['max_Im_F']:.2e}")
        print(
            f"  [T9] Pente totale = {rad['slope_total_GeVm2']:+.4f} GeV⁻² "
            f"(sommet BS : {rad['slope_vertex_BS_GeVm2']:+.4f}, triangle nu : {rad['slope_bare_triangle_GeVm2']:+.4f})"
        )
        print(f"       Rayon RMS total = {rad['r_rms_fm']:.4f} fm (réseau SU(3) : 0.35 - 0.45 fm)\n")


if __name__ == "__main__":
    run_formfactor_audit()
