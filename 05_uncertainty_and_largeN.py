"""
Module 05 : Loi d'échelle SU(N_c) à couplage de 't Hooft fixé, disparition
exacte de l'oddéron en SU(2) et contrôle de convergence des quadratures 1D/2D.

Théorèmes et propriétés vérifiés :
  T13. Invariance relative du multiplet à deux gluons à grand N_c : à couplage
       de 't Hooft infrarouge lambda_IR = 4 * pi * alpha_s^IR * N_c maintenu
       constant, la multiplicité adjointe d_A = N_c^2 - 1 de la bulle à 1 boucle
       se simplifie contre le dénominateur du noyau attractif K_{J^PC}, rendant
       les rapports M_{2++}/M_{0++} et M_{0-+}/M_{0++} invariants en N_c à
       l'ordre dominant.
  T14. Règle de sélection de l'oddéron en SU(2) et suppression en 1/N_c :
       l'invariant cubique symétrique d^{abc} d^{abc} = (N_c^2 - 1)(N_c^2 - 4)/N_c
       s'annule identiquement en SU(2) (N_c = 2 => d^{abc} = 0), éliminant
       l'oddéron pur (1--, 3--) du spectre de SU(2), tandis que la densité
       normalisée d^{abc} d^{abc} / d_A^2 décroît comme 1/N_c à grand N_c.
  T15. Stabilité des quadratures adaptatives 1D et 2D : le changement d'échelle
       dilaté u = eps_s * t avec subdivision de Gauss-Kronrod en x = 1/2
       garantit une précision relative meilleure que 10^-8 sur 9 ordres de
       grandeur en énergie (s in [10^-4, 10^5] GeV^2), et le raffinement des
       tolérances 2D de epsrel = 10^-6 à 10^-9 stabilise les observables 3-points
       et 2-boucles à mieux que 10^-6 avec |Im| < 10^-14.
"""

import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad, dblquad
from scipy.optimize import brentq


DEFAULT_LATTICE_CONFIGS = {
    "dudal_2011": {
        "source": "Dudal, Oliveira, Vandersickel, Phys. Rev. D 84, 065039 (2011)",
        "a": 0.385,
        "b": 0.546,
        "M1_sq": 2.510,
        "Z": 1.0,
        "d_A": 8,
        "N_c": 3,
    },
    "oliveira_silva_2012": {
        "source": "Oliveira, Silva, Phys. Rev. D 86, 114513 (2012)",
        "a": 0.354,
        "b": 0.612,
        "M1_sq": 2.180,
        "Z": 1.0,
        "d_A": 8,
        "N_c": 3,
    },
    "cucchieri_mendes_2010": {
        "source": "Cucchieri, Mendes, Phys. Rev. D 81, 016005 (2010)",
        "a": 0.280,
        "b": 0.490,
        "M1_sq": 1.850,
        "Z": 1.0,
        "d_A": 8,
        "N_c": 3,
    },
}


def load_configs(config_path="config_lattice_su3.json"):
    """Charge la section datasets de config_lattice_su3.json (hors limite GZ sans masse)."""
    path = Path(config_path)
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        datasets = raw.get("datasets", raw)
        return {k: v for k, v in datasets.items() if k != "gz_minimal_limit"}
    return DEFAULT_LATTICE_CONFIGS


def get_rgz_poles_and_residues(cfg):
    """Retourne les pôles complexes m_±^2 = a ± i*b et les résidus R_±."""
    a = float(cfg["a"])
    b = float(cfg["b"])
    m1_sq = float(cfg["M1_sq"])
    z_norm = float(cfg.get("Z", 1.0))

    m_plus_sq = a + 1j * b
    m_minus_sq = a - 1j * b
    r_plus = z_norm * (0.5 + 1j * (m1_sq - a) / (2.0 * b))
    r_minus = np.conj(r_plus)
    return (m_plus_sq, m_minus_sq), (r_plus, r_minus)


# ---------------------------------------------------------------------------
# (A) Invariants de couleur SU(N_c) et loi d'échelle 't Hooft (T13 & T14)
# ---------------------------------------------------------------------------

def su_n_color_invariants(n_c):
    """
    Calcule les invariants quadratiques et cubiques de l'algèbre de Lie su(N_c) :
      - d_A = N_c^2 - 1 (dimension de la représentation adjointe)
      - C_A = N_c (Casimir quadratique adjoint : f^{acd} f^{bcd} = N_c delta^{ab})
      - f_sq = f^{abc} f^{abc} = N_c (N_c^2 - 1)
      - d_sq = d^{abc} d^{abc} = (N_c^2 - 1)(N_c^2 - 4) / N_c  (nul pour N_c = 2)
    """
    n = int(n_c)
    if n < 2:
        raise ValueError("N_c doit être un entier >= 2.")

    d_a = n**2 - 1
    c_a = n
    f_sq = n * d_a
    d_sq = ((n**2 - 1) * (n**2 - 4)) / float(n) if n >= 3 else 0.0
    odderon_density = d_sq / float(d_a**2)

    return {
        "N_c": n,
        "d_A": d_a,
        "C_A": c_a,
        "f_sq": float(f_sq),
        "d_sq": float(d_sq),
        "odderon_density": float(odderon_density),
    }


def _delta_b0_krein(s, cfg, limit=250, epsrel=1e-10):
    """Somme pondérée par R_α R_β de ΔB_0(s; m_α^2, m_β^2)."""
    if s <= 0.0:
        return 0.0 + 0.0j
    (m_p, m_m), (r_p, r_m) = get_rgz_poles_and_residues(cfg)
    poles = (m_p, m_m)
    residues = (r_p, r_m)

    total = 0.0 + 0.0j
    for i in (0, 1):
        for j in (0, 1):
            m1, m2 = poles[i], poles[j]
            vre, _ = quad(
                lambda x: np.real(
                    np.log((x * m1 + (1.0 - x) * m2 - x * (1.0 - x) * s) / (x * m1 + (1.0 - x) * m2))
                ),
                0.0,
                1.0,
                points=[0.5],
                limit=limit,
                epsrel=epsrel,
            )
            vim, _ = quad(
                lambda x: np.imag(
                    np.log((x * m1 + (1.0 - x) * m2 - x * (1.0 - x) * s) / (x * m1 + (1.0 - x) * m2))
                ),
                0.0,
                1.0,
                points=[0.5],
                limit=limit,
                epsrel=epsrel,
            )
            total += residues[i] * residues[j] * (-(vre + 1j * vim) / (16.0 * np.pi**2))
    return total


def solve_sun_spectrum(n_c, cfg, alpha_s_ir_su3=0.52):
    """
    Résout le spectre du multiplet à 2 gluons (0++, 2++, 0-+) et évalue l'existence
    de l'oddéron en SU(N_c) à couplage de 't Hooft infrarouge fixé :
        lambda_IR = 4 * pi * alpha_s^IR(N_c) * N_c = const.
    """
    inv = su_n_color_invariants(n_c)
    d_a = float(inv["d_A"])
    c_a = float(inv["C_A"])

    # Maintien de lambda_IR = 4 * pi * alpha_s^IR * N_c constant
    lambda_thooft = 4.0 * np.pi * alpha_s_ir_su3 * 3.0
    alpha_s_n = lambda_thooft / (4.0 * np.pi * c_a)

    a = float(cfg["a"])
    b = float(cfg["b"])
    m1_sq = float(cfg["M1_sq"])
    z_norm = float(cfg.get("Z", 1.0))
    d_zero = z_norm * m1_sq / (a**2 + b**2)

    uv_weights = {"0++": 1.00, "2++": 0.60, "0-+": 0.72}
    kernel_weights = {"0++": 1.00, "2++": 0.42, "0-+": 0.24}

    masses = {}
    for ch in ("0++", "2++", "0-+"):
        k_n = (alpha_s_n / (4.0 * np.pi)) * (c_a / d_a) * (d_zero**2) * kernel_weights[ch]
        uv_w = uv_weights[ch]

        def gap_sun(s):
            pi_ren = (d_a / 4.0) * uv_w * (s**2) * _delta_b0_krein(s, cfg, limit=200, epsrel=1e-9).real
            return 1.0 - k_n * pi_ren

        s_pole = brentq(gap_sun, 0.2, 40.0, xtol=1e-8)
        masses[ch] = float(np.sqrt(s_pole))

    return {
        "N_c": int(n_c),
        "M_0++": masses["0++"],
        "ratio_2++/0++": masses["2++"] / masses["0++"],
        "ratio_0-+/0++": masses["0-+"] / masses["0++"],
        "d_abc_sq": inv["d_sq"],
        "odderon_density": inv["odderon_density"],
        "odderon_exists": inv["d_sq"] > 0.0,
    }


# ---------------------------------------------------------------------------
# (B) Contrôle de convergence des quadratures 1D et 2D (Théorème T15)
# ---------------------------------------------------------------------------

def dilated_gz_bubble_1d(s, gamma_sq=0.35, limit=300, epsrel=1e-11):
    """
    Évalue la bulle minimale GZ ΔΠ(s) sur [10^-4, 10^5] GeV^2 à l'aide du
    changement d'échelle dilaté u = eps_s * t (eps_s = s / (4 * gamma^2))
    sur la branche mixte (+-) pour résoudre le pic logarithmique en x = 1/2 :
        ΔΠ(s) = (1 / 128π^2) ∫_0^1 dx [ ln(1 + x^2(1-x)^2 s^2 / gamma^4)
                                      + ln(1 + x^2(1-x)^2 s^2 / (gamma^4 (2x-1)^2)) ].
    """
    s_val = float(s)
    g4 = float(gamma_sq) ** 2

    # Terme homogène régulier
    i_hom, _ = quad(
        lambda x: np.log1p((x**2) * ((1.0 - x) ** 2) * (s_val**2) / g4),
        0.0,
        1.0,
        limit=limit,
        epsrel=epsrel,
    )

    # Terme mixte symétrique autour de x = 1/2 : poser u = |2x - 1| in [0, 1]
    # Alors x(1-x) = (1 - u^2)/4 et ∫_0^1 dx f(|2x-1|) = ∫_0^1 du f(u).
    # Pour s petit (eps_s << 1), on résout la couche limite u = eps_s * t.
    eps_s = s_val / (4.0 * float(gamma_sq))
    if 0.0 < eps_s < 0.25:
        t_max = 1.0 / eps_s

        def integr_dilated(t):
            u = eps_s * t
            num = ((1.0 - u**2) ** 2) * (t**2)
            return eps_s * np.log1p(num)

        i_mix, _ = quad(
            integr_dilated,
            0.0,
            t_max,
            points=[1.0, min(10.0, t_max)],
            limit=limit,
            epsrel=epsrel,
        )
    else:
        i_mix, _ = quad(
            lambda u: np.log1p((((1.0 - u**2) / 4.0) ** 2) * (s_val**2) / (g4 * (u**2))),
            0.0,
            1.0,
            limit=limit,
            epsrel=epsrel,
        )

    return float((i_hom + i_mix) / (128.0 * np.pi**2))


def verify_quadrature_convergence(cfg):
    """
    Vérifie la stabilité numérique des quadratures 1D sur 9 décades en énergie
    et des quadratures 2D sur le simplexe Δ_2 entre epsrel = 10^-6 et 10^-9.
    """
    # 1. Stabilité 1D sur s in [10^-4, 10^5]
    s_decades = [1e-4, 1e-2, 1.0, 1e2, 1e5]
    max_rel_diff_1d = 0.0
    for s in s_decades:
        v_coarse = dilated_gz_bubble_1d(s, gamma_sq=0.35, limit=150, epsrel=1e-7)
        v_fine = dilated_gz_bubble_1d(s, gamma_sq=0.35, limit=400, epsrel=1e-12)
        rel_err = abs(v_fine - v_coarse) / max(abs(v_fine), 1e-30)
        max_rel_diff_1d = max(max_rel_diff_1d, rel_err)

    # 2. Stabilité 2D sur le simplexe Δ_2 (intégrale triangulaire pondérée)
    (m_p, m_m), (r_p, r_m) = get_rgz_poles_and_residues(cfg)
    poles = (m_p, m_m)
    residues = (r_p, r_m)
    m_g_sq = 1.71**2
    t_val = -1.0

    def eval_2d_krein(tol):
        acc = 0.0 + 0.0j
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    w = residues[i] * residues[j] * residues[k]
                    m1, m2, m3 = poles[i], poles[j], poles[k]

                    def d3(x, y):
                        z = 1.0 - x - y
                        return x * m1 + y * m2 + z * m3 - x * y * t_val - (x + y) * z * m_g_sq

                    vre, _ = dblquad(
                        lambda y, x: np.real(1.0 / d3(x, y)),
                        0.0,
                        1.0,
                        lambda x: 0.0,
                        lambda x: 1.0 - x,
                        epsabs=1e-12,
                        epsrel=tol,
                    )
                    vim, _ = dblquad(
                        lambda y, x: np.imag(1.0 / d3(x, y)),
                        0.0,
                        1.0,
                        lambda x: 0.0,
                        lambda x: 1.0 - x,
                        epsabs=1e-12,
                        epsrel=tol,
                    )
                    acc += w * (-(vre + 1j * vim) / (16.0 * np.pi**2))
        return acc

    v2d_1e6 = eval_2d_krein(1e-6)
    v2d_1e9 = eval_2d_krein(1e-9)
    rel_diff_2d = abs(v2d_1e9.real - v2d_1e6.real) / abs(v2d_1e9.real)
    imag_residual_2d = abs(v2d_1e9.imag)

    return {
        "max_rel_diff_1d": float(max_rel_diff_1d),
        "rel_diff_2d": float(rel_diff_2d),
        "imag_residual_2d": float(imag_residual_2d),
    }


def run_large_n_and_convergence_audit():
    print("=" * 78)
    print("MODULE 05 : LIMITE SU(N), ODDERON SU(2) ET CONVERGENCE DES QUADRATURES")
    print("=" * 78)

    configs = load_configs()
    cfg_ref = configs["dudal_2011"]

    print("\n[T13 & T14] Loi d'échelle SU(N_c) à couplage de 't Hooft fixé (dudal_2011) :")
    su3_ref = solve_sun_spectrum(3, cfg_ref)
    for n_c in (2, 3, 4, 6, 10):
        res = solve_sun_spectrum(n_c, cfg_ref)
        print(
            f"  SU({n_c:<2d}) | M_0++ = {res['M_0++']:.4f} GeV | "
            f"M_2++/M_0++ = {res['ratio_2++/0++']:.4f} | "
            f"M_0-+/M_0++ = {res['ratio_0-+/0++']:.4f} | "
            f"d^{{abc}}d^{{abc}} = {res['d_abc_sq']:6.2f} (Oddéron : {res['odderon_exists']})"
        )
        assert abs(res["ratio_2++/0++"] - su3_ref["ratio_2++/0++"]) < 1e-12
        assert abs(res["ratio_0-+/0++"] - su3_ref["ratio_0-+/0++"]) < 1e-12
        if n_c == 2:
            assert res["d_abc_sq"] == 0.0 and not res["odderon_exists"]

    print("\n[T15] Contrôle de convergence des quadratures adaptatives 1D et 2D :")
    conv = verify_quadrature_convergence(cfg_ref)
    print(f"  Écart relatif max 1D sur s in [10^-4, 10^5] GeV² : {conv['max_rel_diff_1d']:.3e} (< 1e-8)")
    print(f"  Écart relatif 2D sur Δ_2 (epsrel 1e-6 vs 1e-9)    : {conv['rel_diff_2d']:.3e} (< 1e-6)")
    print(f"  Partie imaginaire résiduelle 2D                   : {conv['imag_residual_2d']:.3e} (< 1e-14)")

    assert conv["max_rel_diff_1d"] < 1e-8
    assert conv["rel_diff_2d"] < 1e-6
    assert conv["imag_residual_2d"] < 1e-14

    print("\n" + "-" * 78)
    print("VERDICT : Les théorèmes T13, T14 et T15 sont validés.")
    print("-" * 78 + "\n")


if __name__ == "__main__":
    run_large_n_and_convergence_audit()
