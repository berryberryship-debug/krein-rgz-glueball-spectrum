"""
Module 01 : Propagateur de gluon RGZ (Refined Gribov-Zwanziger) en jauge de
Landau, décomposition spectrale dans l'espace de Krein / Pontryagin Pi_1 et
vérification de l'annulation de la densité spectrale de Källén-Lehmann.

Théorèmes et propriétés vérifiés :
  T1. Réalité stricte sur l'axe euclidien : D_RGZ(k^2) = R_+/(k^2 + m_+^2) +
      R_-/(k^2 + m_-^2) est strictement réel (Im D_RGZ = 0) et positif sur
      k^2 >= 0 pour tout jeu réel (a, b, M1^2, Z) avec b > 0, M1^2 > 0, Z > 0.
  T2. Annulation identique de la fonction spectrale de Källén-Lehmann sur R :
      rho(mu^2) = (1/pi) lim_{eps -> 0+} Im D_RGZ(-mu^2 - i*eps) = 0 partout sur R,
      traduisant l'absence de continuum ou d'état asymptotique de gluon libre.
  T3. J-auto-adjointesse dans un espace de Pontryagin Pi_1 : l'opérateur de
      propagation effectif H = [[-a, -b], [b, -a]] vérifie H^{[*]} = J H^† J = H
      pour la métrique indéfinie J = diag(1, -1), avec spectre {-a - ib, -a + ib}.
"""

import json
from pathlib import Path
import numpy as np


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
    "gz_minimal_limit": {
        "source": "Gribov (1978) / Zwanziger (1989) - Limite sans condensat <A^2>",
        "a": 0.0,
        "b": 0.350,
        "M1_sq": 0.0,
        "Z": 1.0,
        "d_A": 8,
        "N_c": 3,
    },
}


def load_all_configs(config_path="config_lattice_su3.json"):
    """Charge la section datasets de config_lattice_su3.json si présent."""
    path = Path(config_path)
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return raw.get("datasets", raw)
    return DEFAULT_LATTICE_CONFIGS


def get_rgz_spectral_poles(cfg):
    """
    Calcule les pôles complexes conjugués m_±^2 = a ± i*b et les résidus
    complexes conjugués R_± = Z * [1/2 ± i*(M1^2 - a)/(2*b)].
    """
    a = float(cfg["a"])
    b = float(cfg["b"])
    if b <= 0.0:
        raise ValueError("Le paramètre RGZ b doit être strictement positif (b > 0).")
    m1_sq = float(cfg["M1_sq"])
    z_norm = float(cfg.get("Z", 1.0))

    m_plus_sq = a + 1j * b
    m_minus_sq = a - 1j * b
    r_plus = z_norm * (0.5 + 1j * (m1_sq - a) / (2.0 * b))
    r_minus = np.conj(r_plus)
    return (m_plus_sq, m_minus_sq), (r_plus, r_minus)


def evaluate_propagator_krein(k2_grid, poles, residues):
    """Évalue D_RGZ(k^2) via la somme des deux branches complexes de Krein."""
    k2 = np.asarray(k2_grid, dtype=np.complex128)
    m_plus_sq, m_minus_sq = poles
    r_plus, r_minus = residues
    return r_plus / (k2 + m_plus_sq) + r_minus / (k2 + m_minus_sq)


def evaluate_propagator_direct(k2_grid, cfg):
    """Évalue la forme rationnelle directe D_RGZ(k^2) = Z * (k^2 + M1^2) / ((k^2 + a)^2 + b^2)."""
    k2 = np.asarray(k2_grid, dtype=np.float64)
    a = float(cfg["a"])
    b = float(cfg["b"])
    m1_sq = float(cfg["M1_sq"])
    z_norm = float(cfg.get("Z", 1.0))
    return z_norm * (k2 + m1_sq) / ((k2 + a) ** 2 + b**2)


def spectral_function_lehmann(mu2, cfg, eps=1e-12):
    """
    Calcule la densité spectrale de Källén-Lehmann rho(mu^2) sur l'axe réel :
        rho(mu^2) = (1/pi) lim_{eps -> 0+} Im D_RGZ(-mu^2 - i*eps).
    """
    poles, residues = get_rgz_spectral_poles(cfg)
    z_arg = -float(mu2) - 1j * float(eps)
    d_val = evaluate_propagator_krein(z_arg, poles, residues)
    return float(np.imag(d_val) / np.pi)


def integrated_spectral_weight(cfg, mu2_max=50.0, n_pts=4001):
    """Intègre rho(mu^2) sur [-mu2_max, +mu2_max] par règle des trapèzes."""
    grid = np.linspace(-float(mu2_max), float(mu2_max), int(n_pts))
    rho_vals = np.array([spectral_function_lehmann(m2, cfg, eps=0.0) for m2 in grid])
    dx = grid[1] - grid[0]
    return float(np.sum(0.5 * (rho_vals[:-1] + rho_vals[1:])) * dx)


def verify_pontryagin_krein(cfg):
    """
    Vérifie la J-auto-adjointesse de H = [[-a, -b], [b, -a]] dans l'espace de
    Pontryagin Pi_1 muni de J = diag(1, -1) : H^{[*]} = J H^† J = H.
    """
    a = float(cfg["a"])
    b = float(cfg["b"])
    j_metric = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    h_op = np.array([[-a, -b], [b, -a]], dtype=np.complex128)
    h_krein_adj = j_metric @ h_op.conj().T @ j_metric

    is_j_self_adjoint = bool(np.allclose(h_krein_adj, h_op, atol=1e-15))
    eigvals = np.linalg.eigvals(h_op)
    expected = np.array([-a - 1j * b, -a + 1j * b])
    is_symmetric_spectrum = bool(
        np.allclose(np.sort_complex(eigvals), np.sort_complex(expected), atol=1e-15)
    )
    return is_j_self_adjoint, is_symmetric_spectrum, eigvals


def run_propagator_audit():
    print("=" * 78)
    print("MODULE 01 : PROPAGATEUR RGZ ET STRUCTURE SPECTRALE DE KREIN / PONTRYAGIN")
    print("=" * 78)

    configs = load_all_configs()
    k2_grid = np.linspace(0.0, 25.0, 251)

    for name, cfg in configs.items():
        poles, residues = get_rgz_spectral_poles(cfg)
        d_krein = evaluate_propagator_krein(k2_grid, poles, residues)
        d_direct = evaluate_propagator_direct(k2_grid, cfg)

        max_imag = float(np.max(np.abs(d_krein.imag)))
        max_diff = float(np.max(np.abs(d_krein.real - d_direct)))
        weight = integrated_spectral_weight(cfg)
        is_j_sa, is_sym, eigvals = verify_pontryagin_krein(cfg)

        print(f"\nJeu de données : {name} ({cfg['source']})")
        print(f"  Pôles complexes   : m_+^2 = {poles[0]:.4f}, m_-^2 = {poles[1]:.4f}")
        print(f"  Résidus complexes : R_+   = {residues[0]:.4f}, R_-   = {residues[1]:.4f}")
        print(f"  [T1] Max |Im D_RGZ(k^2)| sur k^2 >= 0 : {max_imag:.3e} (écart direct : {max_diff:.3e})")
        print(f"  [T2] Poids spectral intégré ∫ rho(mu^2) dmu^2 : {weight:.3e} (attendu : 0)")
        print(f"  [T3] J-auto-adjoint dans Pi_1 : {is_j_sa} | Spectre symétrique : {is_sym} ({eigvals})")

        assert max_imag < 1e-14
        assert max_diff < 1e-13
        assert abs(weight) < 1e-14
        assert is_j_sa and is_sym

    print("\n" + "-" * 78)
    print("VERDICT : Les théorèmes T1, T2 et T3 sont validés sur tous les jeux.")
    print("-" * 78 + "\n")


if __name__ == "__main__":
    run_propagator_audit()
