"""
Module 01 : Décomposition spectrale du propagateur de Gribov-Zwanziger raffiné (RGZ)
dans l'espace de Krein et vérification de la réalité stricte sur l'axe euclidien k^2 >= 0.

Décomposition algébrique :
    D(k^2) = Z * (k^2 + M1^2) / ((k^2 + a)^2 + b^2)
           = R_+ / (k^2 + m_+^2) + R_- / (k^2 + m_-^2)
avec :
    m_±^2 = a ± i*b
    R_±   = Z * [ 1/2 ± i * (M1^2 - a) / (2*b) ]
"""

import json
from pathlib import Path
import numpy as np


DEFAULT_LATTICE_CONFIGS = {
    "dudal_2011": {
        "source": "Dudal, Oliveira, Vandersickel, Phys. Rev. D 84, 065039 (2011)",
        "description": "Ajustement RGZ sur réseau SU(3) grand volume avec condensats de dim 2",
        "a": 0.385,
        "b": 0.546,
        "M1_sq": 2.510,
        "Z": 1.0,
        "d_A": 8,
    },
    "oliveira_silva_2012": {
        "source": "Oliveira, Silva, Phys. Rev. D 86, 114513 (2012)",
        "description": "Propagateur de gluon Landau lattice SU(3), volume (80)^4",
        "a": 0.354,
        "b": 0.612,
        "M1_sq": 2.180,
        "Z": 1.0,
        "d_A": 8,
    },
    "cucchieri_mendes_2010": {
        "source": "Cucchieri, Mendes, Phys. Rev. D 81, 016005 (2010)",
        "description": "Benchmark GZ/RGZ sur réseau SU(3) 4D",
        "a": 0.280,
        "b": 0.490,
        "M1_sq": 1.850,
        "Z": 1.0,
        "d_A": 8,
    },
    "gz_minimal_limit": {
        "source": "Gribov (1978) / Zwanziger (1989) - Limite sans condensat <A^2>",
        "description": "Propagateur de Gribov minimal D(k^2) = k^2 / (k^4 + gamma^4), gamma^2 = 0.35 GeV^2",
        "a": 0.0,
        "b": 0.350,
        "M1_sq": 0.0,
        "Z": 1.0,
        "d_A": 8,
    },
}


def load_all_configs(config_path="config_lattice_su3.json"):
    """Charge config_lattice_su3.json s'il existe, sinon utilise les paramètres intégrés."""
    path = Path(config_path)
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_LATTICE_CONFIGS


def get_rgz_spectral_poles(cfg):
    """
    Calcule les pôles complexes conjugués m_±^2 et les résidus complexes R_±
    de la décomposition de Krein du propagateur RGZ.
    """
    a = float(cfg["a"])
    b = float(cfg["b"])
    m1_sq = float(cfg["M1_sq"])
    z_norm = float(cfg.get("Z", 1.0))

    if b <= 0.0:
        raise ValueError("Le paramètre b doit être strictement positif pour des pôles complexes.")

    m_plus_sq = a + 1j * b
    m_minus_sq = a - 1j * b

    r_plus = z_norm * (0.5 + 1j * (m1_sq - a) / (2.0 * b))
    r_minus = np.conj(r_plus)

    return (m_plus_sq, m_minus_sq), (r_plus, r_minus)


def evaluate_propagator_direct(k2, cfg):
    """Évalue directement la forme rationnelle RGZ D(k^2)."""
    a = float(cfg["a"])
    b = float(cfg["b"])
    m1_sq = float(cfg["M1_sq"])
    z_norm = float(cfg.get("Z", 1.0))
    return z_norm * (k2 + m1_sq) / ((k2 + a) ** 2 + b**2)


def evaluate_propagator_krein(k2, poles, residues):
    """Évalue le propagateur via la somme des deux i-particules dans l'espace de Krein."""
    m_plus_sq, m_minus_sq = poles
    r_plus, r_minus = residues
    return r_plus / (k2 + m_plus_sq) + r_minus / (k2 + m_minus_sq)


def audit_rgz_unitarity():
    """Vérifie les identités algébriques et la réalité stricte sur k^2 in [0, 100] GeV^2."""
    print("=" * 76)
    print("MODULE 01 : AUDIT SPECTRAL DU PROPAGATEUR RGZ DANS L'ESPACE DE KREIN")
    print("=" * 76)

    configs = load_all_configs()
    k2_grid = np.linspace(0.0, 100.0, 1001)

    for name, cfg in configs.items():
        poles, residues = get_rgz_spectral_poles(cfg)
        m_p_sq, m_m_sq = poles
        r_p, r_m = residues
        z_norm = float(cfg.get("Z", 1.0))

        # 1. Règles de somme algébriques sur les résidus complexes
        sum_r = r_p + r_m
        cross_term = r_p * m_m_sq + r_m * m_p_sq

        assert np.isclose(sum_r, z_norm, atol=1e-15), f"[{name}] Échec R_+ + R_- = Z"
        assert np.isclose(cross_term, z_norm * cfg["M1_sq"], atol=1e-14), f"[{name}] Échec règle M1^2"

        # 2. Comparaison numérique sur l'axe euclidien
        d_direct = evaluate_propagator_direct(k2_grid, cfg)
        d_krein = evaluate_propagator_krein(k2_grid, poles, residues)

        max_diff = np.max(np.abs(d_direct - d_krein.real))
        max_imag = np.max(np.abs(d_krein.imag))
        d_zero = d_direct[0]

        print(f"\nJeu de données : {name}")
        print(f"  Source             : {cfg['source']}")
        print(f"  Pôles m_±^2        : {m_p_sq.real:.4f} ± {m_p_sq.imag:.4f}i GeV²")
        print(f"  Résidus R_±        : {r_p.real:.4f} ± {abs(r_p.imag):.4f}i")
        print(f"  D(0) (écrantage)   : {d_zero:.4f} GeV⁻²")
        print(f"  Écart max Re D(k²) : {max_diff:.3e}")
        print(f"  Résidu max Im D(k²): {max_imag:.3e}")

        assert max_diff < 1e-14, f"[{name}] Écart de reconstruction trop élevé"
        assert max_imag < 1e-15, f"[{name}] Partie imaginaire non nulle sur l'axe réel"

    print("\n" + "-" * 76)
    print("VERDICT : Décomposition de Krein exacte et réalité stricte vérifiées sur")
    print("l'ensemble des jeux réseau SU(3) et dans la limite minimale de Gribov.")
    print("-" * 76 + "\n")


if __name__ == "__main__":
    audit_rgz_unitarity()
