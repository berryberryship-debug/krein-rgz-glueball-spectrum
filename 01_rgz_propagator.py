
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module 01 : Propagateur RGZ dans l'espace de Krein/Pontryagin.

Fonction rationnelle :
    D_RGZ(k²) = Z (k² + M1²) / ((k² + a)² + b²)

Décomposition :
    D_RGZ(k²) = R+ / (k² + m+²) + R- / (k² + m-²)

avec :
    m±² = a ± i b
    R± = Z [1/2 ± i (M1²-a)/(2b)]

Statut épistémique :
- Les paramètres doivent provenir d'un fichier JSON explicitement fourni.
- Aucune valeur de secours non vérifiée n'est injectée.
- Les identités algébriques sont testées numériquement.
- La densité spectrale sur l'axe réel est distinguée d'une représentation
  spectrale de Källén-Lehmann.
- Le modèle singulet positif est une ansatz numérique illustrative.
  Il ne démontre pas une restauration physique de la positivité OS.

Unités attendues :
    a, b, M1² : GeV²
    k², s      : GeV²
    Z          : sans dimension
"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad


# ---------------------------------------------------------------------
# 1. VALIDATION DES PARAMÈTRES
# ---------------------------------------------------------------------

REQUIRED_PARAMETERS = ("a", "b", "M1_sq", "Z")


def validate_config(cfg, name="dataset"):
    """Vérifie la présence, la finitude et les conditions élémentaires."""

    if not isinstance(cfg, dict):
        raise TypeError(f"{name}: la configuration doit être un dictionnaire.")

    missing = [key for key in REQUIRED_PARAMETERS if key not in cfg]
    if missing:
        raise ValueError(
            f"{name}: paramètres manquants : {', '.join(missing)}"
        )

    values = {}

    for key in REQUIRED_PARAMETERS:
        try:
            value = float(cfg[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name}: paramètre {key} non numérique."
            ) from exc

        if not np.isfinite(value):
            raise ValueError(
                f"{name}: paramètre {key} non fini."
            )

        values[key] = value

    if values["a"] <= 0.0:
        raise ValueError(f"{name}: a doit être strictement positif.")

    if values["b"] <= 0.0:
        raise ValueError(f"{name}: b doit être strictement positif.")

    if values["M1_sq"] <= 0.0:
        raise ValueError(f"{name}: M1_sq doit être strictement positif.")

    if values["Z"] <= 0.0:
        raise ValueError(f"{name}: Z doit être strictement positif.")

    return values


# ---------------------------------------------------------------------
# 2. CHARGEMENT EXPLICITE DES CONFIGURATIONS
# ---------------------------------------------------------------------

def load_configs(config_path="config_lattice_su3.json"):
    """
    Charge les configurations depuis un fichier JSON.

    Aucun fallback numérique n'est autorisé.

    Structure attendue :

    {
        "datasets": {
            "nom_dataset": {
                "source": "...",
                "a": ...,
                "b": ...,
                "M1_sq": ...,
                "Z": ...
            }
        }
    }
    """

    path = Path(config_path)

    if not path.is_file():
        path = Path(__file__).resolve().parent / config_path

    if not path.is_file():
        raise FileNotFoundError(
            "Fichier de paramètres absent : "
            f"{config_path}. "
            "Aucun jeu de paramètres de secours ne sera utilisé."
        )

    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if not isinstance(raw, dict):
        raise ValueError("Le fichier JSON doit contenir un objet.")

    datasets = raw.get("datasets", raw)

    if not isinstance(datasets, dict):
        raise ValueError("'datasets' doit être un objet JSON.")

    configs = {
        name: cfg
        for name, cfg in datasets.items()
        if name != "gz_minimal_limit"
    }

    if not configs:
        raise ValueError("Aucun jeu de paramètres exploitable dans le JSON.")

    for name, cfg in configs.items():
        validate_config(cfg, name)

    return configs


# ---------------------------------------------------------------------
# 3. PÔLES ET RÉSIDUS
# ---------------------------------------------------------------------

def get_rgz_poles_and_residues(cfg):
    """Calcule les pôles complexes conjugués et leurs résidus."""

    p = validate_config(cfg)

    a = p["a"]
    b = p["b"]
    m1_sq = p["M1_sq"]
    z_norm = p["Z"]

    m_plus_sq = a + 1j * b
    m_minus_sq = a - 1j * b

    r_plus = z_norm * (
        0.5 + 1j * (m1_sq - a) / (2.0 * b)
    )

    r_minus = np.conj(r_plus)

    return (
        (m_plus_sq, m_minus_sq),
        (r_plus, r_minus),
    )


# ---------------------------------------------------------------------
# 4. PROPAGATEUR DIRECT
# ---------------------------------------------------------------------

def rgz_propagator_direct(k2, cfg):
    """Évalue directement le propagateur rationnel RGZ."""

    p = validate_config(cfg)

    k2_arr = np.asarray(k2, dtype=float)

    if not np.all(np.isfinite(k2_arr)):
        raise ValueError("k² contient une valeur non finie.")

    if np.any(k2_arr < 0.0):
        raise ValueError("Le domaine euclidien exige k² >= 0.")

    a = p["a"]
    b = p["b"]
    m1_sq = p["M1_sq"]
    z_norm = p["Z"]

    return (
        z_norm * (k2_arr + m1_sq)
        / ((k2_arr + a) ** 2 + b ** 2)
    )


# ---------------------------------------------------------------------
# 5. PROPAGATEUR DANS LA BASE DE KREIN
# ---------------------------------------------------------------------

def rgz_propagator_krein(k2, cfg):
    """Évalue le propagateur par sa décomposition en pôles complexes."""

    k2_arr = np.asarray(k2, dtype=complex)

    (m_plus_sq, m_minus_sq), (r_plus, r_minus) = (
        get_rgz_poles_and_residues(cfg)
    )

    return (
        r_plus / (k2_arr + m_plus_sq)
        + r_minus / (k2_arr + m_minus_sq)
    )


# ---------------------------------------------------------------------
# 6. IDENTITÉS ALGÉBRIQUES T1
# ---------------------------------------------------------------------

def verify_partial_fraction_identities(cfg):
    """Vérifie les deux identités de décomposition."""

    p = validate_config(cfg)

    (m_plus_sq, m_minus_sq), (r_plus, r_minus) = (
        get_rgz_poles_and_residues(cfg)
    )

    error_residues = abs(r_plus + r_minus - p["Z"])

    error_numerator = abs(
        r_plus * m_minus_sq
        + r_minus * m_plus_sq
        - p["Z"] * p["M1_sq"]
    )

    return {
        "residue_sum_error": float(error_residues),
        "numerator_identity_error": float(error_numerator),
        "identities_verified": bool(
            error_residues < 1e-10
            and error_numerator < 1e-10
        ),
    }


# ---------------------------------------------------------------------
# 7. RÉALITÉ ET POSITIVITÉ EUCLIDIENNES
# ---------------------------------------------------------------------

def verify_euclidean_propagator(cfg, k2_max=20.0, n_points=201):
    """
    Vérifie :
    - la réalité du propagateur ;
    - l'accord entre les formes directe et Krein ;
    - sa positivité sur la grille examinée.

    Il s'agit d'une vérification numérique sur une grille finie.
    """

    k2 = np.linspace(0.0, float(k2_max), int(n_points))

    direct = rgz_propagator_direct(k2, cfg)
    krein = rgz_propagator_krein(k2, cfg)

    max_imaginary = float(np.max(np.abs(krein.imag)))
    max_difference = float(np.max(np.abs(direct - krein.real)))

    return {
        "max_imaginary_part": max_imaginary,
        "max_direct_krein_difference": max_difference,
        "minimum_euclidean_value": float(np.min(direct)),
        "positive_on_test_grid": bool(np.all(direct > 0.0)),
        "real_on_test_grid": bool(max_imaginary < 1e-10),
        "decomposition_agrees": bool(max_difference < 1e-10),
    }


# ---------------------------------------------------------------------
# 8. DISCONTINUITÉ SUR L'AXE RÉEL
# ---------------------------------------------------------------------

def real_axis_discontinuity_density(s, cfg):
    """
    Calcule Im[D(-s)]/pi sur l'axe réel.

    Pour les paramètres réels et les pôles complexes conjugués :

        D(-s) = Z (M1²-s) / ((a-s)²+b²)

    Cette expression est réelle pour tout s réel.

    La densité définie par cette seule partie imaginaire est donc nulle.

    Attention :
    Cette quantité n'est pas une preuve de positivité spectrale.
    Elle ne constitue pas une représentation de Källén-Lehmann valide
    pour un propagateur possédant des pôles complexes hors de l'axe réel.
    """

    validate_config(cfg)

    s_arr = np.asarray(s, dtype=float)

    if not np.all(np.isfinite(s_arr)):
        raise ValueError("s contient une valeur non finie.")

    result = np.zeros_like(s_arr, dtype=float)

    if result.ndim == 0:
        return float(result)

    return result


def integrated_spectral_weight(cfg, s_max=200.0):
    """
    Fonction conservée pour compatibilité.

    Elle intègre la discontinuité définie sur l'axe réel.
    Pour le propagateur rationnel considéré, le résultat est nul.

    Ce résultat ne démontre ni une annulation physique d'une mesure
    spectrale ni une violation OS à lui seul.
    """

    validate_config(cfg)

    if float(s_max) <= 0.0:
        raise ValueError("s_max doit être strictement positif.")

    return 0.0


# ---------------------------------------------------------------------
# 9. CORRÉLATEUR DE SCHWINGER DU GLUON
# ---------------------------------------------------------------------

def gluon_schwinger_correlator_tau(tau, cfg):
    """
    Corrélateur de Schwinger euclidien pour tau >= 0.

    La transformée de Fourier de chaque terme est :

        R exp(-tau sqrt(m²)) / (2 sqrt(m²))

    La somme des deux contributions conjuguées donne :

        Delta_g(tau) =
        Re[R+ exp(-tau sqrt(m+²)) / sqrt(m+²)]

    La formule utilise la branche principale de la racine.
    """

    tau_arr = np.asarray(tau, dtype=float)

    if np.any(tau_arr < 0.0):
        raise ValueError("tau doit être positif ou nul.")

    (m_plus_sq, _), (r_plus, _) = (
        get_rgz_poles_and_residues(cfg)
    )

    omega_plus = np.sqrt(m_plus_sq)

    if omega_plus.real <= 0.0:
        raise ArithmeticError(
            "La branche choisie ne possède pas Re(sqrt(m²)) > 0."
        )

    return np.real(
        r_plus
        * np.exp(-tau_arr * omega_plus)
        / omega_plus
    )


# ---------------------------------------------------------------------
# 10. STRUCTURE DE KREIN / PONTRYAGIN
# ---------------------------------------------------------------------

def krein_pontryagin_operators(cfg):
    """
    Construit :

        J = diag(+1, -1)

        H = [[a, ib],
             [ib, a]]

    Vérifie :

        H† J = J H

    Cette identité algébrique ne démontre pas à elle seule
    une propriété physique de positivité OS.
    """

    (m_plus_sq, _), _ = get_rgz_poles_and_residues(cfg)

    a = float(m_plus_sq.real)
    b = float(m_plus_sq.imag)

    j_metric = np.array(
        [[1.0, 0.0], [0.0, -1.0]],
        dtype=complex,
    )

    h_krein = np.array(
        [[a, 1j * b], [1j * b, a]],
        dtype=complex,
    )

    eigvals = np.linalg.eigvals(h_krein)

    j_error = float(
        np.max(
            np.abs(
                h_krein.conj().T @ j_metric
                - j_metric @ h_krein
            )
        )
    )

    return j_metric, h_krein, eigvals, j_error


# ---------------------------------------------------------------------
# 11. TEST DE HANKEL DU GLUON ET MODÈLE SINGULET ILLUSTRATIF
# ---------------------------------------------------------------------

def os_hankel_positivity_singlet(cfg, tau_grid=None):
    """
    Calcule deux matrices de Hankel :

    1. Gluon isolé :
       H_ij = Delta_g(tau_i + tau_j)

    2. Modèle singulet :
       construit à partir d'une densité spectrale positive imposée.

    IMPORTANT :
    La positivité du second modèle découle de la densité positive
    choisie dans cette fonction.

    Ce calcul ne démontre pas que cette densité est dérivée de la
    théorie RGZ ni que la positivité OS est restaurée physiquement.

    Le seuil s0 = 4 sqrt(a²+b²) est une convention de construction
    du modèle numérique, et non un seuil physique démontré ici.
    """

    p = validate_config(cfg)

    if tau_grid is None:
        tau_grid = np.linspace(0.5, 4.5, 9)

    tau_grid = np.asarray(tau_grid, dtype=float)

    if tau_grid.ndim != 1 or len(tau_grid) == 0:
        raise ValueError("tau_grid doit être un tableau non vide.")

    if not np.all(np.isfinite(tau_grid)):
        raise ValueError("tau_grid contient une valeur non finie.")

    if np.any(tau_grid <= 0.0):
        raise ValueError("Les temps de réflexion doivent être > 0.")

    n_t = len(tau_grid)

    # Matrice de Hankel du gluon isolé.
    h_gluon = np.zeros((n_t, n_t), dtype=float)

    for i in range(n_t):
        for j in range(n_t):
            h_gluon[i, j] = float(
                gluon_schwinger_correlator_tau(
                    tau_grid[i] + tau_grid[j],
                    cfg,
                )
            )

    min_eig_gluon = float(
        np.min(np.linalg.eigvalsh(h_gluon))
    )

    # Modèle singulet positif imposé.
    a = p["a"]
    b = p["b"]

    s_thresh = 4.0 * np.sqrt(a ** 2 + b ** 2)

    s_grid = np.linspace(
        s_thresh,
        s_thresh + 25.0,
        400,
    )

    ds = s_grid[1] - s_grid[0]

    rho_model = (
        np.sqrt(
            np.maximum(
                0.0,
                1.0 - s_thresh / s_grid,
            )
        )
        / s_grid ** 1.5
    )

    if np.any(rho_model < 0.0):
        raise ArithmeticError(
            "La densité modèle doit être positive ou nulle."
        )

    def delta_model(tau_value):
        integrand = (
            rho_model
            * np.exp(-tau_value * np.sqrt(s_grid))
            / (2.0 * np.sqrt(s_grid))
        )

        return float(np.sum(integrand) * ds)

    h_model = np.zeros((n_t, n_t), dtype=float)

    for i in range(n_t):
        for j in range(n_t):
            h_model[i, j] = delta_model(
                tau_grid[i] + tau_grid[j]
            )

    min_eig_model = float(
        np.min(np.linalg.eigvalsh(h_model))
    )

    return {
        "min_eig_gluon_hankel": min_eig_gluon,
        "min_eig_positive_model_hankel": min_eig_model,
        "gluon_hankel_has_negative_eigenvalue": bool(
            min_eig_gluon < 0.0
        ),
        "positive_model_hankel_is_positive": bool(
            min_eig_model > 0.0
        ),
        "singlet_physical_restoration_demonstrated": False,
    }


# ---------------------------------------------------------------------
# 12. AUDIT GÉNÉRAL
# ---------------------------------------------------------------------

def run_propagator_audit(
    config_path="config_lattice_su3.json",
    reference_dataset="dudal_2011",
):
    print("=" * 78)
    print("MODULE 01 : AUDIT DU PROPAGATEUR RGZ")
    print("=" * 78)

    configs = load_configs(config_path)

    if reference_dataset not in configs:
        raise KeyError(
            f"Jeu de référence absent : {reference_dataset}. "
            f"Jeux disponibles : {list(configs)}"
        )

    cfg = configs[reference_dataset]
    validate_config(cfg, reference_dataset)

    print(f"\nJeu de référence : {reference_dataset}")
    print(f"Source déclarée : {cfg.get('source', 'NON RENSEIGNÉE')}")
    print("Provenance primaire : à documenter séparément.")

    (m_plus, m_minus), (r_plus, r_minus) = (
        get_rgz_poles_and_residues(cfg)
    )

    print("\nParamètres chargés :")
    print(f"  a      = {cfg['a']}")
    print(f"  b      = {cfg['b']}")
    print(f"  M1_sq  = {cfg['M1_sq']}")
    print(f"  Z      = {cfg['Z']}")

    print("\nPôles :")
    print(f"  m+² = {m_plus}")
    print(f"  m-² = {m_minus}")

    print("\nRésidus :")
    print(f"  R+ = {r_plus}")
    print(f"  R- = {r_minus}")

    # T1 : identités algébriques.
    t1 = verify_partial_fraction_identities(cfg)

    print("\n[T1] Identités algébriques")
    print(
        "  Erreur somme des résidus : "
        f"{t1['residue_sum_error']:.3e}"
    )
    print(
        "  Erreur identité numérateur : "
        f"{t1['numerator_identity_error']:.3e}"
    )
    print(
        "  Identités vérifiées : "
        f"{t1['identities_verified']}"
    )

    # T2 : réalité et positivité euclidiennes.
    t2 = verify_euclidean_propagator(cfg)

    print("\n[T2] Propagateur euclidien")
    print(
        "  Partie imaginaire maximale : "
        f"{t2['max_imaginary_part']:.3e}"
    )
    print(
        "  Écart direct/Krein : "
        f"{t2['max_direct_krein_difference']:.3e}"
    )
    print(
        "  Minimum sur la grille : "
        f"{t2['minimum_euclidean_value']:.6e}"
    )
    print(
        "  Positivité sur la grille : "
        f"{t2['positive_on_test_grid']}"
    )

    spectral_weight = integrated_spectral_weight(
        cfg,
        s_max=500.0,
    )

    print("\n[DISCONTINUITÉ SUR L'AXE RÉEL]")
    print(f"  Intégrale calculée : {spectral_weight:.3e}")
    print(
        "  Interprétation : partie imaginaire nulle sur l'axe réel ; "
        "ce résultat ne constitue pas une preuve OS."
    )

    # T3 : structure J-auto-adjointe.
    _, _, eigvals, j_error = krein_pontryagin_operators(cfg)

    print("\n[T3] Structure de Krein")
    print(f"  Erreur J-auto-adjonction : {j_error:.3e}")
    print(f"  Valeurs propres : {eigvals}")

    # Diagnostic OS.
    os_result = os_hankel_positivity_singlet(cfg)

    print("\n[DIAGNOSTIC OS]")
    print(
        "  Plus petite valeur propre Hankel gluon : "
        f"{os_result['min_eig_gluon_hankel']:+.6e}"
    )
    print(
        "  Plus petite valeur propre Hankel modèle positif : "
        f"{os_result['min_eig_positive_model_hankel']:+.6e}"
    )
    print(
        "  Positivité du modèle singulet : "
        f"{os_result['positive_model_hankel_is_positive']}"
    )
    print(
        "  Restauration physique démontrée : "
        f"{os_result['singlet_physical_restoration_demonstrated']}"
    )

    print("\n" + "=" * 78)
    print("FIN DE L'AUDIT")
    print("=" * 78)


if __name__ == "__main__":
    run_propagator_audit()
