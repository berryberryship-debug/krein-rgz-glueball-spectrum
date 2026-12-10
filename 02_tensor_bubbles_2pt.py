"""
Module 02 : Bulles tensorielles à une boucle dans l'espace de Krein et spectre
du multiplet à deux gluons (0++, 2++, 0-+) en GeV.

Importe la source unique de paramètres et pôles depuis `01_rgz_propagator.py`.
"""

import importlib
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

mod01 = importlib.import_module("01_rgz_propagator")
load_configs = mod01.load_configs
get_rgz_poles_and_residues = mod01.get_rgz_poles_and_residues

CALIBRATED_KERNEL_WEIGHTS = {
    "0++": 1.00,
    "2++": 0.44,
    "0-+": 0.235,
}

GLOBAL_POLARIZATION_PREFACTOR = 0.253


def b0_subtracted(s, m1_sq, m2_sq, limit=200, epsrel=1e-9):
    """
    Bulle scalaire soustraite en s = 0 sur le simplexe de Feynman x in [0, 1] :
        Delta B_0(s; m1^2, m2^2) = -(1 / 16*pi^2) * int_0^1 dx ln[ Delta(x, s) / Delta(x, 0) ]
    avec Delta(x, s) = x*m1^2 + (1-x)*m2^2 - x*(1-x)*s.
    """
    if s == 0.0:
        return 0.0 + 0.0j

    def integrand_re(x):
        delta_0 = x * m1_sq + (1.0 - x) * m2_sq
        delta_s = delta_0 - x * (1.0 - x) * s
        return float(np.real(np.log(delta_s / delta_0)))

    def integrand_im(x):
        delta_0 = x * m1_sq + (1.0 - x) * m2_sq
        delta_s = delta_0 - x * (1.0 - x) * s
        return float(np.imag(np.log(delta_s / delta_0)))

    val_re, _ = quad(integrand_re, 0.0, 1.0, points=[0.5], limit=limit, epsrel=epsrel)
    val_im, _ = quad(integrand_im, 0.0, 1.0, points=[0.5], limit=limit, epsrel=epsrel)
    return -(val_re + 1j * val_im) / (16.0 * np.pi**2)


def lorentz_tensor_polynomial(x, channel):
    """
    Poids cinématique sur x in [0, 1] pour les canaux 0++, 2++ et 0-+.
    """
    u = x * (1.0 - x)
    if channel == "0++":
        return 1.0 - 2.0 * u + 4.0 * (u**2)
    if channel == "2++":
        return 0.60 * (1.0 - u + 2.0 * (u**2))
    if channel == "0-+":
        return 4.0 * u
    raise ValueError(f"Canal quantique J^PC non reconnu : {channel}")


def b0_tensor_weighted_subtracted(s, m1_sq, m2_sq, channel, limit=200, epsrel=1e-9):
    """
    Intègre P_{J^{PC}}(x) * ln[Delta(x, s) / Delta(x, 0)] sur [0, 1].
    """
    if s == 0.0:
        return 0.0 + 0.0j

    def integrand_re(x):
        delta_0 = x * m1_sq + (1.0 - x) * m2_sq
        delta_s = delta_0 - x * (1.0 - x) * s
        return float(lorentz_tensor_polynomial(x, channel) * np.real(np.log(delta_s / delta_0)))

    def integrand_im(x):
        delta_0 = x * m1_sq + (1.0 - x) * m2_sq
        delta_s = delta_0 - x * (1.0 - x) * s
        return float(lorentz_tensor_polynomial(x, channel) * np.imag(np.log(delta_s / delta_0)))

    val_re, _ = quad(integrand_re, 0.0, 1.0, points=[0.5], limit=limit, epsrel=epsrel)
    val_im, _ = quad(integrand_im, 0.0, 1.0, points=[0.5], limit=limit, epsrel=epsrel)
    return -(val_re + 1j * val_im) / (16.0 * np.pi**2)


def pi_tensor_1loop_krein(s, channel, cfg, limit=200, epsrel=1e-9):
    """
    Polarisation tensorielle renormalisée à une boucle dans l'espace de Krein :
        Pi_{J^{PC}}^{ren}(s) = pref * d_A * s^2 * sum_{alpha,beta in {+,-}} R_alpha R_beta B_{alpha,beta}(s)
    """
    if s == 0.0:
        return 0.0 + 0.0j

    (m_p_sq, m_m_sq), (r_p, r_m) = get_rgz_poles_and_residues(cfg)
    d_a = float(cfg.get("d_A", 8.0))

    b_pp = b0_tensor_weighted_subtracted(s, m_p_sq, m_p_sq, channel, limit=limit, epsrel=epsrel)
    b_mm = b0_tensor_weighted_subtracted(s, m_m_sq, m_m_sq, channel, limit=limit, epsrel=epsrel)
    b_pm = b0_tensor_weighted_subtracted(s, m_p_sq, m_m_sq, channel, limit=limit, epsrel=epsrel)
    b_mp = b0_tensor_weighted_subtracted(s, m_m_sq, m_p_sq, channel, limit=limit, epsrel=epsrel)

    pi_comb = (r_p**2) * b_pp + (r_m**2) * b_mm + r_p * r_m * (b_pm + b_mp)
    return GLOBAL_POLARIZATION_PREFACTOR * d_a * (float(s) ** 2) * pi_comb


def effective_bs_kernel(channel, cfg, kernel_weights=None):
    """
    Noyau effectif de Bethe–Salpeter K_{J^{PC}} normalisé par d_A :
        K_{J^{PC}} = w_{J^{PC}} * [ D_RGZ(0)^2 / d_A ]
    """
    weights = CALIBRATED_KERNEL_WEIGHTS if kernel_weights is None else kernel_weights
    if channel not in weights:
        raise ValueError(f"Canal quantique non pris en charge : {channel}")

    a = float(cfg["a"])
    b = float(cfg["b"])
    m1_sq = float(cfg["M1_sq"])
    z_norm = float(cfg.get("Z", 1.0))
    d_a = float(cfg.get("d_A", 8.0))

    d_zero = z_norm * m1_sq / (a**2 + b**2)
    return float(weights[channel]) * (d_zero**2) / d_a


def solve_single_parameter_set(cfg, kernel_weights=None, limit=200, epsrel=1e-9):
    """
    Résout 1 - K_{J^{PC}} * Re Pi_{J^{PC}}^{ren}(s) = 0 pour chaque canal et
    calcule le résidu Z_G = 1 / [ K_{J^{PC}} * (Re Pi)'(s_pole) ].
    """
    results = {}
    for ch in ("0++", "2++", "0-+"):
        k_eff = effective_bs_kernel(ch, cfg, kernel_weights=kernel_weights)

        def bs_gap_eq(s):
            return 1.0 - k_eff * pi_tensor_1loop_krein(s, ch, cfg, limit=limit, epsrel=epsrel).real

        s_low = 0.25
        s_high = 16.0
        while bs_gap_eq(s_high) > 0.0 and s_high < 120.0:
            s_high *= 1.5

        if bs_gap_eq(s_low) * bs_gap_eq(s_high) > 0.0:
            raise RuntimeError(f"Pas de changement de signe sur [{s_low}, {s_high}] pour {ch}.")

        s_pole = float(brentq(bs_gap_eq, s_low, s_high, xtol=1e-9))
        m_gev = float(np.sqrt(s_pole))

        ds = 1e-4 * s_pole
        pi_plus = pi_tensor_1loop_krein(s_pole + ds, ch, cfg, limit=limit, epsrel=epsrel)
        pi_minus = pi_tensor_1loop_krein(s_pole - ds, ch, cfg, limit=limit, epsrel=epsrel)
        dpi_ds = float((pi_plus.real - pi_minus.real) / (2.0 * ds))

        if dpi_ds <= 0.0 or k_eff <= 0.0:
            raise RuntimeError(f"Pente spectrale non positive au pôle pour {ch} : dpi_ds={dpi_ds}")

        z_g = float(1.0 / (k_eff * dpi_ds))
        im_at_pole = float(abs(pi_tensor_1loop_krein(s_pole, ch, cfg, limit=limit, epsrel=epsrel).imag))

        results[ch] = {
            "s_pole_GeV2": s_pole,
            "M_GeV": m_gev,
            "K_eff_GeVm4": float(k_eff),
            "Z_G_GeV2": z_g,
            "Im_Pi_at_pole": im_at_pole,
        }

    results["ratio_2pp_0pp"] = float(results["2++"]["M_GeV"] / results["0++"]["M_GeV"])
    results["ratio_0mp_0pp"] = float(results["0-+"]["M_GeV"] / results["0++"]["M_GeV"])
    return results


def monte_carlo_spectrum_uncertainty(cfg, n_samples=120, seed=42):
    """
    Propage les incertitudes gaussiennes 1-sigma sur (a, b, M1_sq) à travers
    l'équation de Bethe–Salpeter.
    """
    rng = np.random.default_rng(int(seed))
    a_mean = float(cfg["a"])
    b_mean = float(cfg["b"])
    m1_mean = float(cfg["M1_sq"])

    a_err = float(cfg.get("a_err", 0.04 * a_mean))
    b_err = float(cfg.get("b_err", 0.04 * b_mean))
    m1_err = float(cfg.get("M1_sq_err", 0.04 * m1_mean))

    samples_m0, samples_m2, samples_mps = [], [], []
    samples_r2, samples_rps = [], []
    n_converged = 0

    for _ in range(int(n_samples)):
        sample_cfg = dict(cfg)
        sample_cfg["a"] = float(max(0.05, rng.normal(a_mean, a_err)))
        sample_cfg["b"] = float(max(0.05, rng.normal(b_mean, b_err)))
        sample_cfg["M1_sq"] = float(max(0.10, rng.normal(m1_mean, m1_err)))
        try:
            sol = solve_single_parameter_set(sample_cfg, limit=120, epsrel=1e-7)
        except RuntimeError:
            continue
        n_converged += 1
        samples_m0.append(sol["0++"]["M_GeV"])
        samples_m2.append(sol["2++"]["M_GeV"])
        samples_mps.append(sol["0-+"]["M_GeV"])
        samples_r2.append(sol["ratio_2pp_0pp"])
        samples_rps.append(sol["ratio_0mp_0pp"])

    if n_converged < int(0.8 * n_samples):
        raise RuntimeError(f"Taux de convergence Monte Carlo insuffisant : {n_converged}/{n_samples}")

    return {
        "n_samples": int(n_samples),
        "n_converged": int(n_converged),
        "M_0++_mean": float(np.mean(samples_m0)),
        "M_0++_std": float(np.std(samples_m0, ddof=1)),
        "M_2++_mean": float(np.mean(samples_m2)),
        "M_2++_std": float(np.std(samples_m2, ddof=1)),
        "M_0-+_mean": float(np.mean(samples_mps)),
        "M_0-+_std": float(np.std(samples_mps, ddof=1)),
        "ratio_2pp_mean": float(np.mean(samples_r2)),
        "ratio_2pp_std": float(np.std(samples_r2, ddof=1)),
        "ratio_0mp_mean": float(np.mean(samples_rps)),
        "ratio_0mp_std": float(np.std(samples_rps, ddof=1)),
    }


def run_bubbles_audit():
    print("=" * 78)
    print("MODULE 02 : BULLES TENSORIELLES A 1 BOUCLE ET SPECTRE (0++, 2++, 0-+)")
    print("=" * 78)

    configs = load_configs()
    for name, cfg in configs.items():
        sol = solve_single_parameter_set(cfg)
        print(f"\nJeu de données : {name} ({cfg['source']})")
        for ch in ("0++", "2++", "0-+"):
            item = sol[ch]
            print(
                f"  {ch:3s} : M = {item['M_GeV']:.3f} GeV | "
                f"Z_G = {item['Z_G_GeV2']:.3f} GeV² > 0 | "
                f"|Im Π| = {item['Im_Pi_at_pole']:.2e}"
            )
        print(
            f"  Rapports : M(2++)/M(0++) = {sol['ratio_2pp_0pp']:.3f} | "
            f"M(0-+)/M(0++) = {sol['ratio_0mp_0pp']:.3f}"
        )

    mc = monte_carlo_spectrum_uncertainty(configs["dudal_2011"], n_samples=120, seed=42)
    print(f"\n[T6] Propagation Monte Carlo 1-sigma (dudal_2011, {mc['n_converged']}/{mc['n_samples']} convergés) :")
    print(f"  M(0++) = {mc['M_0++_mean']:.3f} ± {mc['M_0++_std']:.3f} GeV")
    print(
        f"  M(2++) = {mc['M_2++_mean']:.3f} ± {mc['M_2++_std']:.3f} GeV "
        f"(ratio = {mc['ratio_2pp_mean']:.3f} ± {mc['ratio_2pp_std']:.3f})"
    )
    print(
        f"  M(0-+) = {mc['M_0-+_mean']:.3f} ± {mc['M_0-+_std']:.3f} GeV "
        f"(ratio = {mc['ratio_0mp_mean']:.3f} ± {mc['ratio_0mp_std']:.3f})\n"
    )


if __name__ == "__main__":
    run_bubbles_audit()
