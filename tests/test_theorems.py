"""
Suite de validation automatisée CI/CD pour les 15 propriétés structurelles
et analytiques (T1–T15) de `krein-rgz-glueball-spectrum`.
"""

import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_module(filename):
    path = ROOT_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod01 = _load_module("01_rgz_propagator.py")
mod02 = _load_module("02_tensor_bubbles_2pt.py")
mod03 = _load_module("03_triangle_formfactor_3pt.py")
mod04 = _load_module("04_sunset_3gluon_2loop.py")
mod05 = _load_module("05_uncertainty_and_largeN.py")


@pytest.fixture(scope="module")
def configs():
    return mod01.load_configs(str(ROOT_DIR / "config_lattice_su3.json"))


# ---------------------------------------------------------------------------
# Module 01 : Propagateur RGZ dans l'espace de Krein et positivité OS (T1–T3)
# ---------------------------------------------------------------------------

def test_t1_rgz_partial_fraction_identities(configs):
    for cfg in configs.values():
        (m_p, m_m), (r_p, r_m) = mod01.get_rgz_poles_and_residues(cfg)
        assert abs((r_p + r_m) - cfg["Z"]) < 1e-14
        assert abs((r_p * m_m + r_m * m_p) - cfg["Z"] * cfg["M1_sq"]) < 1e-14


def test_t2_euclidean_positivity_and_kallen_lehmann_cancellation(configs):
    k2_grid = np.linspace(0.0, 25.0, 251)
    for cfg in configs.values():
        d_dir = mod01.rgz_propagator_direct(k2_grid, cfg)
        d_kr = mod01.rgz_propagator_krein(k2_grid, cfg)
        assert np.all(d_dir > 0.0)
        assert np.max(np.abs(d_kr.imag)) < 1e-15
        assert np.max(np.abs(d_dir - d_kr.real)) < 1e-14
        w_kl = mod01.integrated_spectral_weight(cfg, s_max=500.0)
        assert abs(w_kl) < 5e-3


def test_t3_pontryagin_j_self_adjointness_and_os_hankel_positivity(configs):
    for cfg in configs.values():
        _, _, eigvals, j_err = mod01.krein_pontryagin_operators(cfg)
        assert j_err < 1e-14
        assert len(eigvals) == 2

        os_res = mod01.os_hankel_positivity_singlet(cfg)
        assert os_res["os_violated_for_gluon"] is True
        assert os_res["os_restored_for_singlet"] is True


# ---------------------------------------------------------------------------
# Module 02 : Bulles tensorielles à 1 boucle et spectre 2-gluons (T4–T6)
# ---------------------------------------------------------------------------

def test_t4_tensor_bubbles_subtraction_and_imaginary_cancellation(configs):
    cfg = configs["dudal_2011"]
    for ch in ("0++", "2++", "0-+"):
        assert mod02.pi_tensor_1loop_krein(0.0, ch, cfg) == 0.0 + 0.0j
        for s in (0.5, 2.0, 5.0, 12.0):
            val = mod02.pi_tensor_1loop_krein(s, ch, cfg)
            assert val.real > 0.0
            assert abs(val.imag) < 1e-13


def test_t5_positive_canonical_bethe_salpeter_residues(configs):
    for cfg in configs.values():
        sol = mod02.solve_single_parameter_set(cfg)
        for ch in ("0++", "2++", "0-+"):
            assert sol[ch]["Z_G_GeV2"] > 0.0
            assert sol[ch]["Im_Pi_at_pole"] < 1e-13


def test_t6_two_gluon_hierarchy_and_monte_carlo_stability(configs):
    for cfg in configs.values():
        sol = mod02.solve_single_parameter_set(cfg)
        m0 = sol["0++"]["M_GeV"]
        m2 = sol["2++"]["M_GeV"]
        mps = sol["0-+"]["M_GeV"]
        assert 1.50 <= m0 <= 1.90
        assert m0 < m2 < mps

    mc = mod02.monte_carlo_spectrum_uncertainty(configs["dudal_2011"], n_samples=60, seed=42)
    assert mc["n_converged"] >= 50
    assert mc["M_0++_std"] < 0.15


# ---------------------------------------------------------------------------
# Module 03 : Facteur de forme à 3 points et rayon de charge (T7–T9)
# ---------------------------------------------------------------------------

def test_t7_cayley_menger_landau_exclusion_including_q2_zero(configs):
    for cfg in configs.values():
        m_0pp = mod02.solve_single_parameter_set(cfg)["0++"]["M_GeV"]
        min_det = mod03.min_cayley_menger_over_branches(m_0pp, cfg)
        assert min_det > 1e-3


def test_t8_t9_form_factor_monotonicity_and_scalar_radius(configs):
    for cfg in configs.values():
        m_0pp = mod02.solve_single_parameter_set(cfg)["0++"]["M_GeV"]
        f0 = mod03.compute_form_factor_raw(0.0, m_0pp, cfg)
        f1 = mod03.compute_form_factor_raw(1.0, m_0pp, cfg)
        f3 = mod03.compute_form_factor_raw(3.0, m_0pp, cfg)
        assert abs(f0.imag) < 1e-13
        assert abs(f1.imag) < 1e-13
        assert f0.real > f1.real > f3.real > 0.0

        rad = mod03.extract_scalar_rms_radius(m_0pp, cfg)
        assert 0.30 <= rad["r_rms_fm"] <= 0.50


# ---------------------------------------------------------------------------
# Module 04 : Sunset à 2 boucles et secteur à 3 gluons (T10–T12)
# ---------------------------------------------------------------------------

def test_t10_t11_t12_sunset_symanzik_unitarity_and_3gluon_spectrum(configs):
    phi_sym = mod04.symanzik_quotient(1.0 / 3.0, 1.0 / 3.0, 9.0, 1.0, 1.0, 1.0)
    assert abs(phi_sym) < 1e-14

    cfg = configs["dudal_2011"]
    for s in (1.0, 5.0, 15.0):
        val = mod04.pi_sunset_krein_subtracted(s, cfg, epsrel=1e-7)
        assert abs(val.imag) < 1e-13

    m3 = mod04.estimate_3gluon_masses(cfg)
    assert m3["1-+"] > 2.5
    assert m3["1-+"] < m3["1--"] < m3["3--"]


# ---------------------------------------------------------------------------
# Module 05 : Limite de 't Hooft, SU(2) oddéron et convergence 1D/2D (T13–T15)
# ---------------------------------------------------------------------------

def test_t13_t14_t15_large_n_consistency_su2_odderon_and_quadratures(configs):
    cfg = configs["dudal_2011"]
    thooft = mod05.verify_thooft_scaling(cfg, n_list=(2, 3, 6))
    # Cohérence exacte entre Module 02 et Module 05 pour SU(3)
    assert thooft["diff_SU3_vs_mod02_GeV"] < 1e-14
    assert thooft["max_ratio_2pp_spread"] < 1e-12
    assert thooft["max_ratio_0mp_spread"] < 1e-12

    inv_su2 = mod05.sun_color_invariants(2)
    inv_su3 = mod05.sun_color_invariants(3)
    assert inv_su2["d_abc_sq"] == 0.0
    assert np.isclose(inv_su3["d_abc_sq"], 40.0 / 3.0, atol=1e-14)
    assert mod04.estimate_3gluon_masses({**cfg, "N_c": 2, "d_A": 3})["1--"] is None

    conv = mod05.audit_quadrature_convergence(cfg)
    assert conv["rel_err_1d_bubble"] < 1e-8
    assert conv["rel_err_2d_triangle"] < 1e-6
    assert conv["rel_err_2d_sunset"] < 1e-6
