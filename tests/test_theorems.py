"""
Suite de tests unitaires pytest vérifiant les 15 théorèmes (T1-T15)
des modules 01 à 05 du dépôt krein-rgz-glueball-spectrum.
"""

import importlib.util
from pathlib import Path
import numpy as np
import pytest


ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_module(filename, module_name):
    spec = importlib.util.spec_from_file_location(module_name, ROOT_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod01 = _load_module("01_rgz_propagator.py", "mod01")
mod02 = _load_module("02_tensor_bubbles_2pt.py", "mod02")
mod03 = _load_module("03_triangle_formfactor_3pt.py", "mod03")
mod04 = _load_module("04_sunset_3gluon_2loop.py", "mod04")
mod05 = _load_module("05_uncertainty_and_largeN.py", "mod05")


@pytest.fixture(scope="module")
def ref_cfg():
    configs = mod01.load_all_configs(str(ROOT_DIR / "config_lattice_su3.json"))
    return configs["dudal_2011"]


# ---------------------------------------------------------------------------
# Module 01 : Théorèmes T1, T2, T3
# ---------------------------------------------------------------------------

def test_t1_propagator_reality_and_positivity(ref_cfg):
    k2_grid = np.linspace(0.0, 25.0, 101)
    poles, residues = mod01.get_rgz_spectral_poles(ref_cfg)
    d_krein = mod01.evaluate_propagator_krein(k2_grid, poles, residues)
    d_direct = mod01.evaluate_propagator_direct(k2_grid, ref_cfg)

    assert np.max(np.abs(d_krein.imag)) < 1e-14
    assert np.max(np.abs(d_krein.real - d_direct)) < 1e-13
    assert np.all(d_krein.real > 0.0)


def test_t2_kallen_lehmann_spectral_function_vanishes(ref_cfg):
    weight = mod01.integrated_spectral_weight(ref_cfg, mu2_max=50.0, n_pts=2001)
    assert abs(weight) < 1e-14


def test_t3_pontryagin_j_self_adjointness(ref_cfg):
    is_j_sa, is_sym, eigvals = mod01.verify_pontryagin_krein(ref_cfg)
    assert is_j_sa is True
    assert is_sym is True
    assert len(eigvals) == 2


# ---------------------------------------------------------------------------
# Module 02 : Théorèmes T4, T5, T6
# ---------------------------------------------------------------------------

def test_t4_two_point_imaginary_cancellation(ref_cfg):
    for s in (0.5, 3.0, 10.0):
        for ch in ("0++", "2++", "0-+"):
            val = mod02.pi_tensor_1loop_krein(s, ch, ref_cfg)
            assert abs(val.imag) < 1e-13


def test_t5_t6_bethe_salpeter_spectrum_and_positive_residues(ref_cfg):
    sol = mod02.solve_single_parameter_set(ref_cfg)
    for ch in ("0++", "2++", "0-+"):
        assert sol[ch]["Z_G"] > 0.0
    assert sol["0++"]["M_GeV"] < sol["2++"]["M_GeV"] < sol["0-+"]["M_GeV"]
    assert 1.50 <= sol["0++"]["M_GeV"] <= 1.90


# ---------------------------------------------------------------------------
# Module 03 : Théorèmes T7, T8, T9
# ---------------------------------------------------------------------------

def test_t7_cayley_menger_no_real_anomalous_cut(ref_cfg):
    m_g = 1.71
    m_crit, min_dist = mod03.verify_cayley_menger_exclusion(m_g, ref_cfg, n_pts=1001)
    assert m_g > m_crit
    for branch, (dist, _t_val) in min_dist.items():
        assert dist > 1e-3, f"Singularité proche de l'axe réel sur {branch}"


def test_t8_t9_form_factor_spacelike_and_rms_radius(ref_cfg):
    m_g = 1.71
    f0 = mod03.compute_form_factor_raw(0.0, m_g, ref_cfg, epsrel=1e-7)
    f1 = mod03.compute_form_factor_raw(1.0, m_g, ref_cfg, epsrel=1e-7)
    assert abs(f0.imag) < 1e-13
    assert abs(f1.imag) < 1e-13
    assert 0.0 < f1.real < f0.real

    r_sq, r_fm = mod03.extract_rms_radius_fm(m_g, ref_cfg, epsrel=1e-7)
    assert r_sq > 0.0
    assert 0.30 <= r_fm <= 0.50


# ---------------------------------------------------------------------------
# Module 04 : Théorèmes T10, T11, T12
# ---------------------------------------------------------------------------

def test_t10_t11_t12_sunset_2loop_and_three_gluon_states(ref_cfg):
    phi_sym = mod04.symanzik_quotient(1.0 / 3.0, 1.0 / 3.0, 9.0, 1.0, 1.0, 1.0)
    assert abs(phi_sym) < 1e-14

    val = mod04.pi_sunset_krein_subtracted(5.0, ref_cfg, epsrel=1e-6)
    assert abs(val.imag) < 1e-13

    m3 = mod04.estimate_3gluon_masses(ref_cfg)
    assert m3["1-+"] > 2.5
    assert m3["1--"] > m3["1-+"]
    assert m3["3--"] > m3["1--"]


# ---------------------------------------------------------------------------
# Module 05 : Théorèmes T13, T14, T15
# ---------------------------------------------------------------------------

def test_t13_t14_sun_scaling_and_su2_odderon_selection(ref_cfg):
    su2 = mod05.solve_sun_spectrum(2, ref_cfg)
    su3 = mod05.solve_sun_spectrum(3, ref_cfg)
    su6 = mod05.solve_sun_spectrum(6, ref_cfg)

    assert abs(su2["ratio_2++/0++"] - su3["ratio_2++/0++"]) < 1e-12
    assert abs(su6["ratio_2++/0++"] - su3["ratio_2++/0++"]) < 1e-12
    assert su2["d_abc_sq"] == 0.0
    assert su2["odderon_exists"] is False
    assert su3["odderon_exists"] is True


def test_t15_quadrature_convergence(ref_cfg):
    conv = mod05.verify_quadrature_convergence(ref_cfg)
    assert conv["max_rel_diff_1d"] < 1e-8
    assert conv["rel_diff_2d"] < 1e-6
    assert conv["imag_residual_2d"] < 1e-14
