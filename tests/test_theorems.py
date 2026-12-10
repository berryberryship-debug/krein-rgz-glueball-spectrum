"""Tests unitaires vérifiant les propriétés fondamentales des théorèmes T1-T14."""

import importlib
import numpy as np

mod01 = importlib.import_module("01_rgz_propagator")
mod03 = importlib.import_module("03_triangle_formfactor_3pt")
mod05 = importlib.import_module("05_uncertainty_and_largeN")


def test_t1_t2_t3_krein_propagator():
    cfg = mod01.DEFAULT_LATTICE_CONFIGS["dudal_2011"]
    poles, residues = mod01.get_rgz_spectral_poles(cfg)
    k2 = np.linspace(0.0, 25.0, 50)
    d_krein = mod01.evaluate_propagator_krein(k2, poles, residues)
    d_direct = mod01.evaluate_propagator_direct(k2, cfg)

    assert np.max(np.abs(d_krein.imag)) < 1e-15
    assert np.max(np.abs(d_krein.real - d_direct)) < 1e-14
    assert mod01.spectral_function_lehmann(2.5, cfg) == 0.0

    is_j_sa, is_symm, _ = mod01.verify_pontryagin_krein(cfg)
    assert is_j_sa and is_symm


def test_t7_cayley_menger_no_real_anomalous_cut():
    cfg = mod03.DEFAULT_LATTICE_CONFIGS["dudal_2011"]
    m_crit, min_dist = mod03.verify_cayley_menger_exclusion(1.71, cfg)
    assert 1.71 > m_crit
    for _, (d_min, _) in min_dist.items():
        assert d_min > 1e-3


def test_t14_odderon_vanishes_in_su2():
    inv_su2 = mod05.casimir_and_odderon_invariants(2)
    inv_su3 = mod05.casimir_and_odderon_invariants(3)
    assert inv_su2["d_abc_sq"] == 0.0
    assert np.isclose(inv_su3["d_abc_sq"], 40.0 / 3.0)
