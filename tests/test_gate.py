"""Tests of the orbital-character classification that need no PySCF. The full check on real orbitals runs in
test_regression_pyscf.py."""
from spin_crossing_mlp import gate

SPEC = gate.SPACE_SPECS["10e12o"]


def _w(**kw):
    w = {c: 0.0 for c in gate.ALL_CLASSES}
    w.update(kw)
    return w


def test_ao_labels_map_to_character_groups():
    assert gate.ao_group("0 Fe 3dxz") == gate.FE_3D
    assert gate.ao_group("0 Fe 4dz^2") == gate.FE_4D
    assert gate.ao_group("0 Fe 5px") == gate.FE_RYDBERG
    assert gate.ao_group("0 Fe 5d-2") == gate.FE_RYDBERG
    assert gate.ao_group("0 Fe 4s") == gate.FE_VAL_SP
    assert gate.ao_group("3 C 2px") == gate.LIG_PI
    assert gate.ao_group("4 O 2s") == gate.LIG_SIGMA
    assert gate.ao_group("4 O 1s") == gate.OTHER


def test_occupied_back_bonding_d_orbital_is_metal_d_not_pi_star():
    w = _w(Fe_3d=0.6, lig_pi=0.35)
    assert gate._classify_full(w, SPEC, occ=1.9) == gate.FE_3D
    assert gate._classify_full(w, SPEC, occ=0.1) == gate.LIG_PI


def test_rydberg_and_4d_dominant_orbitals_are_caught_first():
    assert gate._classify_full(_w(Fe_rydberg=0.5, Fe_3d=0.2), SPEC, occ=0.0) == gate.FE_RYDBERG
    assert gate._classify_full(_w(Fe_4d=0.5, Fe_3d=0.2), SPEC, occ=1.9) == gate.FE_4D


def test_empty_orbitals():
    assert gate._classify_full(_w(lig_sigma=0.4, Fe_3d=0.3), SPEC, occ=0.05) == gate.LIG_SIGMA     # sigma*
    assert gate._classify_full(_w(Fe_3d=0.8, lig_sigma=0.05), SPEC, occ=0.05) == gate.FE_3D       # empty dz2
    assert gate._classify_full(_w(lig_pi=0.9), SPEC, occ=0.05) == gate.LIG_PI                      # ligand pi*


def test_composition_check():
    ok = {gate.FE_3D: 5, gate.LIG_SIGMA: 2, gate.LIG_PI: 5}
    assert gate._check(ok, [], SPEC, "full").passed
    few_pi = {gate.FE_3D: 6, gate.LIG_SIGMA: 3, gate.LIG_PI: 3}
    res = gate._check(few_pi, [], SPEC, "full")
    assert not res.passed and any("lig_pi" in v for v in res.violations)
    rydberg = {gate.FE_3D: 5, gate.LIG_SIGMA: 1, gate.LIG_PI: 5, gate.FE_RYDBERG: 1}
    res = gate._check(rydberg, [], SPEC, "full")
    assert not res.passed and any("FORBIDDEN" in v for v in res.violations)
    assert "PASS" in gate.format_report(gate._check(ok, [], SPEC, "full"))
