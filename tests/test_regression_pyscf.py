"""Regression tests against two tPBE labels of the paper (tests/data/reference_labels.json).

These tests run PySCF and PySCF-forge on Fe(CO)5 in def2-SVP. The two start tests take a few minutes each; the
tPBE label test takes about 15 minutes on 8 cores. Run with:  pytest --run-slow
The reference values were computed with 8 threads; other thread counts change the last digits only, so the
tolerances are 1e-6 Hartree for energies.
"""
import json
import os

import numpy as np
import pytest

pytestmark = pytest.mark.slow

HERE = os.path.dirname(os.path.abspath(__file__))


def _labels():
    with open(os.path.join(HERE, "data", "reference_labels.json")) as fh:
        return {lab["name"]: lab for lab in json.load(fh)["labels"]}


@pytest.fixture(scope="module")
def singlet_start():
    from spin_crossing_mlp.active_space import own_geometry_start
    lab = _labels()["singlet_example"]
    mol, mo, info = own_geometry_start(lab["symbols"], lab["coords_ang"], lab["spin"], label="singlet")
    return lab, mol, mo, info


@pytest.mark.parametrize("name", ["singlet_example", "triplet_example"])
def test_own_geometry_start_reproduces_the_paper(name, singlet_start):
    from spin_crossing_mlp.active_space import own_geometry_start
    lab = _labels()[name]
    if name == "singlet_example":
        _lab, _mol, _mo, info = singlet_start
    else:
        _mol, _mo, info = own_geometry_start(lab["symbols"], lab["coords_ang"], lab["spin"], label=name)
    ref = lab["start"]
    assert info["scf_path"] == ref["scf_path"]
    assert info["scf_e_tot_ha"] == pytest.approx(ref["scf_e_tot_ha"], abs=1e-7)
    assert info["avas_ncas"] == ref["avas_ncas"] and info["avas_nelec"] == ref["avas_nelec"]
    assert info["avas_ncore"] == ref["avas_ncore"]
    assert info["reacting_carbon_index"] == ref["reacting_carbon_index"]
    assert info["selected_gi"] == ref["selected_gi"]
    assert info["selected_by_tag"] == ref["selected_by_tag"]


def test_triplet_electron_count_rule_includes_six_occupied_orbitals():
    from spin_crossing_mlp.active_space import own_geometry_start
    lab = _labels()["triplet_example"]
    _mol, _mo, info = own_geometry_start(lab["symbols"], lab["coords_ang"], lab["spin"], rule="electron_count",
                                         label="triplet_electron_count")
    tags = info["selected_by_tag"]
    assert len(info["selected_gi"]) == 12
    assert len(tags["somo"]) == 2 and len(tags["sigma"]) == 1 and len(tags["occ_3d"]) == 3
    assert tags["dz2"] == []


def test_tpbe_singlet_label_reproduces_the_paper(singlet_start):
    from spin_crossing_mlp.tpbe import is_usable, tpbe_state
    lab, mol, mo, _info = singlet_start
    ref = lab["label"]
    res = tpbe_state(mol, mo, label="singlet")
    assert res["converged"] and res["n_attempts"] == ref["n_attempts"]
    assert res["e_cas_ha"] == pytest.approx(ref["e_cas_ha"], abs=1e-6)
    assert res["e_tpbe_ha"] == pytest.approx(ref["e_tpbe_ha"], abs=1e-6)
    assert res["ss"] == pytest.approx(ref["ss"], abs=1e-6)
    assert res["gate_passed"] == ref["gate_passed"]
    assert dict(res["gate"].composition) == ref["composition"]
    assert float(np.linalg.norm(res["gradient"])) == pytest.approx(ref["gradient_norm_ha_bohr"], rel=1e-5)
    assert is_usable(res)
