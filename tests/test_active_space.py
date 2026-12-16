"""The 12-orbital choice on made-up candidate rows (no PySCF). The choice on real orbitals is tested in
test_regression_pyscf.py."""
import pytest

from spin_crossing_mlp.active_space import TAGS, select_by_character


def _row(gi, occ, fe3d=0.0, pi=0.0, sig=0.0, ryd=0.0, rsig=0.0, somo=0.0):
    return {"gi": gi, "occ": occ, "somo": somo, "fe3d": fe3d, "pi": pi, "sig": sig, "ryd": ryd,
            "feval": fe3d, "rsig": rsig, "backbond": fe3d * pi}


def _rows(triplet):
    rows = []
    gi = 0
    for k in range(5):                                   # occupied Fe 3d; in the triplet two are singly occupied
        rows.append(_row(gi, True, fe3d=0.9 - 0.01 * k, somo=0.9 if (triplet and k < 2) else 0.0))
        gi += 1
    rows.append(_row(gi, True, fe3d=0.3, sig=0.5, rsig=0.6))     # occupied sigma donation
    gi += 1
    rows.append(_row(gi, True, fe3d=0.1, pi=0.8))                 # occupied CO pi: never chosen
    gi += 1
    rows.append(_row(gi, False, fe3d=0.8))                         # empty dz2
    gi += 1
    rows.append(_row(gi, False, fe3d=0.3, sig=0.5, rsig=0.5))      # sigma*
    gi += 1
    for k in range(6):                                              # CO pi*, the sixth is the weakest
        rows.append(_row(gi, False, fe3d=0.2 - 0.02 * k, pi=0.7))
        gi += 1
    rows.append(_row(gi, False, fe3d=0.1, ryd=0.6))                 # Rydberg: rejected
    return rows


def _n_occupied(chosen):
    return sum(1 for t in TAGS for r in chosen[t] if r["occ"])


def _n_total(chosen):
    return sum(len(chosen[t]) for t in TAGS)


def test_singlet_both_rules_pick_the_same_12_orbitals():
    a = select_by_character(_rows(False), rule="paper")
    b = select_by_character(_rows(False), rule="electron_count")
    assert {t: [r["gi"] for r in a[t]] for t in TAGS} == {t: [r["gi"] for r in b[t]] for t in TAGS}
    assert _n_total(a) == 12 and _n_occupied(a) == 5
    assert [r["gi"] for r in a["sigma"]] == [5] and [r["gi"] for r in a["dz2"]] == [7]


def test_triplet_paper_rule_takes_five_occupied_orbitals():
    chosen = select_by_character(_rows(True), rule="paper")
    assert _n_total(chosen) == 12
    assert len(chosen["somo"]) == 2 and len(chosen["occ_3d"]) == 2
    assert _n_occupied(chosen) == 5                     # one occupied Fe 3d is left out (as in the paper)


def test_triplet_electron_count_rule_takes_six_occupied_orbitals():
    chosen = select_by_character(_rows(True), rule="electron_count")
    assert _n_total(chosen) == 12
    assert len(chosen["somo"]) == 2 and len(chosen["occ_3d"]) == 3 and chosen["dz2"] == []
    assert _n_occupied(chosen) == 6


def test_rydberg_candidates_are_never_chosen():
    for rule in ("paper", "electron_count"):
        chosen = select_by_character(_rows(True), rule=rule)
        assert all(r["ryd"] == 0.0 for t in TAGS for r in chosen[t])
    with pytest.raises(ValueError):
        select_by_character(_rows(False), rule="other")
