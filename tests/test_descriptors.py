import json
import os

import numpy as np
import pytest

from spin_crossing_mlp import descriptors

HERE = os.path.dirname(os.path.abspath(__file__))


def _reference_geometry():
    with open(os.path.join(HERE, "data", "reference_labels.json")) as fh:
        lab = json.load(fh)["labels"][0]
    return lab["symbols"], np.asarray(lab["coords_ang"], dtype=float)


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def test_55_distances_sorted_within_groups_and_complete():
    sym, pos = _reference_geometry()
    v, pairs = descriptors.sorted_distances(sym, pos, return_pairs=True)
    assert v.shape == (55,)
    assert len({tuple(sorted(p)) for p in pairs}) == 55
    all_d = np.sort([np.linalg.norm(pos[i] - pos[j]) for i in range(11) for j in range(i + 1, 11)])
    assert np.allclose(np.sort(v), all_d)


def test_descriptor_is_invariant_to_rotation_translation_and_spectator_order():
    sym, pos = _reference_geometry()
    v0 = descriptors.sorted_distances(sym, pos)
    moved = pos @ _rotation(3).T + np.array([1.0, -2.0, 0.5])
    assert np.allclose(descriptors.sorted_distances(sym, moved), v0)
    fe, cl, ol, cnl, onl = descriptors.roles(sym, pos)
    order = [fe, cl, ol] + [a for c, o in zip(cnl[::-1], onl[::-1]) for a in (c, o)]
    assert np.allclose(descriptors.sorted_distances([sym[i] for i in order], pos[order]), v0)


def test_leaving_distance_is_the_longest_fe_c_distance():
    sym, pos = _reference_geometry()
    fe_c = [np.linalg.norm(pos[i] - pos[0]) for i, s in enumerate(sym) if s == "C"]
    assert np.isclose(descriptors.leaving_distance(sym, pos), max(fe_c))


def test_mahalanobis_distance_grows_away_from_the_training_data():
    sym, pos = _reference_geometry()
    rng = np.random.default_rng(7)
    train = [(sym, pos + rng.normal(scale=0.02, size=pos.shape)) for _ in range(80)]
    fit = descriptors.fit_training_distribution(train)
    assert fit["n"] == 80 and fit["sigma"].shape == (55, 55)
    assert np.allclose(fit["sigma"], fit["sigma"].T)
    assert np.min(np.linalg.eigvalsh(fit["sigma"])) >= 0.1 - 1e-12
    d_train = [descriptors.mahalanobis_distance(s, p, fit) for s, p in train]
    far = pos.copy()
    far[5] = pos[0] + 1.3 * (pos[5] - pos[0])          # stretch one Fe-C bond by 30 %
    far[6] = far[5] + (pos[6] - pos[5])
    d_far = descriptors.mahalanobis_distance(sym, far, fit)
    assert d_far > 5.0 * max(d_train)
    with pytest.raises(ValueError):
        descriptors.fit_training_distribution(train[:1])
