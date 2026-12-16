"""Distance of a geometry from training data: 55 sorted interatomic distances and the Mahalanobis distance D_M.

For an Fe(CO)5-type geometry (1 Fe, 5 C, 5 O; 11 atoms, 55 atom pairs) the descriptor is the vector of the 55
interatomic distances, sorted within groups of atom pairs. The groups use the roles of the atoms: the leaving
carbon (the C atom of the incoming CO in the paper) is the carbon farthest from Fe, the leaving oxygen is the oxygen nearest to it, and the other four C and
four O are the spectator ligands. Sorting within groups makes the vector independent of the numbering of
equivalent atoms.

D_M: with z_k = (d_k - mu_k) / s_k, where mu_k and s_k (s_k >= 1e-3 Angstrom) are the mean and the
standard deviation of distance k over the training geometries,

    D_M = sqrt(z^T Sigma^-1 z),     Sigma = 0.9 cov(z) + 0.1 I.
"""
from __future__ import annotations

import numpy as np


def roles(symbols, positions, leaving_carbon=None):
    """Indices (fe, leaving C, leaving O, other C list, other O list)."""
    sym = list(symbols)
    P = np.asarray(positions, dtype=float)
    fe = sym.index("Fe")
    cs = [i for i, s in enumerate(sym) if s == "C"]
    os_ = [i for i, s in enumerate(sym) if s == "O"]
    cl = leaving_carbon
    if cl is None:
        cl = max(cs, key=lambda c: np.linalg.norm(P[c] - P[fe]))
    ol = min(os_, key=lambda o: np.linalg.norm(P[o] - P[cl]))
    cnl = [c for c in cs if c != cl]
    onl = [o for o in os_ if o != ol]
    return fe, cl, ol, cnl, onl


def leaving_distance(symbols, positions):
    """r: the distance (Angstrom) from Fe to the carbon farthest from it."""
    P = np.asarray(positions, dtype=float)
    fe, cl, _ol, _cnl, _onl = roles(symbols, P)
    return float(np.linalg.norm(P[cl] - P[fe]))


def sorted_distances(symbols, positions, leaving_carbon=None, return_pairs=False):
    """The 55 interatomic distances (Angstrom), sorted within the 12 groups of atom pairs.

    Group order: Fe-C(other), Fe-C(leaving), Fe-O(other), Fe-O(leaving), C(other)-C(other),
    C(leaving)-C(other), C(other)-O(other), C(leaving)-O(other), C(other)-O(leaving), C(leaving)-O(leaving),
    O(other)-O(other), O(leaving)-O(other).
    """
    P = np.asarray(positions, dtype=float)
    fe, cl, ol, cnl, onl = roles(symbols, P, leaving_carbon)
    if len(cnl) != 4 or len(onl) != 4:
        raise ValueError("the descriptor needs 1 Fe, 5 C and 5 O atoms")
    comps = []

    def grp(pairlist):
        comps.extend(sorted((float(np.linalg.norm(P[i] - P[j])), (i, j)) for (i, j) in pairlist))

    grp([(fe, c) for c in cnl])
    grp([(fe, cl)])
    grp([(fe, o) for o in onl])
    grp([(fe, ol)])
    grp([(cnl[a], cnl[b]) for a in range(4) for b in range(a + 1, 4)])
    grp([(cl, c) for c in cnl])
    grp([(c, o) for c in cnl for o in onl])
    grp([(cl, o) for o in onl])
    grp([(c, ol) for c in cnl])
    grp([(cl, ol)])
    grp([(onl[a], onl[b]) for a in range(4) for b in range(a + 1, 4)])
    grp([(ol, o) for o in onl])
    values = np.array([v for v, _ in comps])
    if return_pairs:
        return values, [p for _, p in comps]
    return values


def fit_training_distribution(geometries, shrinkage=0.10, sd_floor=1e-3):
    """Fit mu, s and Sigma on training geometries.

    geometries: iterable of (symbols, positions). Returns a dict with "mu", "sd", "sigma" (55 x 55) and "n".
    """
    F = np.array([sorted_distances(sym, pos) for sym, pos in geometries])
    if F.ndim != 2 or F.shape[0] < 2:
        raise ValueError("at least two training geometries are needed")
    mu = F.mean(axis=0)
    sd = np.maximum(F.std(axis=0), sd_floor)
    Z = (F - mu) / sd
    C = np.nan_to_num(np.cov(Z, rowvar=False), nan=0.0)
    sigma = (1.0 - shrinkage) * C + shrinkage * np.eye(C.shape[0])
    return {"mu": mu, "sd": sd, "sigma": sigma, "n": int(F.shape[0]), "shrinkage": float(shrinkage)}


def mahalanobis_distance(symbols, positions, fit):
    """D_M of one geometry from the training distribution returned by fit_training_distribution."""
    z = (sorted_distances(symbols, positions) - fit["mu"]) / fit["sd"]
    return float(np.sqrt(max(float(z @ np.linalg.solve(fit["sigma"], z)), 0.0)))
