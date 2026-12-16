"""Check of the orbital character of an active space (the active-space check of the paper; module name `gate`).

A converged CASSCF solution can keep the right number of electrons and orbitals and still have the wrong
orbitals: for Fe(CO)5-type molecules, diffuse Fe 5d/6d ("Rydberg") or Fe 4d orbitals can replace the CO pi*
acceptors. This module classifies every active orbital by its Mulliken character, with the ligand 2p weight split
into sigma (along the C-O axis) and pi (perpendicular to it), and compares the counts with a target composition
(a `SpaceSpec`).

Classification of one orbital (``_classify_full``): Rydberg- or 4d-dominant orbitals are caught first. An
occupied orbital (natural occupation >= 1) is a metal 3d orbital or a sigma donor, never a pi* acceptor; an
empty orbital is a pi* acceptor, a sigma* orbital, or an empty metal d orbital. The result passes when every
forbidden class is absent and every class with a minimum count reaches it.

Usage::

    res = validate_from_mo(mol, mo_active, SPACE_SPECS["10e12o"], occupations=natural_occupations)
    res.passed, res.composition, res.violations
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Orbital character classes
# ---------------------------------------------------------------------------
FE_3D = "Fe_3d"            # the 3d valence shell (a minor 4d/5d radial tail is fine if 3d dominates)
FE_4D = "Fe_4d"           # 3d' double-shell, DOMINANT -- valence for (12,14), contamination for (10,12)
FE_RYDBERG = "Fe_rydberg"  # 5d / 6d / 5p / 6p / 5s / 6s / 4f ... genuinely diffuse -- never wanted
FE_VAL_SP = "Fe_val_sp"    # Fe 4s / 4p -- valence, can co-occur in a sigma acceptor
LIG_PI = "lig_pi"          # C/O 2p PERPENDICULAR to the C-O axis -> the CO 1pi / 2pi* system (back-bond)
LIG_SIGMA = "lig_sigma"    # C/O 2s + 2p ALONG the C-O axis -> CO 5sigma donation / Fe-CO sigma bond
OTHER = "other"

# An orbital with natural occupation >= this is "occupied". Back-donation gives an OCCUPIED metal-d
# some pi mixing, but that does NOT make it a pi* ACCEPTOR -- acceptors are the (near) empty orbitals.
# Classifying with occupancy is what stops occupied back-bonding 3d from being mislabelled pi*.
OCC_OCCUPIED = 1.0

ALL_CLASSES = (FE_3D, FE_4D, FE_RYDBERG, FE_VAL_SP, LIG_PI, LIG_SIGMA, OTHER)


@dataclass
class SpaceSpec:
    """A target active-space composition, by orbital CHARACTER."""
    name: str
    nelecas: int
    ncas: int
    expected: dict                      # class -> target count (soft; reported)
    hard_min: dict = field(default_factory=dict)   # class -> minimum count (HARD; rate-defining)
    forbid: tuple = ()                  # classes whose count must be exactly 0 (HARD)
    # --- thresholds of the character classes (the values used in the paper) ---
    dom_frac: float = 0.30              # min population fraction for a class to be "dominant"
    pi_min: float = 0.10               # min perpendicular C/O-2p weight to call an orbital pi-bearing
    sigma_min: float = 0.12            # min along-axis ligand weight to call an orbital Fe-CO-sigma
    feval_min: float = 0.12            # min Fe-valence weight for a genuine metal-ligand interaction
    note: str = ""


# ---------------------------------------------------------------------------
# The active space of the paper: (10e,12o) = 5 Fe 3d + the Fe-CO sigma/sigma* pair + 5 CO 2pi*.
# ---------------------------------------------------------------------------
SPACE_SPECS: dict[str, SpaceSpec] = {
    "10e12o": SpaceSpec(
        name="10e12o", nelecas=10, ncas=12,
        expected={FE_3D: 5, LIG_SIGMA: 2, LIG_PI: 5},
        hard_min={LIG_PI: 4, LIG_SIGMA: 1},   # >= 4 pi* acceptors (1 may mix into Fe 3d); >= 1 sigma orbital
        forbid=(FE_RYDBERG, FE_4D),
        note="5 Fe 3d + Fe-CO sigma/sigma* pair + 5 CO 2pi*; 10 electrons = d8 + sigma^2.",
    ),
}


@dataclass
class GateResult:
    passed: bool
    spec_name: str
    composition: dict           # class -> count actually found
    per_orbital: list           # list of {idx, dominant, weights}
    violations: list            # human-readable hard-gate failures
    notes: list                 # secondary observations (Rydberg AOs present, soft-count misses)
    path: str                   # "full" (Mulliken populations with the sigma/pi split)

    def to_summary(self) -> dict:
        return {
            "passed": self.passed,
            "spec_name": self.spec_name,
            "path": self.path,
            "composition": self.composition,
            "violations": self.violations,
            "notes": self.notes,
            "per_orbital": self.per_orbital,
        }


# ===========================================================================
# AO label -> character group
# ===========================================================================
def ao_group(label: str) -> str:
    """Map a PySCF AO label ('0 Fe 3dxz', '3 C 2px', '0 Fe 5px') to a character group.

    By element and shell only: all C/O 2p map to LIG_PI here, and validate_from_mo splits
    the 2p weight into sigma and pi along the C-O axis. 2s maps to LIG_SIGMA.
    """
    p = label.split()
    if len(p) < 3:
        return OTHER
    elem, sh = p[1], p[2]
    n = sh[0]
    l = sh[1] if len(sh) > 1 else ""
    if elem == "Fe":
        if sh.startswith("3d"):
            return FE_3D
        if sh.startswith("4d"):
            return FE_4D
        try:
            nn = int(n)
        except ValueError:
            return OTHER
        if l == "d":                       # 5d, 6d
            return FE_RYDBERG
        if l == "p" and nn >= 5:            # 5p, 6p
            return FE_RYDBERG
        if l == "s" and nn >= 5:            # 5s, 6s
            return FE_RYDBERG
        if l == "f":
            return FE_RYDBERG
        if (l == "s" and nn == 4) or (l == "p" and nn == 4):   # 4s / 4p valence
            return FE_VAL_SP
        return OTHER
    if elem in ("C", "O"):
        if sh.startswith("2p"):
            return LIG_PI                  # split into sigma/pi by validate_from_mo
        if sh.startswith("2s"):
            return LIG_SIGMA
        return OTHER
    return OTHER


# ===========================================================================
# Generic spec check on a {class: count} composition
# ===========================================================================
def _check(composition: dict, per_orbital: list, spec: SpaceSpec, path: str,
           extra_notes: list | None = None) -> GateResult:
    violations: list[str] = []
    notes: list[str] = list(extra_notes or [])

    for cls in spec.forbid:
        n = composition.get(cls, 0)
        if n > 0:
            violations.append(f"FORBIDDEN class {cls!r} present ({n} orbital(s)) -- "
                              f"{'Rydberg contamination' if cls == FE_RYDBERG else 'unexpected double shell'}.")
    for cls, lo in spec.hard_min.items():
        n = composition.get(cls, 0)
        if n < lo:
            violations.append(f"class {cls!r} count {n} < hard minimum {lo} "
                              f"(target {spec.expected.get(cls, '?')}).")
    for cls, target in spec.expected.items():
        n = composition.get(cls, 0)
        if n != target and cls not in spec.hard_min:
            notes.append(f"soft: {cls!r} count {n} != target {target}.")
        elif n != target:
            notes.append(f"soft: {cls!r} count {n} != target {target} (above hard min, ok).")

    return GateResult(
        passed=(len(violations) == 0),
        spec_name=spec.name,
        composition=composition,
        per_orbital=per_orbital,
        violations=violations,
        notes=notes,
        path=path,
    )


# ===========================================================================
# Full path -- Mulliken populations + geometry-aware sigma/pi split (numpy + PySCF mol)
# ===========================================================================
def _co_axes(mol):
    """Per-carbon unit vector along its C->O bond (nearest O). Returns {c_atom_idx: unit_vec}."""
    import numpy as np
    coords = mol.atom_coords()                      # Bohr
    syms = [mol.atom_symbol(i) for i in range(mol.natm)]
    o_idx = [i for i, s in enumerate(syms) if s == "O"]
    axes = {}
    for i, s in enumerate(syms):
        if s != "C":
            continue
        if not o_idx:
            continue
        j = min(o_idx, key=lambda o: np.linalg.norm(coords[o] - coords[i]))
        v = coords[j] - coords[i]
        nv = np.linalg.norm(v)
        if nv > 1e-8:
            axes[i] = v / nv
    return axes


def _orbital_weights_full(mol, c_vec, S, ao_meta, co_axes):
    """Mulliken-population character of one MO, with ligand 2p split into sigma/pi by C-O axis.

    ao_meta[i] = (atom_idx, element, shell_str, p_comp) where p_comp in {'x','y','z'} for p AOs.
    Returns a {class: weight} dict (weights ~ sum to 1).
    """
    import numpy as np
    Sc = S @ c_vec
    pop = c_vec * Sc                                 # Mulliken pop per AO (sums ~1)

    w = {c: 0.0 for c in ALL_CLASSES}
    # accumulate ligand p coefficients per (atom) to project onto the C-O axis
    lig_p_coeff: dict[int, dict] = {}                # atom -> {'x':c,'y':c,'z':c, 'pop':total_p_pop}

    for i, (atom, elem, sh, comp) in enumerate(ao_meta):
        g = ao_group(f"{atom} {elem} {sh}")
        if elem in ("C", "O") and sh.startswith("2p"):
            d = lig_p_coeff.setdefault(atom, {"x": 0.0, "y": 0.0, "z": 0.0, "pop": 0.0, "elem": elem})
            if comp in ("x", "y", "z"):
                d[comp] += c_vec[i]
            d["pop"] += pop[i]
        else:
            w[g] += pop[i]

    # split each ligand's 2p Mulliken weight into along-axis (sigma) vs perpendicular (pi)
    for atom, d in lig_p_coeff.items():
        elem = d["elem"]
        # Only carbon atoms carry a C->O axis. Oxygen 2p weight therefore counts as pi
        # (frac_sigma = 0 below); this is the rule used for every label of the paper.
        axis = co_axes.get(atom)
        cv = np.array([d["x"], d["y"], d["z"]])
        tot = float(cv @ cv)
        if tot < 1e-12:
            continue
        if axis is not None:
            along = float(cv @ axis) ** 2
            frac_sigma = min(1.0, max(0.0, along / tot))
        else:
            frac_sigma = 0.0                          # no axis (oxygen) -> 2p counts as pi
        w[LIG_SIGMA] += d["pop"] * frac_sigma
        w[LIG_PI] += d["pop"] * (1.0 - frac_sigma)

    tot = sum(w.values()) or 1.0
    return {c: v / tot for c, v in w.items()}


def _classify_full(weights: dict, spec: SpaceSpec, occ=None) -> str:
    """Occupancy-aware decision tree -> single class.

    Rydberg/double-shell contamination is caught first (independent of occupancy). Then:
      * OCCUPIED orbitals are metal-d (FE_3D, even with back-donation pi mixing) or sigma donation
        (LIG_SIGMA) -- never pi* acceptors;
      * VIRTUAL orbitals are where pi* back-bonding (LIG_PI), sigma* (LIG_SIGMA), or the empty metal-d
        (FE_3D, e.g. dz2) live.
    This split is what stops an occupied back-bonding 3d from being mislabelled pi*."""
    fe3d = weights.get(FE_3D, 0.0)
    fe4d = weights.get(FE_4D, 0.0)
    feryd = weights.get(FE_RYDBERG, 0.0)
    feval = fe3d + fe4d + weights.get(FE_VAL_SP, 0.0)
    pi = weights.get(LIG_PI, 0.0)
    sig = weights.get(LIG_SIGMA, 0.0)
    occupied = occ is not None and occ >= OCC_OCCUPIED

    if feryd >= spec.dom_frac and feryd >= max(fe3d, fe4d, pi, sig):
        return FE_RYDBERG
    if fe4d >= spec.dom_frac and fe4d > fe3d and fe4d >= max(pi, sig):
        return FE_4D
    if occupied:
        if sig >= spec.sigma_min and sig > fe3d:           # occupied CO-5sigma donation (little/no Fe)
            return LIG_SIGMA
        if fe3d >= spec.feval_min:                         # occupied metal 3d (+/- back-donation pi)
            return FE_3D
        if sig >= spec.sigma_min:
            return LIG_SIGMA
        if pi >= spec.pi_min:                              # occupied ligand pi (CO 1pi bonding) -- anomaly
            return LIG_PI
        return OTHER
    # virtual orbitals
    if pi >= spec.pi_min and fe3d >= spec.feval_min:        # Fe->CO pi* back-bond acceptor
        return LIG_PI
    if sig >= spec.sigma_min and feval >= spec.feval_min:   # sigma* antibond
        return LIG_SIGMA
    if fe3d >= max(fe4d, feryd, pi, sig):                   # empty metal d (e.g. dz2)
        return FE_3D
    if pi >= spec.pi_min:                                   # pure-ligand pi* acceptor
        return LIG_PI
    if sig >= spec.sigma_min:
        return LIG_SIGMA
    return OTHER


def validate_from_mo(mol, mo_act, spec: SpaceSpec, occupations=None) -> GateResult:
    """Check the character of an active space. `mo_act` = (nao, ncas) active MO coefficients. `occupations` = per-orbital
    natural occupations (same order as mo_act columns); when given, classification is occupancy-aware
    (occupied back-bonding 3d -> FE_3D, not pi*)."""
    S = mol.intor_symmetric("int1e_ovlp")
    co_axes = _co_axes(mol)

    # parse AO metadata once
    ao_meta = []
    for lab in mol.ao_labels():
        p = lab.split()
        atom = int(p[0]); elem = p[1]; sh = p[2]
        comp = ""
        if sh.startswith(("2p", "3p", "4p")) and len(sh) >= 3:
            comp = sh[2]                                    # 'x'|'y'|'z'
        ao_meta.append((atom, elem, sh, comp))

    composition = {c: 0 for c in ALL_CLASSES}
    per_orbital = []
    for k in range(mo_act.shape[1]):
        wk = _orbital_weights_full(mol, mo_act[:, k], S, ao_meta, co_axes)
        ok = None if occupations is None else float(occupations[k])
        cls = _classify_full(wk, spec, occ=ok)
        composition[cls] = composition.get(cls, 0) + 1
        rec = {"idx": k, "assigned": cls,
               "weights": {c: round(v, 3) for c, v in wk.items() if v > 0.005}}
        if ok is not None:
            rec["occ"] = round(ok, 3)
        per_orbital.append(rec)
    return _check(composition, per_orbital, spec, path="full")


# ---------------------------------------------------------------------------
def format_report(res: GateResult) -> str:
    lines = [f"[gate] spec={res.spec_name} path={res.path} -> "
             f"{'PASS' if res.passed else 'FAIL'}"]
    comp = ", ".join(f"{c}={n}" for c, n in res.composition.items() if n)
    lines.append(f"[gate] composition: {comp}")
    for v in res.violations:
        lines.append(f"[gate]  VIOLATION: {v}")
    for n in res.notes:
        lines.append(f"[gate]  note: {n}")
    return "\n".join(lines)
