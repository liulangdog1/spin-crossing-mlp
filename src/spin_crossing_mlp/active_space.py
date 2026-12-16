"""The (10e,12o) start orbitals of one geometry ("own-geometry start").

Recipe (the start of every own-geometry label in the paper):

1. RHF (singlet) or ROHF (triplet) in def2-SVP, with a fixed sequence of fallbacks and a stability analysis
   (``robust_scf``);
2. IAO-AVAS on the Fe 3d, C 2p and O 2p atomic orbitals (threshold 0.10) gives 40 to 42 candidate orbitals;
3. each candidate gets character weights (``score_candidates``), and 12 are chosen by character
   (``select_by_character``): the singly occupied orbitals, one occupied sigma-donation orbital, occupied Fe 3d,
   one empty Fe dz2, one sigma*, and five CO pi*.

Two choice rules are available:

* ``rule="paper"`` (default) reproduces the labels of the paper. It takes (4 - n_somo) occupied Fe 3d orbitals.
  For the singlet that gives 5 doubly occupied orbitals, as the 10 active electrons need. For the triplet it gives
  2 singly occupied + 1 sigma + 2 Fe 3d = 5 occupied orbitals, so one doubly occupied Fe 3d orbital of the ROHF
  solution starts outside the active space. The paper states this in its SI.
* ``rule="electron_count"`` counts the occupied orbitals from the electron count: (10 - n_somo) / 2 doubly
  occupied orbitals, and the empty orbitals fill the rest. For the singlet both rules pick the same orbitals.

The orbitals of the start are then optimized by CASSCF (see ``tpbe``); the start only decides which CASSCF
solution the optimization reaches.
"""
from __future__ import annotations

import numpy as np

from . import gate as asg

BOHR_TO_ANG = 0.52917721092
AVAS_AO_LABELS = ["Fe 3d", "C 2p", "O 2p"]
AVAS_THRESHOLD = 0.10
TAGS = ("somo", "occ_3d", "sigma", "dz2", "sigma_star", "pi_star")


def build_mol(symbols, coords_ang, spin, basis="def2-svp", verbose=2, max_memory=4000):
    """PySCF molecule (charge 0) from symbols and Cartesian coordinates in Angstrom; spin = 2S."""
    from pyscf import gto
    mol = gto.Mole()
    mol.atom = [[s, (float(c[0]), float(c[1]), float(c[2]))] for s, c in zip(symbols, coords_ang)]
    mol.basis = basis
    mol.spin = int(spin)
    mol.charge = 0
    mol.verbose = verbose
    mol.max_memory = max_memory
    mol.build()
    return mol


def robust_scf(mol, label="scf", log=print):
    """Converge RHF (mol.spin == 0) or ROHF (otherwise). Returns (mf, path).

    Order: plain DIIS; then level shift 0.3 with damping 0.3 (300 cycles); then the shift released from that
    density; then Newton (second order) as the last resort. Every converged solution gets a stability analysis,
    and an internal instability is followed (at most 3 times). The path names what happened.
    """
    from pyscf import scf

    spin = mol.spin
    max_follow = 3

    def fresh():
        mf = scf.RHF(mol) if spin == 0 else scf.ROHF(mol)
        mf.max_cycle = 200
        mf.conv_tol = 1e-9
        return mf

    def stabilize(mf, path):
        for it in range(max_follow):
            try:
                res = mf.stability()
            except Exception as exc:
                log("[scf] %s: stability check unavailable (%s)" % (label, type(exc).__name__))
                return mf, path + "+unchecked"
            mo_i = res[0] if isinstance(res, (tuple, list)) else res
            if mo_i is None:
                return mf, path + ("+stable" if it == 0 else "+stable_after%d" % it)
            same = (getattr(mo_i, "shape", None) == mf.mo_coeff.shape
                    and np.allclose(mo_i, mf.mo_coeff, atol=1e-8))
            if same:
                return mf, path + ("+stable" if it == 0 else "+stable_after%d" % it)
            log("[scf] %s: internal instability found, following it (iteration %d)" % (label, it + 1))
            dm = mf.make_rdm1(mo_i, mf.mo_occ)
            mf = fresh()
            mf.kernel(dm0=dm)
            if not mf.converged:
                mfn = mf.newton()
                mfn.max_cycle = 100
                mfn.conv_tol = 1e-9
                mfn.kernel(mf.mo_coeff, mf.mo_occ)
                if not mfn.converged:
                    return mf, path + "+follow_failed"
                mf = mfn
        return mf, path + "+STILL_UNSTABLE"

    def finish(source, path):
        mf_ok, full_path = stabilize(source, path)
        target = fresh()
        target.mo_coeff, target.mo_occ = mf_ok.mo_coeff, mf_ok.mo_occ
        target.mo_energy, target.e_tot = mf_ok.mo_energy, mf_ok.e_tot
        target.converged = True
        log("[scf] %s converged via %s, E=%.8f" % (label, full_path, target.e_tot))
        return target, full_path

    mf = fresh()
    mf.kernel()
    if mf.converged:
        return finish(mf, "diis")

    mfl = fresh()
    mfl.max_cycle = 300
    mfl.level_shift = 0.3
    mfl.damp = 0.3
    mfl.kernel()
    if mfl.converged:
        return finish(mfl, "levelshift_diis")

    mfr = fresh()
    mfr.max_cycle = 300
    mfr.kernel(dm0=mfr.make_rdm1(mfl.mo_coeff, mfl.mo_occ))
    if mfr.converged:
        return finish(mfr, "levelshift_release")

    mfn = mfr.newton()
    mfn.max_cycle = 100
    mfn.conv_tol = 1e-9
    mfn.kernel(mfr.mo_coeff, mfr.mo_occ)
    if mfn.converged:
        return finish(mfn, "newton")
    raise RuntimeError("%s: SCF did not converge (diis, levelshift_diis, levelshift_release, newton)" % label)


def reacting_carbon(mol):
    """(index of the carbon farthest from Fe, Fe index, {carbon: Fe-C distance in Angstrom})."""
    coords = mol.atom_coords()
    fe = [i for i in range(mol.natm) if mol.atom_symbol(i) == "Fe"][0]
    cs = [i for i in range(mol.natm) if mol.atom_symbol(i) == "C"]
    d = {i: float(np.linalg.norm(coords[i] - coords[fe])) * BOHR_TO_ANG for i in cs}
    return max(d, key=d.get), fe, d


def avas_candidates(mf, openshell_option=2):
    """IAO-AVAS candidate orbitals. Returns (mo_coeff, candidate indices, n_candidates, n_electrons)."""
    from pyscf.mcscf import avas
    ncas_a, nelec_a, mo_a = avas.avas(mf, AVAS_AO_LABELS, threshold=AVAS_THRESHOLD, with_iao=True,
                                      canonicalize=True, openshell_option=openshell_option)
    ncore_a = (mf.mol.nelectron - int(np.sum(nelec_a))) // 2
    return mo_a, list(range(ncore_a, ncore_a + ncas_a)), int(ncas_a), int(np.sum(nelec_a))


def score_candidates(mol, mf, mo_a, cand, rc, fe, somo_mo=None):
    """Character weights of each candidate orbital (one dict per candidate).

    Keys: gi (orbital index), occ (occupied in the SCF density), somo (overlap with the singly occupied
    orbitals), fe3d, pi, sig, ryd (character weights from the `gate` module), feval (Fe 3d + 4d + 4s/4p weight),
    rsig (sigma weight on the reacting carbon along the Fe-C axis) and backbond (fe3d x pi).
    """
    S = mol.intor_symmetric("int1e_ovlp")
    co_axes = asg._co_axes(mol)
    ao_meta = []
    for lab in mol.ao_labels():
        p = lab.split()
        sh = p[2]
        comp = sh[2] if sh[:2] in ("2p", "3p", "4p") and len(sh) >= 3 else ""
        ao_meta.append((int(p[0]), p[1], sh, comp))
    occ_mo = mf.mo_coeff[:, mf.mo_occ > 0]
    Docc = occ_mo @ occ_mo.T
    if somo_mo is None:
        somo_mo = mf.mo_coeff[:, mf.mo_occ == 1]
    coords = mol.atom_coords()
    u = coords[rc] - coords[fe]
    u = u / np.linalg.norm(u)

    def react_sigma(c):
        Sc = S @ c
        pop = c * Sc
        w2s = 0.0
        cp = np.zeros(3)
        for i, (atom, _elem, sh, comp) in enumerate(ao_meta):
            if atom != rc:
                continue
            if sh.startswith("2s"):
                w2s += pop[i]
            elif comp in ("x", "y", "z"):
                cp["xyz".index(comp)] += c[i]
        tot = float(cp @ cp)
        return w2s + ((float(cp @ u) ** 2) if tot > 1e-12 else 0.0)

    rows = []
    for gi in cand:
        c = mo_a[:, gi]
        w = asg._orbital_weights_full(mol, c, S, ao_meta, co_axes)
        somo = float(np.sum((somo_mo.T @ S @ c) ** 2)) if somo_mo.shape[1] else 0.0
        rows.append({"gi": gi, "occ": float(c @ S @ Docc @ S @ c) > 0.5, "somo": somo,
                     "fe3d": w[asg.FE_3D], "pi": w[asg.LIG_PI], "sig": w[asg.LIG_SIGMA],
                     "ryd": w[asg.FE_RYDBERG],
                     "feval": w[asg.FE_3D] + w[asg.FE_4D] + w[asg.FE_VAL_SP],
                     "rsig": react_sigma(c), "backbond": w[asg.FE_3D] * w[asg.LIG_PI]})
    return rows


def select_by_character(rows, rule="paper", ncas=12, nelecas=10, n_pi_star=5):
    """Choose 12 orbitals by character. Returns {tag: [rows]} for the tags in TAGS.

    Candidates with more Fe Rydberg weight than Fe 3d, ligand pi or ligand sigma weight are rejected first.
    Order: singly occupied orbitals; the occupied sigma donation (largest feval x rsig); occupied Fe 3d (largest
    fe3d); the empty dz2 (largest fe3d, before sigma*); the sigma* (largest feval x rsig); the pi* (largest
    backbond). See the module docstring for the two rules.
    """
    if rule not in ("paper", "electron_count"):
        raise ValueError("rule must be 'paper' or 'electron_count'")
    clean = [r for r in rows if r["ryd"] <= max(r["fe3d"], r["pi"], r["sig"])]
    occ = [r for r in clean if r["occ"]]
    vir = [r for r in clean if not r["occ"]]
    used = set()
    chosen = {}

    def take(pool, key, n, tag):
        picks = []
        if n > 0:
            for r in sorted(pool, key=key, reverse=True):
                if r["gi"] in used:
                    continue
                picks.append(r)
                used.add(r["gi"])
                if len(picks) == n:
                    break
        chosen[tag] = picks
        return picks

    n_somo = len(take([r for r in occ if r.get("somo", 0.0) > 0.5], lambda r: r["somo"], 2, "somo"))
    if rule == "paper":
        n_occ_3d, n_dz2 = 4 - n_somo, 1
    else:
        if (nelecas - n_somo) % 2:
            raise RuntimeError("%d active electrons with %d singly occupied orbitals" % (nelecas, n_somo))
        n_docc = (nelecas - n_somo) // 2
        n_occ_3d = n_docc - 1
        n_dz2 = ncas - n_somo - n_docc - 1 - n_pi_star
        if n_occ_3d < 0 or n_dz2 < 0:
            raise RuntimeError("cannot fill %d orbitals with %d electrons by this rule" % (ncas, nelecas))
    take(occ, lambda r: r["feval"] * r["rsig"], 1, "sigma")
    take(occ, lambda r: r["fe3d"], n_occ_3d, "occ_3d")
    take(vir, lambda r: r["fe3d"], n_dz2, "dz2")
    take(vir, lambda r: r["feval"] * r["rsig"], 1, "sigma_star")
    take(vir, lambda r: r["backbond"], n_pi_star, "pi_star")
    return chosen


def own_geometry_start(symbols, coords_ang, spin, basis="def2-svp", rule="paper", openshell_option=2,
                       label="start", log=print):
    """The start orbitals of one spin state at one geometry.

    Returns (mol, mo_start, info): mo_start is the full MO matrix with the 12 chosen orbitals sorted into the
    active block of a (10e,12o) calculation; info holds the SCF energy and path, the AVAS size and the chosen
    orbital indices (0-based) by tag.
    """
    from pyscf import mcscf

    mol = build_mol(symbols, coords_ang, spin, basis=basis)
    mf, scf_path = robust_scf(mol, label=label, log=log)
    mo_a, cand, ncas_a, nelec_a = avas_candidates(mf, openshell_option=openshell_option)
    rc, fe, _dist = reacting_carbon(mol)
    rows = score_candidates(mol, mf, mo_a, cand, rc, fe)
    chosen = select_by_character(rows, rule=rule)
    sel_gi = []
    for tag in TAGS:
        sel_gi += [r["gi"] for r in chosen.get(tag, [])]
    if len(sel_gi) != 12:
        raise RuntimeError("%s: the character choice gave %d orbitals, need 12" % (label, len(sel_gi)))
    mc_tmp = mcscf.CASCI(mf, 12, 10)
    mo_start = mc_tmp.sort_mo([gi + 1 for gi in sel_gi], mo_a)      # sort_mo counts from 1
    info = {"scf_path": scf_path, "scf_e_tot_ha": float(mf.e_tot), "avas_ncas": ncas_a, "avas_nelec": nelec_a,
            "avas_ncore": int(cand[0]), "reacting_carbon_index": int(rc), "fe_index": int(fe),
            "selected_gi": [int(g) for g in sel_gi],
            "selected_by_tag": {tag: [int(r["gi"]) for r in chosen.get(tag, [])] for tag in TAGS},
            "rule": rule, "openshell_option": int(openshell_option), "basis": basis}
    return mol, mo_start, info
