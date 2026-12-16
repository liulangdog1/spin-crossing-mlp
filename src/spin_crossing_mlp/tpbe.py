"""One tPBE label: state-specific CASSCF(10e,12o) / MC-PDFT (tPBE) energy and gradient for one spin state.

Settings of every label in the paper: def2-SVP on all atoms; mcpdft.CASSCF(mf, "tPBE", 12, 10) with fix_spin_
at the target <S^2>; conv_tol 1e-8; max_cycle_macro 200; up to 2 restarts from the last orbitals if a run does
not converge. A result is checked in this order (``tpbe_state`` raises ``LabelGuardError`` for the first three):

1. collapse check: -1827.0 Ha < E_CASSCF < -1823.0 Ha (for Fe(CO)5 in def2-SVP);
2. MC-PDFT check: -4.5 Ha < E_tPBE - E_CASSCF < -2.0 Ha;
3. spin check: |<S^2> - target| <= 0.1;
4. the `gate` check of the orbital character (``gate.validate_from_mo``);
5. convergence of the CASSCF optimization.

A label is usable when all five hold (``is_usable``). With two starting orbital sets for one spin state,
``select_spin_value`` keeps the start with the lower CASSCF energy among the usable ones (the own-geometry start
when the two CASSCF energies agree within 1e-6 Ha).

Energies are in Hartree, gradients in Hartree/Bohr.
"""
from __future__ import annotations

import numpy as np

from . import gate as asg

OTXC = "tPBE"
NCAS, NELECAS = 12, 10
CONV_TOL = 1e-8
MAX_CYCLE_MACRO = 200
RETRIES = 2
E_CAS_WINDOW = (-1827.0, -1823.0)
PDFT_MINUS_CAS_WINDOW = (-4.5, -2.0)
SS_TOL = 0.1
SAME_SOLUTION_HA = 1e-6
SS_TARGET = {0: 0.0, 2: 2.0}          # mol.spin (2S) -> <S^2>


class LabelGuardError(RuntimeError):
    """A label failed the collapse, MC-PDFT or spin check."""


def lowdin_orthonormalize(mo, s):
    """Symmetric (Lowdin) orthonormalization of MO coefficients in the AO overlap s."""
    m = mo.conj().T @ s @ mo
    w, v = np.linalg.eigh(m)
    if np.any(w <= 1e-10):
        raise RuntimeError("start orbitals are near-singular (smallest eigenvalue %.2e)" % w.min())
    return mo @ ((v * (w ** -0.5)) @ v.conj().T)


def tpbe_state(mol, mo_start, ss_target=None, with_gradient=True, label="state", log=print,
               e_cas_window=E_CAS_WINDOW, pdft_minus_cas_window=PDFT_MINUS_CAS_WINDOW):
    """Run one state. Returns a dict with e_tpbe_ha, e_cas_ha, gradient (or None), ss, converged, n_attempts,
    occupations (diagonal of the active 1-RDM), mo_coeff, gate (a GateResult) and gate_passed.

    The default energy windows are those for Fe(CO)5 in def2-SVP; pass others for other molecules.
    """
    from pyscf import scf, mcpdft

    if ss_target is None:
        ss_target = SS_TARGET[mol.spin]
    mo = lowdin_orthonormalize(np.asarray(mo_start), mol.intor_symmetric("int1e_ovlp"))
    mf = scf.ROHF(mol)                     # not run: CASSCF starts from mo
    mc = mcpdft.CASSCF(mf, OTXC, NCAS, NELECAS)
    mc.fix_spin_(ss=ss_target)
    mc.conv_tol = CONV_TOL
    mc.max_cycle_macro = MAX_CYCLE_MACRO
    n_attempts = 0
    for _attempt in range(1 + RETRIES):
        n_attempts += 1
        e_pdft = float(mc.kernel(mo)[0])
        log("[tpbe] %s attempt %d: converged=%s E_tPBE=%.10f E_CASSCF=%.10f"
            % (label, n_attempts, mc.converged, e_pdft, float(mc.e_mcscf)))
        if mc.converged:
            break
        mo = mc.mo_coeff
    e_cas = float(mc.e_mcscf)
    if not (e_cas_window[0] < e_cas < e_cas_window[1]):
        raise LabelGuardError("%s: collapse check failed, E_CASSCF=%.6f" % (label, e_cas))
    if not (pdft_minus_cas_window[0] < (e_pdft - e_cas) < pdft_minus_cas_window[1]):
        raise LabelGuardError("%s: MC-PDFT check failed, E_tPBE-E_CASSCF=%.3f Ha" % (label, e_pdft - e_cas))
    ss = float(mc.fcisolver.spin_square(mc.ci, NCAS, mc.nelecas)[0])
    if abs(ss - ss_target) > SS_TOL:
        raise LabelGuardError("%s: spin check failed, <S^2>=%.3f, target %.1f" % (label, ss, ss_target))
    grad = None
    if with_gradient:
        grad = np.asarray(mc.nuc_grad_method().kernel()).reshape(-1, 3)
    occ = np.diag(mc.fcisolver.make_rdm1(mc.ci, NCAS, mc.nelecas)).copy()
    c_act = np.asarray(mc.mo_coeff[:, mc.ncore:mc.ncore + NCAS])
    gate = asg.validate_from_mo(mol, c_act, asg.SPACE_SPECS["10e12o"], occupations=occ)
    return {"e_tpbe_ha": e_pdft, "e_cas_ha": e_cas, "gradient": grad, "ss": ss, "converged": bool(mc.converged),
            "n_attempts": n_attempts, "occupations": occ, "mo_coeff": np.asarray(mc.mo_coeff), "gate": gate,
            "gate_passed": bool(gate.passed)}


def is_usable(result):
    """True when a result of tpbe_state passed the `gate` check and converged (the guards raise before)."""
    return (result is not None and result["gate_passed"] and result["converged"]
            and np.isfinite(result["e_cas_ha"]) and np.isfinite(result["e_tpbe_ha"]))


def select_spin_value(own, shared):
    """Choose between the own-geometry start and the shared start of one spin state.

    own, shared: results of tpbe_state, or None for a start that failed. Returns (start name, result), or
    (None, None) when neither start is usable.
    """
    usable = {name: r for name, r in (("own_geometry", own), ("shared", shared)) if is_usable(r)}
    if not usable:
        return None, None
    if len(usable) == 1:
        name = next(iter(usable))
        return name, usable[name]
    d_cas = own["e_cas_ha"] - shared["e_cas_ha"]
    if abs(d_cas) <= SAME_SOLUTION_HA or d_cas < 0:
        return "own_geometry", own
    return "shared", shared
