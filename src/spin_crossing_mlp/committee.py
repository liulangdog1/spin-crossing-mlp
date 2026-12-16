"""Singlet and triplet surfaces from a mean model and a gap model.

The paper fits two quantities separately (its eq 1):

    E_mean = (E_S + E_T) / 2,      Delta = E_S - E_T,
    E_S = E_mean + Delta / 2,      E_T = E_mean - Delta / 2.

Each quantity is represented by a committee of models (four MACE potentials each in the paper). The committee
prediction of a quantity is the mean over its models; the committee spread of the gap is the population standard
deviation of the predicted gaps.

For the rate comparison, further models (the correction models) add a correction to the mean energy and leave
the gap unchanged; a constant per correction model, z_c, sets the ML energy zero (SI eq of the ML energy zero):

    E_ML = mean_i(E_mean,i) + mean_c(E_corr,c - z_c).

Energies are in the unit of the models (eV for MACE) and forces in that unit per Angstrom.
"""
from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

STATES = ("singlet", "triplet", "mean", "gap")


def spin_energies(e_mean, gap):
    """(E_S, E_T) from the mean energy and the gap E_S - E_T. Works on numbers and arrays."""
    e_mean = np.asarray(e_mean, dtype=float)
    gap = np.asarray(gap, dtype=float)
    return e_mean + 0.5 * gap, e_mean - 0.5 * gap


def mean_and_gap(e_singlet, e_triplet):
    """(E_mean, Delta) from the singlet and triplet energies; Delta = E_S - E_T."""
    e_s = np.asarray(e_singlet, dtype=float)
    e_t = np.asarray(e_triplet, dtype=float)
    return 0.5 * (e_s + e_t), e_s - e_t


def committee_prediction(mean_values, gap_values):
    """Committee mean energy, committee gap and committee spread of the gap.

    mean_values, gap_values: one value per model (the paper uses four of each).
    The spread is the population standard deviation (ddof = 0) of the gaps.
    """
    m = np.asarray(mean_values, dtype=float)
    g = np.asarray(gap_values, dtype=float)
    if m.size == 0 or g.size == 0:
        raise ValueError("a committee needs at least one mean model and one gap model")
    return {"e_mean": float(m.mean()), "gap": float(g.mean()), "gap_spread": float(g.std(ddof=0))}


def ml_energy(mean_values, correction_values=(), correction_zeros=None):
    """E_ML = mean of the mean models + mean over correction models of (E_corr,c - z_c).

    With no correction models, E_ML is the committee mean energy. correction_zeros (z_c) defaults to zeros.
    """
    e = float(np.mean(np.asarray(mean_values, dtype=float)))
    corr = np.asarray(correction_values, dtype=float)
    if corr.size:
        z = np.zeros_like(corr) if correction_zeros is None else np.asarray(correction_zeros, dtype=float)
        if z.shape != corr.shape:
            raise ValueError("one zero z_c per correction model is needed")
        e += float(np.mean(corr - z))
    return e


class SpinStateCalculator(Calculator):
    """ASE calculator for one surface built from committees of mean and gap models.

    Parameters
    ----------
    mean_calculators, gap_calculators : lists of ASE calculators. A gap calculator returns the gap
        E_S - E_T as its "energy" and -grad(E_S - E_T) as its "forces".
    state : "singlet", "triplet", "mean" or "gap".
    correction_calculators : optional list of ASE calculators added to the mean energy (as the paper's
        correction models); correction_zeros gives one constant z_c per correction model.

    Results: "energy", "forces", and the committee values "e_mean", "gap", "gap_spread".
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, mean_calculators, gap_calculators, state="singlet", correction_calculators=(),
                 correction_zeros=None, **kwargs):
        super().__init__(**kwargs)
        if state not in STATES:
            raise ValueError("state must be one of %s" % (STATES,))
        if not mean_calculators or not gap_calculators:
            raise ValueError("a committee needs at least one mean model and one gap model")
        self.mean_calculators = list(mean_calculators)
        self.gap_calculators = list(gap_calculators)
        self.correction_calculators = list(correction_calculators)
        if correction_zeros is None:
            correction_zeros = [0.0] * len(self.correction_calculators)
        if len(correction_zeros) != len(self.correction_calculators):
            raise ValueError("one zero z_c per correction model is needed")
        self.correction_zeros = [float(z) for z in correction_zeros]
        self.state = state

    @staticmethod
    def _evaluate(calc, atoms):
        a = atoms.copy()
        a.calc = calc
        return float(a.get_potential_energy()), np.asarray(a.get_forces(), dtype=float)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        em, fm = zip(*(self._evaluate(c, self.atoms) for c in self.mean_calculators))
        eg, fg = zip(*(self._evaluate(c, self.atoms) for c in self.gap_calculators))
        e_mean = float(np.mean(em))
        f_mean = np.mean(np.asarray(fm), axis=0)
        if self.correction_calculators:
            ec, fc = zip(*(self._evaluate(c, self.atoms) for c in self.correction_calculators))
            e_mean += float(np.mean(np.asarray(ec) - np.asarray(self.correction_zeros)))
            f_mean = f_mean + np.mean(np.asarray(fc), axis=0)
        gap = float(np.mean(eg))
        f_gap = np.mean(np.asarray(fg), axis=0)
        sign = {"singlet": 0.5, "triplet": -0.5, "mean": 0.0}
        if self.state == "gap":
            energy, forces = gap, f_gap
        else:
            energy = e_mean + sign[self.state] * gap
            forces = f_mean + sign[self.state] * f_gap
        self.results = {"energy": energy, "forces": forces, "e_mean": e_mean, "gap": gap,
                        "gap_spread": float(np.std(eg, ddof=0))}
