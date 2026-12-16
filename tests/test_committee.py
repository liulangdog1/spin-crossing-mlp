import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from spin_crossing_mlp import committee


class Quadratic(Calculator):
    """E = a * sum(x^2) + b (eV), forces = -2 a x."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, a, b=0.0, **kw):
        super().__init__(**kw)
        self.a, self.b = float(a), float(b)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = self.atoms.get_positions()
        self.results = {"energy": self.a * float(np.sum(x * x)) + self.b, "forces": -2.0 * self.a * x}


def test_spin_energies_round_trip():
    e_s, e_t = committee.spin_energies(-3.0, 0.8)
    assert np.isclose(e_s, -2.6) and np.isclose(e_t, -3.4)
    m, g = committee.mean_and_gap(e_s, e_t)
    assert np.isclose(m, -3.0) and np.isclose(g, 0.8)


def test_committee_prediction_uses_population_spread():
    p = committee.committee_prediction([1.0, 2.0, 3.0, 4.0], [0.1, 0.3, 0.5, 0.7])
    assert np.isclose(p["e_mean"], 2.5)
    assert np.isclose(p["gap"], 0.4)
    assert np.isclose(p["gap_spread"], np.std([0.1, 0.3, 0.5, 0.7], ddof=0))
    with pytest.raises(ValueError):
        committee.committee_prediction([], [1.0])


def test_ml_energy_with_correction_models_and_zeros():
    assert np.isclose(committee.ml_energy([1.0, 3.0]), 2.0)
    e = committee.ml_energy([1.0, 3.0], correction_values=[0.5, 0.7], correction_zeros=[0.4, 0.6])
    assert np.isclose(e, 2.0 + 0.1)
    with pytest.raises(ValueError):
        committee.ml_energy([1.0], correction_values=[0.5, 0.7], correction_zeros=[0.4])


def test_spin_state_calculator_combines_models():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.1], [0.0, 0.3, 0.9]])
    means = [Quadratic(1.0, 0.0), Quadratic(3.0, 0.2)]
    gaps = [Quadratic(0.5, -0.1), Quadratic(1.5, 0.1)]
    r2 = float(np.sum(atoms.get_positions() ** 2))
    e_mean = 0.5 * ((1.0 * r2) + (3.0 * r2 + 0.2))
    gap = 0.5 * ((0.5 * r2 - 0.1) + (1.5 * r2 + 0.1))
    f_mean = -2.0 * 2.0 * atoms.get_positions()
    f_gap = -2.0 * 1.0 * atoms.get_positions()
    for state, sign in (("singlet", 0.5), ("triplet", -0.5), ("mean", 0.0)):
        a = atoms.copy()
        a.calc = committee.SpinStateCalculator(means, gaps, state=state)
        assert np.isclose(a.get_potential_energy(), e_mean + sign * gap)
        assert np.allclose(a.get_forces(), f_mean + sign * f_gap)
    a = atoms.copy()
    a.calc = committee.SpinStateCalculator(means, gaps, state="gap")
    assert np.isclose(a.get_potential_energy(), gap)
    spread = a.calc.results["gap_spread"]
    assert np.isclose(spread, np.std([0.5 * r2 - 0.1, 1.5 * r2 + 0.1], ddof=0))


def test_spin_state_calculator_correction_models_shift_the_mean_only():
    atoms = Atoms("H", positions=[[0.2, 0.0, 0.0]])
    means, gaps = [Quadratic(1.0)], [Quadratic(2.0)]
    corr = [Quadratic(0.0, 0.30), Quadratic(0.0, 0.50)]
    base = atoms.copy()
    base.calc = committee.SpinStateCalculator(means, gaps, state="singlet")
    shifted = atoms.copy()
    shifted.calc = committee.SpinStateCalculator(means, gaps, state="singlet", correction_calculators=corr,
                                                 correction_zeros=[0.25, 0.45])
    assert np.isclose(shifted.get_potential_energy() - base.get_potential_energy(), 0.05)
    assert np.isclose(shifted.calc.results["gap"], base.calc.results["gap"])
    with pytest.raises(ValueError):
        committee.SpinStateCalculator(means, gaps, state="quintet")
