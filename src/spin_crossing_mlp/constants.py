"""Physical constants and unit factors used in the paper.

The values are those of the calculations reported in the paper, so that the package reproduces them.
"""

HARTREE_TO_EV = 27.211386245988          # CODATA 2018
EV_TO_KCAL = 23.060547830619             # kcal/mol per eV
HARTREE_TO_KCAL = HARTREE_TO_EV * EV_TO_KCAL
HARTREE_TO_CM = 219474.6313632           # cm^-1 per Hartree
BOHR_TO_ANG = 0.52917721067              # Angstrom per Bohr (rate estimator)
KB_KCAL = 0.0019872043                   # Boltzmann constant, kcal/mol/K
AMU_TO_ME = 1822.888                     # electron masses per atomic mass unit

# Atomic masses (amu) used for the mass-weighted gap gradient.
MASSES_AMU = {"Fe": 55.845, "C": 12.011, "O": 15.999}

# Settings of the rate comparison in the paper.
TEMPERATURE_K = 300.0
H_SO_CM = 65.5                           # root-mean-square spin-orbit coupling, cm^-1
GAP_RESTRAINT_EPS_KCAL = 1.0             # flat part of the gap restraint, kcal/mol
GAP_RESTRAINT_K_EV_INV = 800.0           # force constant of the gap restraint, 1/eV
