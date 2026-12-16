"""spin_crossing_mlp: core methods for testing machine-learning potentials at singlet-triplet crossings.

The package holds the core methods used in the paper "Testing Machine-Learning Potentials at the Spin Crossings
They Find: CO Binding to Triplet Fe(CO)4":

* ``committee``     singlet and triplet energies from a mean model and a gap model, committee statistics,
                    and an ASE calculator that combines the models;
* ``active_space``  the (10e,12o) start orbitals of one geometry: SCF, IAO-AVAS candidates and the choice of
                    12 orbitals by their character;
* ``gate``          the check of the orbital character of a converged active space;
* ``tpbe``          one state-specific CASSCF / MC-PDFT (tPBE) label with its checks, and the rule that
                    chooses between two starting orbital sets;
* ``seam_walk``     a trust-region walker that searches for a minimum-energy crossing point (MECP) of two surfaces;
* ``rate``          the Landau-Zener hop weight and the estimator of the rate ratio R = k_ML / k_tPBE;
* ``descriptors``   the 55 sorted interatomic distances and the Mahalanobis distance D_M from training data.

Only ``active_space``, ``gate`` and ``tpbe`` need PySCF; ``committee`` needs ASE for its calculator class.
"""

__version__ = "1.0.0"

__all__ = ["active_space", "committee", "constants", "descriptors", "gate", "rate", "seam_walk", "tpbe"]
