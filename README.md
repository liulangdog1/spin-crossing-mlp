# spin-crossing-mlp

Core methods for testing machine-learning (ML) potentials of two spin states near the seam where the two
surfaces cross. The package holds the methods of the paper

> Y. Liu, *Testing Machine-Learning Potentials at the Spin Crossings They Find: CO Binding to Triplet Fe(CO)4*
> (manuscript in preparation).

The benchmark in the paper is CO binding to triplet Fe(CO)4, where the singlet and triplet surfaces of Fe(CO)5
cross. The reference method is state-specific CASSCF(10e,12o) followed by MC-PDFT with the tPBE functional
(def2-SVP basis).

## What is in the package

| Module | What it does | Needs |
|---|---|---|
| `spin_crossing_mlp.committee` | Singlet and triplet energies from a mean model and a gap model, E_S = E_mean + Δ/2 and E_T = E_mean − Δ/2; committee mean and spread; an ASE calculator that combines several models (for example MACE models) into one surface | numpy, ASE |
| `spin_crossing_mlp.active_space` | Start orbitals of one geometry: SCF with fallbacks and a stability check, IAO-AVAS candidates (Fe 3d, C 2p, O 2p), and the choice of 12 orbitals by their character | PySCF |
| `spin_crossing_mlp.gate` | Check of the orbital character of a converged (10e,12o) active space: rejects diffuse Fe "Rydberg" or Fe 4d orbitals and requires the CO π* acceptors | numpy (PySCF for real orbitals) |
| `spin_crossing_mlp.tpbe` | One CASSCF/tPBE label (energy and gradient) with the checks of the paper, and the rule that chooses between two starting orbital sets | PySCF, PySCF-forge |
| `spin_crossing_mlp.seam_walk` | A trust-region walker that finds a minimum-energy crossing point (MECP) of any two surfaces you supply, with checkpoints and exact resume | numpy |
| `spin_crossing_mlp.rate` | The Landau–Zener hop weight φ(g) = g P(g) and the estimator of the ratio of two seam rates, R = k_ML / k_tPBE, from frames of ML dynamics near the seam | numpy |
| `spin_crossing_mlp.descriptors` | The 55 sorted interatomic distances of an Fe(CO)5-type geometry and the Mahalanobis distance D_M from a set of training geometries | numpy |

Each module starts with a docstring that gives its equations, units and settings.

### Two choices of the 12 start orbitals

`active_space.select_by_character` has two rules:

- `rule="paper"` (default) reproduces the labels of the paper. For the triplet, this rule puts only 5 of the 6
  occupied orbitals into the start (the paper states this in its Supporting Information).
- `rule="electron_count"` takes the number of occupied orbitals from the electron count, so the triplet start
  holds all 6. For the singlet, both rules pick the same 12 orbitals.

The start only decides which CASSCF solution the optimization reaches. With either rule, run the `gate` check on the
result.

## What is not in the package

- The data, the trained MACE models and the scripts that recompute the numbers of the paper.
- The programs that ran the crossing searches, the dynamics, the training and the spin–orbit calculations on a
  computing cluster.
- The bootstrap that gives the confidence interval of R in the paper. `rate` gives the point estimate and the terms
  of each bin.

## Install

With conda (tested on Linux with Python 3.11):

```bash
git clone https://github.com/liulangdog1/spin-crossing-mlp.git
cd spin-crossing-mlp
conda env create -f environment.yml
conda activate spin-crossing-mlp
pip install --no-deps -e .
```

PySCF-forge has no binary wheel, so `conda env create` compiles it; this step took 5 minutes in our test.

To use the ML part with MACE models, also install MACE (the paper used mace-torch 0.3.16):

```bash
pip install mace-torch==0.3.16
```

## Quick start

Singlet and triplet surfaces from committees of mean and gap models:

```python
from mace.calculators import MACECalculator
from spin_crossing_mlp.committee import SpinStateCalculator

means = [MACECalculator(model_paths=p, device="cpu", default_dtype="float64") for p in mean_model_files]
gaps = [MACECalculator(model_paths=p, device="cpu", default_dtype="float64") for p in gap_model_files]
atoms.calc = SpinStateCalculator(means, gaps, state="singlet")
e_singlet = atoms.get_potential_energy()        # eV
spread = atoms.calc.results["gap_spread"]       # population standard deviation of the gap models
```

A tPBE label of one spin state, started from the orbitals of its own geometry:

```python
from spin_crossing_mlp.active_space import own_geometry_start
from spin_crossing_mlp.tpbe import tpbe_state, is_usable

mol, mo_start, info = own_geometry_start(symbols, coords_ang, spin=0)   # spin = 2S: 0 singlet, 2 triplet
res = tpbe_state(mol, mo_start)
res["e_tpbe_ha"], res["gradient"], res["gate_passed"], is_usable(res)
```

An MECP of two surfaces that you supply (energies in Hartree, gradients in Hartree/Bohr, coordinates in Å):

```python
from spin_crossing_mlp.seam_walk import walk

def evaluate(x_ang):
    ...                                     # compute both states at the geometry x_ang (flat array)
    return {"e1": e1, "e2": e2, "g1": g1, "g2": g2}

res = walk(evaluate, x0_ang, "walk_checkpoints", max_evals=60)
res["status"], res["best"]["x_ang"]
```

The Landau–Zener hop weight and the rate ratio:

```python
from spin_crossing_mlp import rate

phi = rate.hop_weight(g_au, h_so_cm=65.5, temperature=300.0)
N = rate.bin_weights(n_total, n_lower_overlap, n_upper_overlap, n_in_bin)
out = rate.rate_ratio(N, D, U)                  # out["R"], out["R_b"]
```

## Tests

```bash
pytest                    # fast tests: numpy and ASE only, under 10 seconds
pytest --run-slow         # also the PySCF regression tests: about 15 minutes on 8 cores
```

The slow tests compute two labels of the paper again (`tests/data/reference_labels.json`): the start orbitals of a
singlet and a triplet geometry must give the same SCF energy (within 1e-7 Hartree) and the same 12 orbitals, and
the singlet tPBE label must give the same CASSCF and tPBE energies (within 1e-6 Hartree), the same orbital
character and the same gradient norm (within 1e-5, relative). Set `OMP_NUM_THREADS=8` to match the reference
calculations.

## How to cite

Please cite the paper above. GitHub shows the citation data of this repository under "Cite this repository"
(file `CITATION.cff`).

## License

MIT (see `LICENSE`).
