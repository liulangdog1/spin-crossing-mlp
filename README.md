# spin-crossing-mlp

[![tests](https://github.com/liulangdog1/spin-crossing-mlp/actions/workflows/tests.yml/badge.svg)](https://github.com/liulangdog1/spin-crossing-mlp/actions/workflows/tests.yml)

Methods for testing machine-learned (ML) potentials of two spin states at the crossings they predict:
reference labels (state-specific CASSCF followed by MC-PDFT), singlet and triplet surfaces from committees of
mean and gap models, a walker that searches for a minimum-energy crossing point (MECP), the Mahalanobis distance
from the training geometries, and the ratio of two seam rates.

A reaction that changes spin state, such as CO binding to triplet Fe(CO)4 to give singlet Fe(CO)5, passes near the
seam where the singlet and triplet surfaces cross. Sampling this seam with multireference quantum chemistry is too
expensive, so ML potentials are used instead. They are useful only if their singlet-triplet gap is correct at the
crossings they find. The package holds the core methods of the paper

> Y. Liu, *Testing Machine-Learning Potentials at the Spin Crossings They Find: CO Binding to Triplet Fe(CO)4*
> (manuscript in preparation).

The reference method is state-specific CASSCF(10e,12o) followed by MC-PDFT with the tPBE functional
(def2-SVP basis).

## Results in the paper

These numbers come from the paper (manuscript in preparation). Every error is measured against tPBE.

- **Cost.** Sampling the seam with 16 ML models (400,000 steps) took 1,015 core-hours. The same sampling with tPBE
  would cost about 5.3 × 10^5 core-hours, about 520 times more. The tPBE number is an estimate from the measured
  cost of 24 tPBE evaluations; that sampling was not run.
- **Accuracy test at the model's own crossing points.** The test points and the limit of 1.0 kcal/mol on the mean
  absolute gap error were fixed before their tPBE labels were computed. The first committee (178 training labels)
  failed: 1.44 and 1.18 kcal/mol at search end points and dynamics frames. The second committee (365 training
  labels, including labels added at the first committee's crossing points) passed: 0.22 and 0.30 kcal/mol, at test
  points inside its training range.
- **Seam rates.** With the ML energy shifted to zero mean error over the training geometries, the ML and tPBE seam
  rates agree within a factor of two: R = 0.70, 95 % nominal interval 0.53–0.94, for Fe–C distances of
  2.40–2.80 Å.

## What is in the package

| Module | What it does | Needs |
|---|---|---|
| `spin_crossing_mlp.committee` | Singlet and triplet energies from a mean model and a gap model, E_S = E_mean + Δ/2 and E_T = E_mean − Δ/2; committee mean and spread; an ASE calculator that combines several models (for example MACE models) into one surface | numpy, ASE |
| `spin_crossing_mlp.active_space` | Start orbitals of one geometry: SCF with fallbacks and a stability check, IAO-AVAS candidates (Fe 3d, C 2p, O 2p), and the choice of 12 orbitals by their character | PySCF |
| `spin_crossing_mlp.gate` | The active-space check of the paper: rejects an active orbital whose Fe 4d or Rydberg weight (at least 0.30) is larger than its Fe 3d and CO weights, and requires at least four CO π* orbitals and at least one Fe–CO σ orbital in a converged (10e,12o) active space | numpy (PySCF for real orbitals) |
| `spin_crossing_mlp.tpbe` | One CASSCF/tPBE label (energy and gradient) with the checks of the paper, and the rule that chooses between two starting orbital sets | PySCF, PySCF-forge |
| `spin_crossing_mlp.seam_walk` | A trust-region walker that searches for a minimum-energy crossing point (MECP) of any two surfaces you supply, with checkpoints and exact resume. The paper used it for the tPBE seam walks; the crossing searches on the committee surfaces used a penalty-function method that is not in the package | numpy |
| `spin_crossing_mlp.rate` | The Landau–Zener hop weight φ(g) = g P(g) and the estimator of the ratio of two seam rates, R = k_ML / k_tPBE, from frames of ML dynamics near the seam | numpy |
| `spin_crossing_mlp.descriptors` | The 55 sorted interatomic distances of an Fe(CO)5-type geometry and the Mahalanobis distance D_M from a set of training geometries | numpy |

Each module starts with a docstring that gives its equations, units and settings.

### Two choices of the 12 start orbitals

`active_space.select_by_character` has two rules:

- `rule="paper"` (default) is the rule of the own-geometry start of every label in the paper. For the triplet, this
  rule puts only 5 of the 6 occupied orbitals into the start.
- `rule="electron_count"` takes the number of occupied orbitals from the electron count, so the triplet start
  holds all 6. For the singlet, both rules pick the same 12 orbitals. With `openshell_option=3` as well, this is the
  corrected triplet start of the paper's Supporting Information.

The start only decides which CASSCF solution the optimization reaches. With either rule, run the `gate` check on the
result.

## What is not in the package

- The data, the trained MACE models and the scripts that recompute the numbers of the paper.
- The programs that ran the crossing searches, the dynamics, the training and the spin–orbit calculations on a
  computing cluster.
- The bootstrap that gives the confidence interval of R in the paper. `rate` gives the point estimate and the terms
  of each bin.
- The shared start: the fixed CASSCF orbitals from earlier work that gave the second start of every label. Each
  label of the paper is the lower usable CASSCF solution of the two starts, so the package alone gives the
  own-geometry start, not always the label value.

## Install

With conda (tested on Linux with Python 3.11 and only with the exact versions in `environment.yml`):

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

## How the code was checked

- **MECP walker.** The fast tests run `seam_walk` on three pairs of analytic surfaces whose MECP is known from an
  independent calculation: a 9-dimensional pair of quadratic surfaces, a 6-dimensional pair with a curved seam, and
  a 4-atom pair with translations and rotations removed. On each pair, the walker must report `converged` and end
  within 0.01 Å of the known MECP. Other tests stop a walk at its evaluation budget or by a crash inside `evaluate`,
  resume it from the checkpoint, and require the same final point as a walk without the stop.
- **Use in the paper.** The paper's tPBE seam walks used this walker. The first two walks, started at r = 2.45 Å
  and r = 2.51 Å, converged in 13 and 11 tPBE evaluations and ended 0.0055 Å apart (RMSD).
- **Stored results of the paper.** The slow tests recompute stored results of two labels of the paper (see Tests).
- **Fresh install.** In a new conda environment built from `environment.yml` (Linux, Python 3.11.15), the 57 fast
  tests passed in 3 seconds and the 4 slow tests passed in 687 seconds with 8 threads.

## Tests

```bash
pytest                    # 57 fast tests: numpy and ASE only, under 10 seconds
pytest --run-slow         # also the 4 PySCF regression tests: about 15 minutes on 8 cores
```

The slow tests recompute stored results of two labels of the paper (`tests/data/reference_labels.json`): the start
orbitals at the singlet and the triplet geometry must give the same SCF energy (within 1e-7 Hartree) and the same 12
orbitals, and the singlet tPBE calculation at the first geometry must give the same CASSCF and tPBE energies (within
1e-6 Hartree), the same orbital character and the same gradient norm (within 1e-5, relative). The triplet tPBE values
are stored but not recomputed. Set `OMP_NUM_THREADS=8` to match the reference calculations.

## How to cite

Please cite the paper above. GitHub shows the citation data of this repository under "Cite this repository"
(file `CITATION.cff`).

## License

MIT (see `LICENSE`).
