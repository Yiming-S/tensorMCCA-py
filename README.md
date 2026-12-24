# tensorMCCA-py

**Tensor-Based Multiple Canonical Correlation Analysis (Python)**

<p align="center">
  <img src="docs/cover.svg"
       alt="tensorMCCA-py: multiple canonical correlation analysis for tensor data. Dot patterns show the fitted weights of three datasets."
       width="100%">
</p>

<sub>Weights fitted by `mcca_cov` to three simulated datasets. Each dot is one
weight: its size is the magnitude, its color the sign. Every pattern is the
product of one vector per mode.</sub>

[![Python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)](https://www.python.org/)
[![License: GPL-3](https://img.shields.io/badge/license-GPL--3-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.0-orange)](pyproject.toml)
[![R original](https://img.shields.io/badge/R-tensorMCCA-yellow)](https://github.com/ddegras/tensorMCCA)

`tensormcca` finds what several datasets have in common when they are
measured on the same individuals and some of them are tensors
(multidimensional arrays), for example channels × times × frequencies for
each trial. It works on the arrays as they are, without flattening them into
long vectors.

David Degras-Valabregue (UMass Boston), Yiming Shen (UMass Boston)

**Introduction and user guide: [yiming-s.github.io/tensorMCCA-py](https://yiming-s.github.io/tensorMCCA-py/)**<br>
R version: [website](https://yiming-s.github.io/tensorMCCA/), [repository](https://github.com/Yiming-S/tensorMCCA)

It is the Python port of the R package
[tensorMCCA](https://github.com/ddegras/tensorMCCA) by David
Degras-Valabregue, and it is [checked against it](#relation-to-the-r-package) function by function.

**Contents:**
[Method](#method) ·
[Installation](#installation) ·
[Quick start](#quick-start) ·
[Your own data](#your-own-data) ·
[Main options](#main-options) ·
[Functions](#functions) ·
[Relation to the R package](#relation-to-the-r-package) ·
[Tests](#tests) ·
[Citation](#citation)

---

## Method

Dataset $i$ holds one tensor $X_{it}$ for each individual $t = 1, \dots, n$.
Its canonical weights form a rank-1 tensor, the outer product of one vector
per mode:

```math
v_i = v_{i1} \circ v_{i2} \circ \cdots \circ v_{i d_i}
```

With $X_{it}$ centered over the individuals, the canonical scores are the
inner products $s_{it} = \langle X_{it}, v_i \rangle$. The weights maximize
the weighted sum of the covariances (`mcca_cov`) or of the correlations
(`mcca_cor`) between the scores of all pairs of datasets:

```math
\max_{v_1, \dots, v_m} \; \sum_{i=1}^{m} \sum_{j=1}^{m} w_{ij} \, \frac{1}{n} \sum_{t=1}^{n} s_{it} \, s_{jt}
```

under scaling constraints: weights of norm 1 for covariances, scores of
variance 1 for correlations. Further components are calculated one at a time,
under orthogonality constraints on the scores or on the weights.

---

## Installation

Python 3.9 or later, NumPy ≥ 1.25 and SciPy ≥ 1.8.

```bash
# from GitHub
pip install git+https://github.com/Yiming-S/tensorMCCA-py.git

# from a copy of the repository
git clone https://github.com/Yiming-S/tensorMCCA-py.git
cd tensorMCCA-py
pip install .
```

The permutation test and the bootstrap can run in parallel (`n_jobs`) if
`joblib` is installed: `pip install ".[parallel]"`.

---

## Quick start

Simulate three datasets that share two factors, fit two components, test
them, and get confidence intervals for the weights.

```python
import numpy as np
import tensormcca as tm

# A matrix, a 3-way array and a 4-way array measured on the same 50
# individuals. The LAST axis of each array indexes the individuals.
sim = tm.simulate_factor_model_cov(
    n=50, p=[6, (4, 5), (3, 4, 5)], r=2, score_cov=[6, 2], noise_cov=1, rng=1
)
x = sim.x
print([xi.shape for xi in x])
# [(6, 50), (4, 5, 50), (3, 4, 5, 50)]

# 1. Fit two canonical components
fit = tm.mcca_cov(x, r=2)
print(fit.objective.round(3))
# [20.017 10.121]

# 2. Are the components real? Permutation test, corrected p-values
test = tm.permutation_test(x, fit, nperm=99, rng=1)
print(test.pval_corrected)
# [0.01 0.01]

# 3. How precise are the weights? 95% bootstrap intervals
boot = tm.mcca_boot(x, fit, target="v", nboot=100, rng=1)
ci = tm.mcca_boot_ci(boot, type="percentile")
print(ci.v[0, 0].percentile.round(3))      # dataset 0, component 0
# [[-0.196  0.292]
#  [ 0.049  0.693]
#  [-0.603 -0.31 ]
#  [ 0.4    0.746]
#  [-0.418 -0.136]
#  [-0.356 -0.047]]
```

What the fit contains:

| Item | Shape here | Meaning |
|---|---|---|
| `fit.v[i, l]` | list of vectors, one per mode | canonical weights of dataset `i`, component `l` |
| `fit.block_score` | `(50, 3, 2)` | canonical scores: individuals × datasets × components |
| `fit.global_score` | `(50, 2)` | scores averaged over the datasets |
| `fit.objective` | `(2,)` | objective values, in decreasing order |
| `fit.call_args` | dict | arguments and constraints of the fit |

The script [examples/quickstart.py](examples/quickstart.py) runs this
analysis, checks the optimality conditions, and fits correlations too. Every
function has a docstring: `help(tm.mcca_cov)`.

---

## Your own data

Pass a list with one NumPy array per dataset. The individuals (subjects,
trials, ...) must be on the **last** axis, in the same order in all datasets.
If they are on the first axis, move them:

```python
import numpy as np
import tensormcca as tm

rng = np.random.default_rng(0)
eeg = rng.standard_normal((60, 8, 50))      # 60 trials × 8 channels × 50 times
behavior = rng.standard_normal((60, 4))     # 60 trials × 4 measures

x = [np.moveaxis(eeg, 0, -1), behavior.T]
print([xi.shape for xi in x])
# [(8, 50, 60), (4, 60)]
fit = tm.mcca_cov(x, r=1)
```

- The data are centered by the functions. They are **not** scaled: with
  covariances, a dataset with large values dominates the objective. Scale the
  datasets first, or use `mcca_cor`.
- With `mcca_cor`, use many more individuals than variables. When two
  datasets have together more variables than there are individuals, the
  solutions are not unique.
- Missing values are not accepted.

---

## Main options

| Argument | Values (default first) | Choice |
|---|---|---|
| `ortho` | `"score"`, `"weight"` | Components with uncorrelated scores, or with orthogonal weights. |
| `scope` | `"block"`, `"global"` | Constraints on each dataset, or on the datasets taken together (`mcca_cov`). |
| `w` | see right | Weights of the pairs of datasets. Default: `mcca_cov` uses all pairs of distinct datasets; `mcca_cor` uses `w=1`, which also counts the variances. |
| `init` | `"cca"`, `"svd"`, `"random"`, or weights | Starting point. |
| `optim` | `"bca"`, `"grad.scale"`, `"grad.rotate"` | Block coordinate ascent, or gradient ascent. With several components the gradient methods need `ortho="weight"` and `scope="block"`; `"grad.rotate"` is for `mcca_cov` only. |
| `rng` | `None`, a seed or a `Generator` | Makes random steps reproducible. |

With tensor data and `ortho="score"`, the components after the first can have
a much smaller objective value than with `ortho="weight"`. It is worth
comparing the two.

---

## Functions

| Task | Functions |
|---|---|
| Fit | `mcca_cov`, `mcca_cor` |
| Starting point | `mcca_init_cca`, `mcca_init_svd`, `mcca_init_random` |
| Number of components | `permutation_test` |
| Confidence intervals | `mcca_boot`, `mcca_boot_ci` (basic, percentile, normal, bias-corrected normal) |
| Optimality of a fit | `kkt`, `hessian` |
| Scores, scaling, checks | `canon_scores`, `scale_v`, `check_arguments` |
| Objective | `objective_cov`, `objective_cor`, `objective_gradient` |
| Simulation | `simulate_factor_model_cov`, `simulate_factor_model_cor`, `simulate_v` |
| Tensor tools | `tnsr_vec_prod`, `tnsr_mat_prod`, `outer_prod`, `tnsr_rk1`, `tnsr3d_rk1`, `tnsr_rk1_expand`, `tnsr_rk1_nrm`, `tnsr_rk1_cp`, `hosvd` |

---

## Relation to the R package

The port follows the R code function by function: all 28 exported functions,
with the same algorithms, defaults and tolerances. The R version used is the
fork [Yiming-S/tensorMCCA](https://github.com/Yiming-S/tensorMCCA).

> [!IMPORTANT]
> **One result is corrected on purpose.** With constraints on the scores,
> `mcca.cor` in R can return its starting point even when that point violates
> the constraints; the scores of the component are then correlated with those
> of earlier components. `mcca_cor` in Python only keeps points that satisfy
> the constraints, which changes 11 of the 45 reference fits of `mcca.cor`.
> Details: [F1 in the porting notes](docs/porting-notes.md#f1-correction-of-the-r-algorithm-the-starting-point-of-mcca_cor).

A few smaller departures (rounding-dependent rules, cases where R stops with
an error) are listed in the same notes and marked `R-DIFF` in the code. Those
that change numbers have a switch that restores the R behavior. With all
switches on, 199 of the 202 reference starting points and fits agree with R
to rounding errors; in the other 3 the R result itself depends on rounding or
on arbitrary signs.

- [docs/porting-notes.md](docs/porting-notes.md): conventions and every difference from R
- [docs/mirror-report.md](docs/mirror-report.md): function-by-function comparison with measured differences (in Chinese)

**Coming from R:**

| R | Python |
|---|---|
| `mcca.cov(x, r = 2)` | `tm.mcca_cov(x, r=2)` |
| `fit$v[[2, 1]]`, `fit$block.score` | `fit.v[1, 0]`, `fit.block_score` |
| list of arrays, last dimension = individuals | the same, with NumPy arrays |
| `set.seed(1)` | argument `rng=1` |
| `parallel = TRUE` | argument `n_jobs=-1` |
| modes and components numbered from 1 | numbered from 0 |

Names are the R names with dots replaced by underscores. Option values such
as `"grad.scale"` or `"score.cov"` are unchanged. R and NumPy generate
different random numbers, so a given seed does not give the same draws.

---

## Tests

```bash
pip install ".[test]"
pytest                  # all tests
pytest -k matches_r     # only the comparisons with R
```

The tests compare the package with results calculated by the R package on
fixed datasets, and check the constraints and the optimality of the
solutions. The R results are stored in `tests/reference/` with the scripts
that produced them, so the tests do not need R.

---

## Citation

GitHub shows a ready-made reference under *Cite this repository* (from
[CITATION.cff](CITATION.cff)). Please also cite the original R package:

> Degras, D. (2024). *tensorMCCA: Tensor-Based Multiple Canonical Correlation
> Analysis.* R package version 1.0. https://github.com/ddegras/tensorMCCA

## License and credits

GPL-3, as the R package. Authors: David Degras-Valabregue and Yiming Shen. David
Degras-Valabregue is the author and maintainer of the original R package; Yiming Shen wrote the
Python port.
