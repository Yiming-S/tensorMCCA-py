# tensorMCCA-py

Tensor-based multiple canonical correlation analysis in Python.

`tensormcca` is a Python port of the R package
[tensorMCCA](https://github.com/Yiming-S/tensorMCCA), written by David Degras.
It analyzes several data tensors (multidimensional arrays) measured on the
same individuals: it finds rank-1 tensors of canonical weights such that the
sum of covariances or correlations between the canonical scores of all pairs
of datasets is maximal. Scaling and orthogonality constraints can be imposed
on the canonical weights or on the canonical scores. The package has several
initialization methods (CCA, SVD, random) and optimization methods (block
coordinate ascent, gradient ascent with retraction by scaling or by
rotation), permutation tests to choose the number of canonical components,
and bootstrap confidence intervals (basic, percentile, normal).

The port follows the R code function by function, with the same algorithms,
defaults and tolerances, and is checked against the R package: on the same
data the two give the same results up to rounding errors. The differences
that were made on purpose are listed in [docs/porting-notes.md](docs/porting-notes.md);
one of them corrects the algorithm of `mcca.cor` (the solutions returned
satisfy the orthogonality constraints).

## Installation

Python 3.9 or later, with NumPy and SciPy. From a copy of this repository:

```
pip install .
```

or directly from GitHub:

```
pip install git+https://github.com/Yiming-S/tensorMCCA-py.git
```

Parallel execution of the permutation tests and of the bootstrap needs
`joblib` (`pip install ".[parallel]"`).

## Example

```python
import numpy as np
import tensormcca as tm

# Simulate three datasets measured on the same 50 individuals
# (a matrix, a 3-way array and a 4-way array) that share 2 factors.
# The last axis of each array indexes the individuals.
sim = tm.simulate_factor_model_cov(
    n=50, p=[6, (4, 5), (3, 4, 5)], r=2, score_cov=[6, 2], noise_cov=1, rng=1
)
x = sim.x

# Tensor MCCA with two canonical components
fit = tm.mcca_cov(x, r=2)
fit.objective      # sums of covariances between canonical scores
fit.v[1, 0]        # canonical weights of dataset 1, component 0 (one vector per mode)

# Permutation test for the number of canonical components
test = tm.permutation_test(x, fit, nperm=99, rng=1)
test.pval_corrected

# Bootstrap confidence intervals for the canonical weights
boot = tm.mcca_boot(x, fit, target="v", nboot=100, rng=1)
ci = tm.mcca_boot_ci(boot, type="percentile")
ci.v[0, 0].percentile   # dataset 0, component 0: lower and upper bounds
```

The script [examples/quickstart.py](examples/quickstart.py) runs this
analysis and prints the results. Every function has a docstring:
`help(tm.mcca_cov)`.

## Coming from R

| R | Python |
|---|---|
| `mcca.cov(x, r = 2)` | `tm.mcca_cov(x, r=2)` |
| `fit$v[[2, 1]]`, `fit$block.score` | `fit.v[1, 0]`, `fit.block_score` |
| `x`: list of arrays, last dimension = individuals | the same: list of NumPy arrays, last axis = individuals |
| `set.seed(1)` | argument `rng=1` |
| `parallel = TRUE` | argument `n_jobs=-1` |
| modes and components numbered from 1 | numbered from 0 |

Names are the R names with dots replaced by underscores; option values such
as `"grad.scale"` or `"score.cov"` are unchanged.

## Functions

- MCCA optimization: `mcca_cov`, `mcca_cor`
- Initialization: `mcca_init_cca`, `mcca_init_svd`, `mcca_init_random`
- Permutation tests: `permutation_test`
- Bootstrap confidence intervals: `mcca_boot`, `mcca_boot_ci`
- Optimality diagnostics: `kkt`, `hessian`
- Objective functions: `objective_cov`, `objective_cor`, `objective_gradient`
- Canonical scores and scaling: `canon_scores`, `scale_v`, `check_arguments`
- Model simulation: `simulate_factor_model_cov`, `simulate_factor_model_cor`, `simulate_v`
- Tensor utilities: `tnsr_vec_prod`, `tnsr_mat_prod`, `outer_prod`,
  `tnsr_rk1_expand`, `tnsr_rk1_nrm`, `tnsr_rk1_cp`, `tnsr_rk1`, `tnsr3d_rk1`, `hosvd`

## Tests

```
pip install ".[test]"
pytest
```

The tests compare the package with results calculated by the R package on
fixed datasets, stored in `tests/reference/`. They do not need R. The R
scripts that produced these results are in the same folder.

## License and credits

GPL-3, as the R package. The methods and the original R code are by David
Degras; this port is by Yiming Shen.
