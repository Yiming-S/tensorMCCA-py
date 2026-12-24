# Notes on the port from R

`tensormcca` is a translation of the R package
[tensorMCCA](https://github.com/Yiming-S/tensorMCCA) (author of the R
package: David Degras). It follows the R code function by function: same
algorithms, same defaults, same tolerances. This page lists the conventions
of the port, the places where the Python code differs from the R code on
purpose, and how the two are compared.

## Conventions

| R | Python |
|---|---|
| `mcca.cov`, `permutation.test`, `tnsr.rk1.expand`, ... | `mcca_cov`, `permutation_test`, `tnsr_rk1_expand`, ... (dots become underscores) |
| argument `init.args`, item `block.score`, ... | `init_args`, `block_score`, ... |
| option values `"grad.scale"`, `"score.cov"`, ... | unchanged |
| list returned by a function, `fit$v` | `Bunch`: `fit.v` or `fit["v"]` |
| dataset: array whose last dimension indexes the individuals | the same: NumPy array whose **last axis** indexes the individuals |
| numeric vector of length `n` = dataset with one variable | one-dimensional array of length `n` |
| rank-1 tensor: `list` of numeric vectors | `list` of one-dimensional arrays |
| weights of one component: list of length `m` | `list` of `m` rank-1 tensors |
| weights of `r` components: `m x r` matrix of lists, `v[[i, l]]` | object array of shape `(m, r)`, `v[i, l]` |
| indices start at 1 (modes, components, datasets) | indices start at 0 |
| `set.seed()` | argument `rng` (`None`, an integer seed or a `numpy.random.Generator`) |
| `parallel = TRUE` with a registered `foreach` backend | argument `n_jobs` (uses `joblib`) |
| `stop()`, `warning()` | exceptions (`ValueError`, `TypeError`), `warnings.warn` |

Arrays are reshaped in column-major order wherever the R code relies on it
(`dim<-`, `as.vector`, `unlist`), so vectorized tensors are laid out as in R.

The random number generators of R and NumPy differ: results that depend on
random draws agree in distribution, not draw by draw. The tests compare the
two packages on the same draws, recorded in R and replayed in Python.

## Where the Python code departs from the R code

Each item was checked by running the R package (version of December 2026,
R 4.4.2).

### 1. The R code stops with an error, or its result is not determined: Python implements the intent

Fitting functions:

| R function | What happens in R | Python |
|---|---|---|
| `mcca.init.cca` | Singular values are compared to `1e-14` whatever the scale of the data. Data that are rank deficient (always the case after deflation, i.e. for the components after the first with constraints on scores) have singular values that are zero up to rounding errors; they are kept or dropped depending on the scale of the data and on rounding, and when kept they give meaningless candidates. With objective `"cor"` the results of `mcca.cor` then change with the scale of the data and from run to run. | Singular values below `1e-8` times the largest one are dropped (the rule of `mcca.init.svd`). The results do not depend on the scale of the data. |
| `tnsr3d.rk1` | When a tensor of order 3 has a mode of dimension 2 or less, the start of the iterations is scaled by the whole vector of singular values instead of the first one (with a warning about recycling). This changes the starting weights for objective `"cor"` and for the global scope. | The first singular value is used. Results can differ slightly from R in this case. |
| `optim.gen.cor` | `mcca.cor` stops with an error when a dataset has order 5 or more (canonical weights of order 4 or more). | The objective monitored is the linear form, as for orders 2 and 3. |
| `separable` | `mcca.init.svd` with objective `"cor"` stops when some weights off the diagonal of `w` are zero (R 4.3 and later). | The test is applied to all zero weights. |
| `mcca.cov`, `mcca.cor`, `mcca.init.random`, `set.ortho.mat` | A dataset given as a vector stops these functions in several cases (starting weights given by the user, random start, constraints on weights with more than one component). | A vector is a dataset with one variable everywhere. |
| `optim1D.cov`, `mcca.cov.bca.global` | When the constraints of a block are all zero, the first direction of the search space is dropped. | No constraint is applied. |
| `optim2D.cov` | With nonzero weights on the variances and a dataset whose first mode has dimension 1, the data are laid out in the wrong order. The special case with no objective returns a list of the wrong length. | The general formulas are used. |
| `tnsr.rk1` | For order 4 or more, the result is `NaN` if the core of the starting decomposition is negative. | The absolute value is used and the sign goes to the first vector. |
| `mcca.cor` | The options of the CCA start (`k`, `optim`) are read from `control` instead of `control$init`. | They are read from `control["init"]`. |
| `mcca.cov` | With `init = "svd"`, an option `optim` in `control$init` is passed to a function that does not have this argument. | The option is ignored. |

Other functions:

| R function | What happens in R | Python |
|---|---|---|
| `mcca.boot`, `mcca.boot.ci` | A name repeated in `target` or `type` stops the function. | Repeated names are accepted. |
| `mcca.boot` | The warning about a covariance matrix that is not positive semidefinite is also given when the correction is turned off. | The warning is given only when the correction is on. |
| `mcca.boot.ci` | For the canonical weights, only the intervals have the dimensions of the tensor; `bias` and `se` are plain vectors. | All have the dimensions of the tensor. |
| `simulate.v` | With the `"cyclical"` or `"random"` constraints and about 5 tensors or more, the sign of some vectors is the sign of a rounding error. | Such a sign is taken as positive. The simulated weights can then differ from those of R; both satisfy the constraints. |
| `simulate.factor.model.cor` | Stops when `n = 1` and `r > 1`. | Returns a model. |
| `simulate.factor.model.*` | A `p` that is not a list stops the functions when it has several dimensions. | It is taken as one dataset. |
| `tnsr.vec.prod` | Returns a one-column matrix when one mode is left. | Returns a one-dimensional array. |

Arguments are checked earlier in a few places (for instance `nperm`, `nboot`,
the fit passed to `permutation_test`, `kkt` and `hessian`), so that an invalid
value gives a clear error instead of a failure further on.

The internal R functions `check.solution`, `reorient`, `tnsr.rk1.wrapper`,
`tnsr.rk1.score` and `cosine.dist` are not called anywhere in the R package
and are not ported. The script `simulations.functions.R`, which is not part
of the R package, is not ported either.

### 2. The R code gives a definite result that looks unintended: Python gives the same result

These behaviors are reproduced so that the two packages agree. They are the
places to change, in both packages, if the R package is corrected.

| R function | Behavior (same in Python) |
|---|---|
| `mcca.cor.bca` | The algorithm returns the best point it has seen, **starting point included**, and the starting point need not satisfy the orthogonality constraints on scores when the weights are tensors of order 2 or more. If no later point has a larger objective value (typical from the third component on), the starting point is returned: its scores are correlated with those of the previous components and its objective value is too large. `tests/test_mcca.py::test_cor_keeps_its_start` shows a case. |
| `mcca.cov` with `ortho = "score"` | With tensor datasets, the components after the first often have a very small objective value compared with `ortho = "weight"` (the data are deflated before the next component is calculated). |
| `optim3D.cor` | Each call makes a single pass over the three modes (the convergence test is met in the first iteration). |
| `optim1D.cov`, `optim2D.cor` | For a dataset with a mode of dimension 1 and constraints on scores, a quantity that is zero up to rounding errors is compared to `1e-14`: after the first component the weights of this dataset are either kept or set to zero depending on rounding errors (R and Python can differ here). |
| `optim.gen.cov` | With nonzero weights on the variances and datasets of order 4 or more, the block update is sensitive to perturbations of the order of rounding errors. |
| `separable` | With more than 3 datasets, a matrix `w` whose diagonal is free is never found separable. |
| `mcca.init.svd`, `mcca.init.cca` | When they are called directly, a scalar `w` is replaced by a matrix of ones. The greedy search of `mcca.init.cca` (more than 5 datasets) depends on the arbitrary signs of singular vectors. |
| `mcca.init.svd` | With groups of datasets that are not linked by any weight, the start of all groups but one is arbitrary. |
| `simulate.v` | With `r = 1` the option `ortho` is not set to `"none"` (the statement that should do it is a comparison). |
| `simulate.factor.model.*` | A numeric matrix given for `noise.cov` or `x.cov` is read as a vector of variances. |

### 3. Where results can differ although both are right

- The sign of a canonical component (all datasets linked by nonzero weights
  change sign together) is arbitrary.
- Components whose objective value is zero have arbitrary weights.
- With objective `"cor"`, the solutions are not unique when two datasets have
  together more variables than there are individuals.
- Results that use random numbers agree in distribution; with the same draws
  they agree to rounding errors.

## How the port is checked

`tests/reference/*.R` run the R package on fixed datasets and write the
inputs and results to JSON files, which the Python tests read
(`tests/helpers.py`). The files are in the repository, so the tests do not
need R. To regenerate them, install the R package and run the scripts with
`Rscript`.
