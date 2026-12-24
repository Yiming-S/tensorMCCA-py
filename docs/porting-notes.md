# Notes on the port from R

`tensormcca` is a translation of the R package
[tensorMCCA](https://github.com/Yiming-S/tensorMCCA) (author of the R
package: David Degras-Valabregue). It follows the R code function by function: same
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

Each item was checked by running the R package (fork `main` at commit
`3643e4b`, R 4.4.2). Every place is marked in the code with the tag `R-DIFF`
and the identifier used below (`grep -rn "R-DIFF" src`). The full comparison,
function by function, with the measured differences, is in
[mirror-report.md](mirror-report.md) (in Chinese).

### Switches

The departures that change numerical results each have a switch in
`tensormcca/_compat.py`. A switch is off by default; turned on, it gives the
behavior of the R code. The tests that compare results with R (their names
contain `matches_r`) run with all switches on, so they check the port itself:
in that mode the two packages agree to rounding errors, with the same numbers
of iterations, in every reference case where the R result is determined.

### F1. Correction of the R algorithm: the starting point of `mcca_cor`

`mcca.cor.bca` returns the best point it has seen, **starting point
included**, and assumes that the starting point satisfies the orthogonality
constraints on scores. A start obtained by rank-1 approximation need not
satisfy them when the weights are tensors of order 2 or more. If no later
point has a larger objective value (typical from the third component on), R
returns the starting point: its scores are correlated with those of the
previous components (correlations of 0.08 to 0.56 in the reference fits) and
its objective value is too large.

In this package the starting point is a candidate only if it satisfies the
constraints (switch `START`). This changes 11 of the 45 reference fits of
`mcca.cor`, all with `ortho = "score"`; in these fits the components
calculated before the first corrected one are unchanged. Bootstrap refits
with correlations and constraints on scores change accordingly. The
permutation test is not affected (its starting points are projected on the
constraints).

### D. Other departures that change numerical results

| Id | Function | R | Python (default) | Switch |
|---|---|---|---|---|
| D1 | `mcca_init_cca` | Singular values are compared to `1e-14` whatever the scale of the data. For rank-deficient data (always the case after deflation) the singular values that are zero up to rounding are kept or dropped depending on the scale of the data and on rounding; when kept they give meaningless candidates. | Singular values below `1e-8` times the largest one are dropped (the rule of `mcca.init.svd`). | `SINGULAR_VALUES` |
| D2 | `tnsr3d_rk1` | When a tensor of order 3 has a mode of dimension 2 or less, the start of the iterations is scaled by the whole vector of singular values, recycled (with a warning), instead of the first one. | The first singular value is used. Results differ from R by 1e-6 to 1e-3 in this case. | `RANK1_START` |
| D3 | `optim1d_cov`, `mcca_cov_bca_global` | When the constraints of a block are all zero, the first direction of the search space is dropped. | No constraint is applied. | `ZERO_CONSTRAINTS` |
| D4 | `optim2d_cov` | With nonzero weights on the variances and a first mode of dimension 1, the data are laid out in the wrong order. | The general formula is used. | `LAYOUT` |
| D5 | `simulate_v` | With the `"cyclical"` or `"random"` constraints and about 5 tensors or more, the sign of some vectors is the sign of a rounding error. | Such a sign is taken as positive (no switch: the R result is itself not reproducible). | |
| D6 | `mcca_cor` | The options of the CCA start (`k`, `optim`) are read from `control` instead of `control$init`. | They are read from `control["init"]`. | `CONTROL` |
| D7 | all | The rank of a matrix is decided on its columns in their order. | It is decided on a pivoted decomposition; the two rules can differ only for a column whose independent part is about `1e-7` times its norm. `kkt` uses the rule of R. | |

Singular value and eigenvalue decompositions use LAPACK where R uses
RSpectra: the results agree to rounding errors, but the arbitrary signs of
singular vectors can differ.

### E. The R code stops with an error and Python returns a result

| Id | Function | In R |
|---|---|---|
| E1 | `optim_gen_cor` | `mcca.cor` stops when a dataset has order 5 or more (R 4.3 and later). |
| E2 | `separable` | `mcca.init.svd` with objective `"cor"` stops when weights off the diagonal of `w` are zero (R 4.3 and later). |
| E3 | several | A dataset given as a vector stops `mcca.cov` and `mcca.cor` when starting weights are given, `mcca.init.random`, and `set.ortho.mat` (constraints on weights with more than one component). |
| E4 | `tnsr_rk1`, `tnsr3d_rk1` | The result is `NaN` for order 4 or more when the core of the starting decomposition is negative; `maxit = 0` stops the functions. |
| E5 | `optim2d_cov` | The special case without objective returns a list of the wrong length. |
| E6 | `mcca_cov` | With `init = "svd"`, an option `optim` in `control$init` is passed to a function without this argument. |
| E7 | `mcca_init_cca` | A dataset reduced to zero by deflation gives a subscript out of bounds. |
| E8 | `optim1d_cov` | `uniroot` stops when rounding gives the same sign at both ends of its interval. |
| E9 | `mcca_boot`, `mcca_boot_ci` | A name repeated in `target` or `type` stops the function. |
| E10 | `simulate_factor_model_*` | `n = 1` with `r > 1` stops the correlation model; a `p` that is not a list stops the functions when it has several dimensions. |
| E11 | `scale_v` | An undefined variance of the scores stops the function; Python returns zero weights. |
| E12 | several | Arguments are checked earlier (`nperm`, `nboot`, the fit passed to `permutation_test`, `kkt` and `hessian`), so an invalid value gives a clear error. |

### I. Interface

- Functions that draw random numbers have an argument `rng`.
- `parallel` is replaced by `n_jobs`; a missing `joblib` is an error.
- Indices start at 0 (modes in `control["ortho"]["cnstr"]` and in
  `call_args["ortho_cnstr"]`, `call_args["comp_order"]`, numbers in messages).
- `tnsr_vec_prod` returns a one-dimensional array when one mode is left (R: a
  one-column matrix).
- In the result of `mcca_boot_ci` the item `normal-debiased` is named
  `normal_debiased` and the attribute `"nvalid"` is an item.
- The warning of `mcca_boot` about a covariance matrix that is not positive
  semidefinite is given only when the correction is on.

The names, order and shapes of everything the functions return are otherwise
those of R.

### R behaviors that look unintended and are reproduced as they are

| R function | Behavior (same in Python) |
|---|---|
| `mcca.cov` with `ortho = "score"` | With tensor datasets, the components after the first often have a very small objective value compared with `ortho = "weight"`. |
| `optim3D.cor` | Each call makes a single pass over the three modes (the convergence test is met in the first iteration). |
| `optim1D.cov`, `optim2D.cor` | For a dataset with a mode of dimension 1 and constraints on scores, a quantity that is zero up to rounding errors is compared to `1e-14`: after the first component the weights of this dataset are kept or set to zero depending on rounding errors. |
| `optim.gen.cov` | With nonzero weights on the variances and datasets of order 4 or more, the block update is sensitive to perturbations of the order of rounding errors. |
| `separable` | With more than 3 datasets, a matrix `w` whose diagonal is free is never found separable. |
| `mcca.init.svd`, `mcca.init.cca` | Called directly, they replace a scalar `w` by a matrix of ones. The greedy search of `mcca.init.cca` (more than 5 datasets) depends on the arbitrary signs of singular vectors. With groups of datasets not linked by any weight, the SVD start of all groups but one is arbitrary. |
| `simulate.v` | With `r = 1` the option `ortho` is not set to `"none"` (the statement that should do it is a comparison). |
| `simulate.factor.model.*` | A numeric matrix given for `noise.cov` or `x.cov` is read as a vector of variances. |

All functions of the R package have a counterpart, including the five
internal functions that the package does not call (`check.solution`,
`reorient`, `tnsr.rk1.wrapper`, `tnsr.rk1.score`, `cosine.dist`, in
`tensormcca/_unused.py`). The script `simulations.functions.R`, which is not
part of the R package, is not ported.

### Where results can differ although both are right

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
