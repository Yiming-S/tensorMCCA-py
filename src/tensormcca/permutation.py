"""Permutation test for the canonical components of a fitted MCCA."""

from __future__ import annotations

import numbers

import numpy as np

from ._bca import (
    _scale_list,
    mcca_cor_bca,
    mcca_cov_bca_block,
    mcca_cov_bca_global,
    mcca_gradient_rotate,
    mcca_gradient_scale,
)
from ._utils import Bunch, as_data_list, as_rng, column, new_vmat, set_column, to_vmat
from .constraints import deflate_x, set_ortho_mat
from .core import check_arguments
from .init import mcca_init_cca, mcca_init_random, mcca_init_svd
from .tensor import tnsr_mat_prod, tnsr_rk1_mat_prod, tnsr_rk1_ortho, tnsr_vec_prod

__all__ = ["permutation_test"]

_INIT = {"cca": mcca_init_cca, "svd": mcca_init_svd, "random": mcca_init_random}


def permutation_test(x, object, nperm=100, n_jobs=None, rng=None):
    """Permutation test for nonzero canonical components.

    Tests sequentially whether the canonical components of a fitted MCCA are
    associated with a nonzero objective value (sum of canonical covariances
    or correlations), by refitting the MCCA to data whose individuals are
    permuted independently in each dataset.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets. The last axis of each array indexes the
        individuals (same number ``n`` in all datasets). A one-dimensional
        array is a dataset with a single variable.
    object : Bunch
        The result of a call to :func:`tensormcca.mcca_cov` or
        :func:`tensormcca.mcca_cor` on ``x``. It is not modified.
    nperm : int
        Number of random permutations used for the test (positive integer).
    n_jobs : int, optional
        Number of parallel jobs. ``None`` or 1: the permutations are
        processed one after the other. Any other value is passed to
        ``joblib.Parallel`` (``-1`` uses all processors), which requires the
        package ``joblib``.
    rng : None, int or numpy.random.Generator
        Random number generator or seed.

    Returns
    -------
    Bunch
        ``pval_corrected``: corrected p-values of the fitted canonical
        components (array of length ``r``).
        ``pval_uncorrected``: uncorrected p-values of the fitted canonical
        components (array of length ``r``).
        ``objective``: objective values of the original fit, one per
        canonical component (array of length ``r``).
        ``objective_perm``: objective values for all permutations and
        canonical components (array of shape ``(nperm, r)``).

    Notes
    -----
    The permutation tests are conducted sequentially over the canonical
    components. To test the first component, each dataset is permuted
    separately in its last mode (the individuals). The MCCA is then fitted to
    the permuted data with the same parameters as in ``object``, for a single
    component, and the objective value (sum of canonical covariances or
    correlations) is recorded. This is repeated ``nperm`` times.

    To test component ``l > 1``, the datasets are first deflated to remove
    the influence of the previous canonical components of the fit. Each
    deflated dataset is then permuted independently in its last mode, one
    component is calculated and its objective value is recorded. This is
    repeated ``nperm`` times.

    For each component, the uncorrected p-value is ``(1 + b) / (1 + B)``,
    where ``B`` is the number of permutations (``nperm``) and ``b`` is the
    number of permutations whose objective value is, in absolute value,
    greater than or equal to the objective value for the original data. The
    original data thus count as one of the arrangements and the p-values are
    never smaller than ``1 / (1 + B)``. The corrected p-values are the
    cumulative maxima of the uncorrected p-values: a component cannot be
    declared significant if an earlier one is not.

    One child generator per permutation is spawned from ``rng`` before the
    calculations start, and each permutation uses its own child generator.
    The results obtained with a given seed are thus the same for all values
    of ``n_jobs``.

    For large datasets, a first run with a small number of permutations
    helps choose the number of canonical components to test with a larger
    number of permutations, which reduces the computation time.

    References
    ----------
    Winkler et al. (2020). Permutation inference for canonical correlation
    analysis. NeuroImage, 220, 117065. doi:10.1016/j.neuroimage.2020.117065

    Examples
    --------
    Two datasets that share one signal:

    >>> import numpy as np
    >>> from tensormcca import mcca_cov
    >>> from tensormcca.permutation import permutation_test
    >>> rng = np.random.default_rng(1)
    >>> n = 30
    >>> signal = rng.standard_normal(n)
    >>> x = [np.outer([1, 1, 0], signal) + rng.standard_normal((3, n)),
    ...      np.outer([1, -1, 1, 0], signal) + rng.standard_normal((4, n))]
    >>> fit = mcca_cov(x, r=2, init="svd")
    >>> test = permutation_test(x, fit, nperm=19, rng=1)
    >>> test.objective_perm.shape
    (19, 2)
    """
    nperm = _check_nperm(nperm)
    if not isinstance(object, dict) or "call_args" not in object or "v" not in object:
        raise TypeError("'object' must be the result of 'mcca_cov' or 'mcca_cor'.")
    rng = as_rng(rng)

    # Numeric vectors are datasets with a single feature
    check_arguments(x)
    x = as_data_list(x)

    # Prepare MCCA
    x, xdfl, args, v = _prepare(x, object)
    r = args["r"]

    # The permutations use one random number generator each, created before
    # the calculations, which makes the results the same for all values of
    # 'n_jobs'
    children = _spawn(rng, nperm)

    # MAIN LOOP
    if n_jobs is None or n_jobs == 1:
        rhoperm = [_perm_objective(x, xdfl, args, v, child) for child in children]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as err:
            raise ImportError(
                "The package 'joblib' is required to process the permutations "
                "in parallel. Install it or leave 'n_jobs' unspecified."
            ) from err
        rhoperm = Parallel(n_jobs=n_jobs)(
            delayed(_perm_objective)(x, xdfl, args, v, child) for child in children
        )
    rhoperm = np.asarray(rhoperm, dtype=float).reshape(nperm, r)

    # p-values: the original data count as one of the (1 + nperm) arrangements
    # and ties (up to rounding errors) count as exceedances
    objective = np.array(object["objective"], dtype=float).reshape(-1)
    threshold = np.abs(objective) * (1 - 1e-10)
    count = np.sum(np.abs(rhoperm) >= threshold, axis=0).astype(float)
    # a missing objective value gives a missing p-value, as in R
    count[np.isnan(rhoperm).any(axis=0) | np.isnan(threshold)] = np.nan
    pval_uncorrected = (1 + count) / (1 + nperm)
    pval_corrected = np.maximum.accumulate(pval_uncorrected)

    return Bunch(
        pval_corrected=pval_corrected,
        pval_uncorrected=pval_uncorrected,
        objective=objective,
        objective_perm=rhoperm,
    )


def _check_nperm(nperm):
    """Number of permutations as an ``int``; error if it is not a positive integer."""
    if isinstance(nperm, (bool, np.bool_)) or not isinstance(nperm, numbers.Real):
        raise TypeError("'nperm' must be a positive integer.")
    if not np.isfinite(nperm) or nperm < 1 or nperm != np.floor(nperm):
        raise ValueError("'nperm' must be a positive integer.")
    return int(nperm)


def _spawn(rng, k):
    """Child generators of ``rng``, one per permutation."""
    if hasattr(rng, "spawn"):
        return list(rng.spawn(k))
    # NumPy < 1.25 has no Generator.spawn: seed the children with integers
    # drawn from 'rng'
    seeds = rng.integers(0, 2**63 - 1, size=k)
    return [np.random.default_rng(int(seed)) for seed in seeds]


def _prepare(x, object):
    """Prepare the refits of the MCCA to permuted data.

    Returns the centered datasets, the deflated datasets (``xdfl[l - 1]`` is
    the list of datasets used for component ``l > 0``), a copy of the
    arguments of the fit in which the orthogonality constraints on the scores
    and the starting weights follow the returned order of the components,
    and the canonical weights of the fit.
    """
    m = len(x)
    d = [xi.ndim - 1 for xi in x]

    args = dict(object["call_args"])  # the fit of the caller is left as it is
    objective_type = args["objective_type"]
    ortho = args["ortho_type"]
    ortho_cnstr = args["ortho_cnstr"]
    scope = args["scope"]
    r = int(args["r"])
    args["r"] = r
    ortho_mode = ortho_cnstr if ortho == "weight" and scope == "block" else None
    v = object["v"]

    v0 = None
    if args["init_val"] is not None:
        init_val, _ = to_vmat(args["init_val"])
        # Match the starting values with the returned order of the components
        comp_order = args.get("comp_order")
        if comp_order is None:
            comp_order = np.arange(r)
        cols = np.minimum(np.asarray(comp_order, dtype=int), init_val.shape[1] - 1)
        v0 = new_vmat(m, r)
        for l in range(r):
            for i in range(m):
                v0[i, l] = [
                    np.array(vk, dtype=float).reshape(-1) for vk in init_val[i, cols[l]]
                ]

    # Center data
    x = _center(x)

    # Rebuild orthogonality constraints on canonical scores. The constraints
    # saved in 'object' follow the order in which the components were
    # calculated, which can differ from the order in which they were returned.
    if r > 1 and ortho == "score":
        ortho_cnstr = new_vmat(m, r - 1)
        for l in range(r - 1):
            for i in range(m):
                if scope == "block":
                    score = object["block_score"][:, i, l]
                else:
                    score = object["global_score"][:, l]
                ortho_cnstr[i, l] = tnsr_vec_prod(x[i], score, d[i])
        args["ortho_cnstr"] = ortho_cnstr

    # Build deflated datasets
    # Note: deflation is not strictly needed if orthogonality constraints
    # are on weights: it's already explicitly enforced during optimization.
    # However, it helps finding better starting points.
    xdfl = []
    for l in range(1, r):
        if ortho == "weight" and scope == "block":
            cnstr = set_ortho_mat(v[:, :l], ortho_mode[:, :l, l])
            xdfl.append(
                [tnsr_mat_prod(x[i], cnstr.mat[i], cnstr.modes[i]) for i in range(m)]
            )
        elif ortho == "weight" and scope == "global":
            xdfl.append(deflate_x(x, v[:, :l], "global"))
        elif ortho == "score" and scope == "block":
            xdfl.append(deflate_x(x, ortho_cnstr[:, :l], "block"))
        else:
            xdfl.append(deflate_x(x, ortho_cnstr[:, :l], "global"))

    # Enforce scaling and orthogonality constraints on
    # initial canonical weights if provided
    if v0 is not None:
        scale_type = "norm" if objective_type == "cov" else "var"
        set_column(v0, 0, _scale_list(column(v0, 0), scale_type, scope, x))
        for l in range(1, r):
            if ortho == "weight" and scope == "block":
                cnstr = set_ortho_mat(v[:, :l], ortho_mode[:, :l, l])
                set_column(
                    v0, l, tnsr_rk1_mat_prod(column(v0, l), cnstr.mat, cnstr.modes)
                )
            elif scope == "block":
                for i in range(m):
                    v0[i, l] = _project_start(v0[i, l], ortho_cnstr[i : i + 1, :l])
            # global constraints are enforced jointly by the optimization
            # Starting values removed by the orthogonality constraints
            # are replaced by other ones that satisfy these constraints
            if scope == "block":
                for i in range(m):
                    if _nonzero(v0[i, l]):
                        continue
                    pil = [vk.size for vk in v0[i, l]]
                    if ortho == "weight":
                        v0[i, l] = [np.ones(pk) for pk in pil]
                    else:
                        v0[i, l] = _feasible_start(pil, ortho_cnstr[i : i + 1, :l])
            set_column(
                v0, l, _scale_list(column(v0, l), scale_type, scope, xdfl[l - 1])
            )
        args["init_val"] = v0

    return x, xdfl, args, v


def _center(x):
    """Center each dataset over the individuals if it is not centered."""
    out = []
    for xi in x:
        xbar = xi.mean(axis=-1, keepdims=True)
        out.append(xi - xbar if np.any(np.abs(xbar) > 1e-16) else xi)
    return out


def _nonzero(v):
    """True if a rank-1 tensor (list of vectors) has a nonzero entry."""
    return any(np.any(vk != 0) for vk in v)


# Internal functions for the starting values of one dataset under
# orthogonality constraints, given as an object array with one row ('ortho')


def _project_start(v, ortho):
    """Rank-1 tensor close to the rank-1 tensor ``v`` (list of vectors) and
    orthogonal to the tensors in ``ortho``. Zero vectors if there is none."""
    p = [np.size(vk) for vk in v]
    try:
        with np.errstate(all="ignore"):
            out = tnsr_rk1_ortho([v], ortho, 100, 1e-6)[0]
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        out = None
    if (
        out is None
        or len(out) != len(p)
        or not all(np.all(np.isfinite(vk)) for vk in out)
    ):
        out = [np.zeros(pk) for pk in p]
    return [np.asarray(vk, dtype=float).reshape(-1) for vk in out]


def _feasible_start(p, ortho):
    """Nonzero rank-1 tensor of dimensions ``p`` orthogonal to the tensors in
    ``ortho``. Zero vectors if no such tensor is found."""
    p = [int(pk) for pk in p]

    def candidates():
        yield [np.ones(pk) for pk in p]
        for j in range(int(np.prod(p))):
            idx = np.unravel_index(j, p, order="F")
            cand = [np.zeros(pk) for pk in p]
            for vk, ik in zip(cand, idx):
                vk[ik] = 1.0
            yield cand

    for v in candidates():
        v = _project_start(v, ortho)
        if _nonzero(v):
            return v
    return [np.zeros(pk) for pk in p]


def _perm_objective(x, xdfl, args, v, rng):
    """Objective values of the components refitted to one permutation of the
    data. ``rng`` is the random number generator of the permutation."""
    r = args["r"]
    n = x[0].shape[-1]
    rhoperm = np.empty(r)  # canonical correlations
    for l in range(r):
        xx = x if l == 0 else xdfl[l - 1]
        xx = [np.take(xi, rng.permutation(n), axis=-1) for xi in xx]
        rhoperm[l] = _mcca_perm(xx, args, v, l, rng)
    return rhoperm


def _mcca_perm(x, args, v, l, rng=None):
    """Objective value of component ``l`` of the MCCA fitted to permuted data.

    ``x`` holds the permuted (deflated) datasets, ``args`` the arguments
    prepared by :func:`_prepare` and ``v`` the canonical weights of the
    original fit.
    """
    m = len(x)
    objective_type = args["objective_type"]
    ortho_type = args["ortho_type"]
    scope = args["scope"]
    optim = args["optim"]
    w = args["w"]
    sweep = args["sweep"]
    maxit = args["maxit"]
    tol = args["tol"]
    init_val = args["init_val"]
    scale_type = "norm" if objective_type == "cov" else "var"
    if l == 0:
        ortho_cnstr = None
    elif ortho_type == "weight" and scope == "block":
        ortho_cnstr = None
    elif ortho_type == "weight" and scope == "global":
        ortho_cnstr = v[:, :l]
    else:
        ortho_cnstr = args["ortho_cnstr"][:, :l]
    # constraints of each dataset, as the optimization functions take them
    ortho = None
    if ortho_cnstr is not None:
        ortho = [[ortho_cnstr[i, k] for k in range(l)] for i in range(m)]

    # Initialize canonical weights
    if init_val is not None and init_val.shape[1] > l:
        v0 = column(init_val, l)
        # Already satisfies scaling & orthogonality constraints
    else:
        init_method = args["init_method"]
        init_args = dict(args["init_args"] or {})
        if init_method in ("cca", "svd"):
            init_args["w"] = w
        if init_method == "random":
            init_args["rng"] = rng
        v0 = _INIT[init_method](x, **init_args)
        # Global constraints are enforced jointly by the optimization
        if scope == "block":
            v0 = tnsr_rk1_ortho(v0, ortho_cnstr, 100, 1e-6)
        # Scale initial solution
        v0 = _scale_list(v0, scale_type, scope, x)

    # Run TMCCA
    if objective_type == "cov" and optim == "bca" and scope == "block":
        out = mcca_cov_bca_block(x, v0, w, ortho, sweep, maxit, tol, False, rng)
    elif objective_type == "cov" and optim == "bca" and scope == "global":
        out = mcca_cov_bca_global(x, v0, w, ortho, sweep, maxit, tol, False, rng)
    elif objective_type == "cor" and optim == "bca":
        out = mcca_cor_bca(x, v0, w, ortho, sweep, maxit, tol, False, rng)
    elif optim == "grad.scale":
        out = mcca_gradient_scale(x, v0, w, scale_type, scope, maxit, tol, False)
    elif optim == "grad.rotate":
        out = mcca_gradient_rotate(x, v0, w, maxit, tol, False)
    else:
        raise ValueError(
            "The optimization method of the fit must be 'bca', 'grad.scale' "
            "or 'grad.rotate'."
        )

    return float(out.objective)
