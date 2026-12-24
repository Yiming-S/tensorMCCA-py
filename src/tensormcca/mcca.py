"""Multiple canonical correlation analysis of data tensors."""

from __future__ import annotations

import numpy as np

from . import _compat
from ._bca import (
    _scale_list,
    mcca_cor_bca,
    mcca_cov_bca_block,
    mcca_cov_bca_global,
    mcca_gradient_rotate,
    mcca_gradient_scale,
)
from ._utils import (
    Bunch,
    as_data_list,
    as_rng,
    match_arg,
    new_vmat,
    to_vmat,
    vkind,
    weight_matrix,
)
from .constraints import deflate_x, set_ortho_mat, set_ortho_mode
from .core import _scores, check_arguments
from .init import mcca_init_cca, mcca_init_random, mcca_init_svd
from .tensor import tnsr_mat_prod, tnsr_rk1_mat_prod, tnsr_vec_prod

__all__ = ["mcca_cov", "mcca_cor"]

_INIT = {"cca": mcca_init_cca, "svd": mcca_init_svd, "random": mcca_init_random}


def _center(x):
    """Center each dataset over the individuals if it is not centered."""
    out = []
    for xi in x:
        xbar = xi.mean(axis=-1, keepdims=True)
        if np.any(np.abs(xbar) > 1e-16):
            xi = xi - xbar
        else:
            xi = xi.copy()
        out.append(xi)
    return out


def _init_value(init, m):
    """Starting weights given by the user, as an ``(m, L)`` object array."""
    if vkind(init) == "tensor":
        raise ValueError(
            "'init' must be a list of rank-1 tensors with one element per "
            "dataset or an object array with one row per dataset."
        )
    vmat, kind = to_vmat(init)
    if vmat.shape[0] != m:
        raise ValueError("'init' must have one element (or row) per dataset.")
    return vmat, kind


def _ortho_options(control):
    ortho = control.get("ortho") if isinstance(control, dict) else None
    if not isinstance(ortho, dict):
        return None, None
    return ortho.get("cnstr"), ortho.get("method")


def _init_options(control, names):
    init = control.get("init") if isinstance(control, dict) else None
    if not isinstance(init, dict):
        return {}
    return {name: init[name] for name in names if name in init}


def _finish(v, block_score, global_score, objective, iters, call_args, ortho_mode,
            ortho_cnstr, ortho, r):
    """Drop infeasible components, sort the others and build the result."""
    objective = np.asarray(objective, dtype=float)
    iters = np.asarray(iters, dtype=int)

    # Retain feasible solutions
    feasible = ~np.isnan(objective)
    kept = np.flatnonzero(feasible)
    if not np.all(feasible):
        objective = objective[kept]
        v = v[:, kept]
        block_score = block_score[:, :, kept]
        global_score = global_score[:, kept]
        iters = iters[kept]
        r = int(kept.size)

    # Re-order results according to objective values
    o = np.argsort(-objective, kind="stable")
    if not np.array_equal(o, np.arange(r)):
        v = v[:, o]
        block_score = block_score[:, :, o]
        global_score = global_score[:, o]
        objective = objective[o]
        iters = iters[o]

    # Make the saved constraints follow the returned order of the components
    comp_order = kept[o]
    call_args["comp_order"] = comp_order
    if ortho_mode is not None and call_args["ortho_cnstr"] is not None:
        call_args["ortho_cnstr"] = ortho_mode[:, comp_order, :][:, :, comp_order]
    call_args["r"] = r
    if ortho == "score" and r > 1:
        call_args["ortho_cnstr"] = ortho_cnstr

    return Bunch(
        v=v,
        block_score=block_score,
        global_score=global_score,
        objective=objective,
        iters=iters,
        call_args=call_args,
    )


def mcca_cov(x, r=1, w=None, scope="block", ortho="score", optim="bca", init="cca",
             maxit=1000, tol=1e-6, sweep="cyclical", control=None, verbose=False,
             rng=None):
    """Tensor multiple canonical correlation analysis: sum of covariances.

    Finds rank-1 tensors of canonical weights, one per dataset, that maximize
    the weighted sum of covariances between the canonical scores of all pairs
    of datasets, under norm constraints on the canonical weights. Further
    components are calculated one at a time under orthogonality constraints.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets. The last axis of each array indexes the
        individuals (same number ``n`` in all datasets); the other axes are
        the modes of the tensor measured on each individual. A
        one-dimensional array is a dataset with a single variable.
    r : int
        Number of canonical components. It is reduced if it exceeds the
        number of components that the constraints allow.
    w : scalar or (m, m) array_like, optional
        Objective weights of the pairs of datasets (nonnegative). By default
        all pairs of distinct datasets have weight 1 and the variances have
        weight 0. A scalar gives this weight to all pairs, variances
        included. A matrix is symmetrized.
    scope : {"block", "global"}
        Scope of the norm and orthogonality constraints. ``"block"``: each
        canonical tensor has norm 1 and the constraints apply to each
        dataset. ``"global"``: the mean over the datasets of the squared
        norms is 1 and the constraints apply to the datasets taken together.
    ortho : {"score", "weight"}
        Orthogonality between components: uncorrelated canonical scores or
        orthogonal canonical weights.
    optim : {"bca", "grad.scale", "grad.rotate"}
        Optimization method: block coordinate ascent, gradient ascent with
        retraction by scaling, or gradient ascent with retraction by
        rotation. With more than one component, the gradient methods require
        ``ortho="weight"`` and ``scope="block"``.
    init : {"cca", "svd", "random"} or canonical weights
        Initialization method, or starting weights: a list of ``m`` rank-1
        tensors used for all components, or an object array with ``m`` rows
        whose columns are used for the successive components (the last
        column is reused if there are fewer columns than components).
    maxit : int
        Maximum number of iterations per component.
    tol : float
        Relative tolerance on the objective for convergence.
    sweep : {"cyclical", "random"}
        Order in which the datasets are updated in block coordinate ascent.
    control : dict, optional
        Further options. ``control["init"]``: dict of arguments passed to the
        initialization function (``k``, ``optim``, ``maxit``, ``tol``).
        ``control["ortho"]``: dict with ``cnstr`` (modes carrying the
        orthogonality constraints on weights, numbered from 0) or ``method``
        (``"cyclical"``, ``"random"``, ``"alldim"`` or ``"maxdim"``); used
        with ``ortho="weight"`` and ``scope="block"``.
    verbose : bool
        Print the objective value at each iteration.
    rng : None, int or numpy.random.Generator
        Random number generator or seed, used by the random initialization,
        the random sweep and the random choice of constraint modes.

    Returns
    -------
    Bunch
        ``v``: canonical weights, object array of shape ``(m, r)`` whose
        entry ``[i, l]`` is a list of vectors (one per mode).
        ``block_score``: canonical scores, array of shape ``(n, m, r)``.
        ``global_score``: mean of the canonical scores over the datasets,
        array of shape ``(n, r)``.
        ``objective``: objective values of the components, sorted in
        decreasing order (array of length ``r``).
        ``iters``: numbers of iterations (array of length ``r``).
        ``call_args``: dict with the arguments of the call and the
        constraints used, including ``comp_order``, the order in which the
        returned components were calculated (numbered from 0).
    """
    control = {} if control is None else control

    # Match arguments
    scope = match_arg(scope, ("block", "global"), "scope")
    ortho = match_arg(ortho, ("score", "weight"), "ortho")
    optim = match_arg(optim, ("bca", "grad.scale", "grad.rotate"), "optim")
    sweep = match_arg(sweep, ("cyclical", "random"), "sweep")
    init_is_method = isinstance(init, str)
    if init_is_method:
        init = match_arg(init, ("cca", "svd", "random"), "init")
    rng = as_rng(rng)

    # Check arguments
    r = int(r)
    check_arguments(x, r=r, w=w, scope=scope, ortho=ortho, optim=optim,
                    v=None if init_is_method else init, objective="cov")

    # Data dimensions (vector datasets are matricized)
    x = as_data_list(x)
    m = len(x)
    d = [xi.ndim - 1 for xi in x]
    p = [xi.shape[:-1] for xi in x]
    n = x[0].shape[-1]
    if not init_is_method:
        init_val, init_kind = _init_value(init, m)

    # Objective weights
    w = weight_matrix(w, m)

    # Center data if needed
    x = _center(x)

    # Adjust number of canonical components
    pp = [int(np.prod(pi)) for pi in p]
    if ortho == "score" and scope == "block":
        r = min(n - 1, max(pp), r)
    elif ortho == "score" and scope == "global":
        r = min(n - 1, sum(pp), r)
    elif ortho == "weight" and scope == "block":
        r = min(max(pp), r)
    else:
        r = min(sum(pp), r)

    # Set orthogonality constraints
    ortho_mode = None
    ortho_cnstr = None
    if r > 1:
        if ortho == "weight" and scope == "block":
            cnstr_opt, method_opt = _ortho_options(control)
            ortho_mode = set_ortho_mode(x, r, cnstr=cnstr_opt, method=method_opt,
                                        rng=rng)
        elif ortho == "score":
            ortho_cnstr = new_vmat(m, r - 1)

    # Set up initialization parameters
    init_args = None
    if init_is_method and init == "cca":
        init_args = dict(k=None, w=w, objective="cov", scope=scope, optim=None)
        init_args.update(_init_options(control, ("k", "optim", "maxit", "tol")))
    elif init_is_method and init == "svd":
        init_args = dict(objective="cov", scope=scope)
        # R-DIFF E6: an option 'optim' is not passed on (it stops the R
        # function, whose SVD start has no such argument)
        init_args.update(_init_options(control, ("k", "maxit", "tol")))
    elif init_is_method and init == "random":
        init_args = dict(objective="cov", scope=scope)

    # Create output objects
    v = new_vmat(m, r)  # canonical weights
    block_score = np.zeros((n, m, r))  # canonical scores
    global_score = np.zeros((n, r))
    objective = np.full(r, np.nan)
    iters = np.zeros(r, dtype=int)
    call_args = dict(
        objective_type="cov", r=None, w=w, scope=scope, ortho_type=ortho,
        ortho_cnstr=None, optim=optim, init_method=None, init_args=init_args,
        init_val=None, maxit=maxit, tol=tol, sweep=sweep, control=control,
    )
    if ortho == "weight" and scope == "block" and r > 1:
        call_args["ortho_cnstr"] = ortho_mode
    if init_is_method:
        call_args["init_method"] = init
    else:
        call_args["init_val"] = init_val

    # MAIN LOOP
    for l in range(r):
        if verbose:
            print(f"\nMCCA: Component {l + 1}")

        # Copy of the data for deflating
        xl = x
        omat = None

        # Prepare orthogonality constraints and deflate data
        if l > 0:
            if ortho == "score" and scope == "block":
                for i in range(m):
                    ortho_cnstr[i, l - 1] = tnsr_vec_prod(
                        x[i], block_score[:, i, l - 1], d[i]
                    )
                xl = deflate_x(x, ortho_cnstr[:, :l], "block")
            elif ortho == "score" and scope == "global":
                for i in range(m):
                    ortho_cnstr[i, l - 1] = tnsr_vec_prod(
                        x[i], global_score[:, l - 1], d[i]
                    )
                # no deflation with global orthogonality constraints
            elif ortho == "weight" and scope == "block":
                omat = set_ortho_mat(v[:, :l], ortho_mode[:, :l, l])
                xl = [
                    tnsr_mat_prod(x[i], omat.mat[i], omat.modes[i])
                    for i in range(m)
                ]

        # Specify orthogonality constraints in optimization
        if l == 0:
            cnstr = None
        elif scope == "block" and ortho == "weight":
            cnstr = None
        elif scope == "global" and ortho == "weight":
            cnstr = [[v[i, ll] for ll in range(l)] for i in range(m)]
        else:
            cnstr = [[ortho_cnstr[i, ll] for ll in range(l)] for i in range(m)]

        # Initialize canonical weights
        if init_is_method:
            args = dict(init_args)
            if init in ("cca", "svd"):
                args["w"] = w
            if init == "random":
                args["rng"] = rng
            v0 = _INIT[init](xl, **args)
        else:
            col = min(l, init_val.shape[1] - 1)
            v0 = [[vk.copy() for vk in init_val[i, col]] for i in range(m)]
            if l > 0 and ortho == "weight" and scope == "block":
                v0 = tnsr_rk1_mat_prod(v0, omat.mat, omat.modes, transpose_mat=False)

        # Enforce scaling constraints
        v0 = _scale_list(v0, "norm", scope)

        # Run TMCCA
        if optim == "bca" and scope == "block":
            out = mcca_cov_bca_block(xl, v0, w, cnstr, sweep, maxit, tol, verbose, rng)
        elif optim == "bca" and scope == "global":
            out = mcca_cov_bca_global(xl, v0, w, cnstr, sweep, maxit, tol, verbose, rng)
        elif optim == "grad.scale":
            out = mcca_gradient_scale(xl, v0, w, "norm", scope, maxit, tol, verbose)
        else:
            out = mcca_gradient_rotate(xl, v0, w, maxit, tol, verbose)

        # Transform back canonical weights to original search space
        vl = out.v
        if l > 0 and ortho == "weight" and scope == "block":
            vl = tnsr_rk1_mat_prod(vl, omat.mat, omat.modes, transpose_mat=True)

        # Record solution
        vl = _scale_list(vl, "norm", scope)
        col = new_vmat(m, 1)
        for i in range(m):
            v[i, l] = vl[i]
            col[i, 0] = vl[i]
        score = _scores(x, col)[:, :, 0]
        block_score[:, :, l] = score
        global_score[:, l] = score.mean(axis=1)
        objective[l] = np.sum((score.T @ score) * w) / n
        iters[l] = out.iters

    return _finish(v, block_score, global_score, objective, iters, call_args,
                   ortho_mode, ortho_cnstr, ortho, r)


def mcca_cor(x, r=1, w=1, ortho="score", optim="bca", init="cca", maxit=1000,
             tol=1e-6, sweep="cyclical", control=None, verbose=False, rng=None):
    """Tensor multiple canonical correlation analysis: sum of correlations.

    Finds rank-1 tensors of canonical weights, one per dataset, that maximize
    the weighted sum of correlations between the canonical scores of all
    pairs of datasets. The canonical weights are scaled so that the canonical
    scores have variance 1. Further components are calculated one at a time
    under orthogonality constraints.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets (last axis = individuals). See :func:`mcca_cov`.
    r : int
        Number of canonical components.
    w : scalar or (m, m) array_like
        Objective weights of the pairs of datasets (nonnegative). A scalar
        gives this weight to all pairs. A matrix is symmetrized.
    ortho : {"score", "weight"}
        Orthogonality between components: uncorrelated canonical scores or
        orthogonal canonical weights. The constraints apply to each dataset.
    optim : {"bca", "grad.scale"}
        Optimization method: block coordinate ascent or gradient ascent with
        retraction by scaling. With more than one component, the gradient
        method requires ``ortho="weight"``.
    init : {"cca", "svd", "random"} or canonical weights
        Initialization method, or starting weights (see :func:`mcca_cov`).
    maxit, tol, sweep, verbose, rng
        See :func:`mcca_cov`.
    control : dict, optional
        Further options. ``control["init"]``: dict of arguments passed to the
        initialization function (``k`` and, for ``init="cca"``, ``optim``).
        ``control["ortho"]``: dict with ``cnstr`` or ``method`` (see
        :func:`mcca_cov`); used with ``ortho="weight"``.

    Returns
    -------
    Bunch
        Same items as the result of :func:`mcca_cov`. The objective values
        are weighted sums of covariances of the canonical scores, which have
        variance 1: with a scalar ``w`` they include the weights of the
        variances.
    """
    control = {} if control is None else control

    # Match arguments
    ortho = match_arg(ortho, ("score", "weight"), "ortho")
    optim = match_arg(optim, ("bca", "grad.scale"), "optim")
    init_is_method = isinstance(init, str)
    if init_is_method:
        init = match_arg(init, ("cca", "svd", "random"), "init")
    sweep = match_arg(sweep, ("cyclical", "random"), "sweep")
    rng = as_rng(rng)

    # Check arguments
    r = int(r)
    check_arguments(x, r=r, w=w, ortho=ortho, optim=optim,
                    v=None if init_is_method else init, objective="cor")

    # Data dimensions (vector datasets are matricized)
    x = as_data_list(x)
    m = len(x)
    d = [xi.ndim - 1 for xi in x]
    p = [xi.shape[:-1] for xi in x]
    n = x[0].shape[-1]
    if not init_is_method:
        init_val, init_kind = _init_value(init, m)

    # Objective weights
    w = weight_matrix(1 if w is None else w, m)

    # Center data as needed
    x = _center(x)

    # Adjust number of canonical components
    pp = [int(np.prod(pi)) for pi in p]
    r = min(n - 1, max(pp), r) if ortho == "score" else min(max(pp), r)

    # Set orthogonality constraints
    ortho_mode = None
    ortho_cnstr = None
    if r > 1:
        if ortho == "weight":
            # Set tensor modes on which constraints apply
            cnstr_opt, method_opt = _ortho_options(control)
            ortho_mode = set_ortho_mode(x, r, cnstr=cnstr_opt, method=method_opt,
                                        rng=rng)
        else:
            ortho_cnstr = new_vmat(m, r - 1)

    # Set up initialization parameters
    init_args = None
    if init_is_method and init == "cca":
        init_args = dict(k=None, w=w, objective="cor", scope="block", optim=None)
        # R-DIFF D6: the R function reads these options from 'control'
        # instead of control$init
        if _compat.CONTROL:
            if isinstance(control, dict) and control.get("init") is not None:
                init_args.update({key: control[key] for key in ("k", "optim")
                                  if key in control})
        else:
            init_args.update(_init_options(control, ("k", "optim")))
    elif init_is_method and init == "svd":
        init_args = dict(objective="cor")
        init_args.update(_init_options(control, ("k",)))
    elif init_is_method and init == "random":
        init_args = dict(objective="cor", scope="block")

    # Create output objects
    v = new_vmat(m, r)  # canonical weights
    block_score = np.zeros((n, m, r))
    global_score = np.zeros((n, r))
    objective = np.full(r, np.nan)
    iters = np.zeros(r, dtype=int)
    call_args = dict(
        objective_type="cor", r=None, w=w, scope="block", ortho_type=ortho,
        ortho_cnstr=None, optim=optim, init_method=None, init_args=init_args,
        init_val=None, maxit=maxit, tol=tol, sweep=sweep, control=control,
    )
    if ortho == "weight" and r > 1:
        call_args["ortho_cnstr"] = ortho_mode
    if init_is_method:
        call_args["init_method"] = init
    else:
        call_args["init_val"] = init_val

    # MAIN LOOP
    for l in range(r):
        if verbose:
            print(f"\nMCCA: Component {l + 1}")

        # Copy of the data for deflating
        xl = x
        omat = None

        # Prepare orthogonality constraints and deflate data
        if l > 0:
            if ortho == "score":
                for i in range(m):
                    ortho_cnstr[i, l - 1] = tnsr_vec_prod(
                        x[i], block_score[:, i, l - 1], d[i]
                    )
                xl = deflate_x(x, ortho_cnstr[:, :l], "block")
            else:
                omat = set_ortho_mat(v[:, :l], ortho_mode[:, :l, l])
                xl = [
                    tnsr_mat_prod(x[i], omat.mat[i], omat.modes[i])
                    for i in range(m)
                ]

        # Specify orthogonality constraints in optimization
        if l == 0 or ortho == "weight":
            cnstr = None
        else:
            cnstr = [[ortho_cnstr[i, ll] for ll in range(l)] for i in range(m)]

        # Initialize canonical weights
        if init_is_method:
            args = dict(init_args)
            if init in ("cca", "svd"):
                args["w"] = w
            if init == "random":
                args["rng"] = rng
            v0 = _INIT[init](xl, **args)
        else:
            col = min(l, init_val.shape[1] - 1)
            v0 = [[vk.copy() for vk in init_val[i, col]] for i in range(m)]
            if l > 0 and ortho == "weight":
                v0 = tnsr_rk1_mat_prod(v0, omat.mat, omat.modes, transpose_mat=False)

        # Enforce scaling constraints
        v0 = _scale_list(v0, "var", "block", xl)

        # Run TMCCA
        if optim == "bca":
            out = mcca_cor_bca(xl, v0, w, cnstr, sweep, maxit, tol, verbose, rng)
        else:
            out = mcca_gradient_scale(xl, v0, w, "var", "block", maxit, tol, verbose)
        objective[l] = out.objective
        block_score[:, :, l] = out.score[:, :, 0]
        global_score[:, l] = block_score[:, :, l].mean(axis=1)
        iters[l] = out.iters

        # Transform back canonical weights to original search space
        vl = out.v
        if ortho == "weight" and l > 0:
            vl = tnsr_rk1_mat_prod(vl, omat.mat, omat.modes, transpose_mat=True)
        for i in range(m):
            v[i, l] = vl[i]

    return _finish(v, block_score, global_score, objective, iters, call_args,
                   ortho_mode, ortho_cnstr, ortho, r)
