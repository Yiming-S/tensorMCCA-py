"""Initialization of the canonical weights."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from . import _compat
from ._utils import (
    as_data_list,
    as_rng,
    match_arg,
    new_vmat,
    top_eigenvector,
    top_left_singular_vector,
    top_svd,
    unfold_last,
    weight_matrix,
)
from .constraints import separable
from .core import _scale_vmat, _scores, check_arguments
from .tensor import tnsr_rk1

__all__ = ["mcca_init_random", "mcca_init_svd", "mcca_init_cca"]


def _as_column(v):
    vmat = new_vmat(len(v), 1)
    for i in range(len(v)):
        vmat[i, 0] = v[i]
    return vmat


def _truncation(k, pp, n, m):
    """Truncation orders of the SVDs."""
    if k is None:
        return [min(ppi, n) for ppi in pp]
    k = [int(kk) for kk in np.atleast_1d(k)]
    if any(kk <= 0 for kk in k):
        raise ValueError("'k' must be positive.")
    return [min(k[i % len(k)], pp[i], n) for i in range(m)]


def mcca_init_random(x, objective="cov", scope="block", rng=None):
    """Random initialization of the canonical weights.

    The entries of the canonical vectors are drawn from the uniform
    distribution on ``[-1, 1]`` and the weights are scaled.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets (last axis = individuals).
    objective : {"cov", "cor"}
        ``"cov"``: the weights are scaled in norm (see ``scope``).
        ``"cor"``: the weights are scaled so that the canonical scores have
        variance 1.
    scope : {"block", "global"}
        Scope of the norm constraints when ``objective="cov"``.
    rng : None, int or numpy.random.Generator
        Random number generator or seed.

    Returns
    -------
    list
        List of ``m`` rank-1 tensors (each a list of vectors).
    """
    x = as_data_list(x)
    check_arguments(x)
    objective = match_arg(objective, ("cov", "cor"), "objective")
    scope = match_arg(scope, ("block", "global"), "scope")
    rng = as_rng(rng)
    m = len(x)
    v = [[rng.uniform(-1.0, 1.0, size=pk) for pk in xi.shape[:-1]] for xi in x]
    out = _scale_vmat(
        _as_column(v), "norm" if objective == "cov" else "var", scope, x
    )
    return [out[i, 0] for i in range(m)]


def mcca_init_svd(x, w=None, objective="cov", scope="block", k=None, maxit=100,
                  tol=1e-4):
    """Initialize the canonical weights by singular value decomposition.

    The datasets are unfolded along their last mode and stacked. The leading
    left singular vector of the stacked matrix (or the leading eigenvector of
    a matrix of weighted cross-products if the objective weights are not
    separable) is split by dataset, each part is reshaped to a tensor and
    approximated by a rank-1 tensor.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets (last axis = individuals).
    w : scalar or (m, m) array_like, optional
        Objective weights. By default all pairs of distinct datasets have
        weight 1. A scalar gives weight 1 to all pairs, variances included.
    objective : {"cov", "cor"}
        Sum of covariances or sum of correlations.
    scope : {"block", "global"}
        Scope of the norm constraints when ``objective="cov"``.
    k : int or sequence of int, optional
        Rank of the preliminary SVD of each unfolded dataset (recycled).
    maxit, tol
        Controls of the rank-1 approximations (see
        :func:`tensormcca.tnsr_rk1`).

    Returns
    -------
    list
        List of ``m`` rank-1 tensors (each a list of vectors).
    """
    x = as_data_list(x)
    m = len(x)
    check_arguments(x, w=w)
    objective = match_arg(objective, ("cov", "cor"), "objective")
    scope = match_arg(scope, ("block", "global"), "scope")
    eps = 1e-14

    # Data dimensions
    p = [xi.shape[:-1] for xi in x]
    n = x[0].shape[-1]

    # Truncation order in SVD
    pp = [int(np.prod(pi)) for pi in p]
    k = _truncation(k, pp, n, m)

    # Objective weights
    w = weight_matrix(w, m, scalar="ones")
    cumpp = np.concatenate(([0], np.cumsum(pp)))

    # Unfold data along last mode (individuals/objects), center,
    # and transform matricized data by SVD if needed
    u = [None] * m
    xmat = [None] * m
    reduce = [
        (k[i] < min(pp[i], n)) or (k[i] <= pp[i] / 2) or (objective == "cor")
        for i in range(m)
    ]
    for i in range(m):
        xi = unfold_last(x[i])
        xbar = xi.mean(axis=1)
        if np.any(np.abs(xbar) > eps):
            xi = xi - xbar[:, None]
        if reduce[i]:
            ui, di, vti = top_svd(xi, min(xi.shape))
            pos = di > max(1e-8 * di[0], 1e-14)
            u[i] = ui[:, pos]
            if objective == "cov":
                xi = vti[pos, :] * di[pos][:, None]
            else:
                xi = vti[pos, :]
        xmat[i] = xi
    nrowx = [xi.shape[0] for xi in xmat]  # numbers of rows in transformed datasets
    cumnrowx = np.concatenate(([0], np.cumsum(nrowx)))

    # Check separability of objective weights
    sepw = separable(w, objective == "cor")

    if sepw.separable:
        # Separable case: concatenate data + SVD
        a = sepw.a  # w = aa'
        if not np.all(a == a[0]):
            xmat = [a[i] * xmat[i] for i in range(m)]
        phi = top_left_singular_vector(np.vstack(xmat))
    else:
        # Nonseparable case: form pseudo-covariance matrix + EVD
        covx = np.zeros((cumnrowx[m], cumnrowx[m]))
        for i in range(m):
            ri = slice(cumnrowx[i], cumnrowx[i + 1])
            for j in range(i + 1):
                if w[i, j] == 0:
                    continue
                rj = slice(cumnrowx[j], cumnrowx[j + 1])
                covx[ri, rj] = w[i, j] * (xmat[i] @ xmat[j].T)
                if j < i:
                    covx[rj, ri] = covx[ri, rj].T
        phi = top_eigenvector(covx)

    # Map back singular/eigen-vector to original space if needed
    if any(reduce):
        parts = [phi[cumnrowx[i] : cumnrowx[i + 1]] for i in range(m)]
        for i in range(m):
            if reduce[i]:
                parts[i] = u[i] @ parts[i]
        phi = np.concatenate(parts)

    # Split eigenvector according to dataset dimensions, tensorize,
    # and perform rank-1 approximation
    covblock = objective == "cov" and scope == "block"
    v = []
    for i in range(m):
        phii = phi[cumpp[i] : cumpp[i + 1]].reshape(p[i], order="F")
        v.append(tnsr_rk1(phii, scale=covblock, maxit=maxit, tol=tol))

    # Scale canonical weights
    if objective == "cor":
        out = _scale_vmat(_as_column(v), "var", "block", x)
        v = [out[i, 0] for i in range(m)]
    elif scope == "global":
        out = _scale_vmat(_as_column(v), "norm", "global")
        v = [out[i, 0] for i in range(m)]
    return v


def mcca_init_cca(x, w=None, objective="cov", scope="block", k=None, optim=None,
                  maxit=100, tol=1e-4):
    """Initialize the canonical weights by pairwise canonical correlation
    analysis.

    For each pair of datasets with a positive objective weight, the first
    pair of canonical vectors of the unfolded datasets is calculated and
    approximated by rank-1 tensors. This gives ``m`` candidate canonical
    tensors per dataset; the combination of candidates (one per dataset)
    with the largest objective value is selected.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets (last axis = individuals).
    w : scalar or (m, m) array_like, optional
        Objective weights. By default all pairs of distinct datasets have
        weight 1. A scalar gives weight 1 to all pairs, variances included.
    objective : {"cov", "cor"}
        Sum of covariances or sum of correlations.
    scope : {"block", "global"}
        Scope of the norm constraints when ``objective="cov"``.
        ``objective="cor"`` requires ``scope="block"``.
    k : int or sequence of int, optional
        Rank of the preliminary SVD of each unfolded dataset (recycled).
    optim : {"exact", "greedy"}, optional
        Search for the best combination of candidates: exhaustive or greedy.
        By default the search is exhaustive for up to 5 datasets.
    maxit, tol
        Controls of the rank-1 approximations (see
        :func:`tensormcca.tnsr_rk1`).

    Returns
    -------
    list
        List of ``m`` rank-1 tensors (each a list of vectors).
    """
    x = as_data_list(x)
    m = len(x)

    # Check arguments x and w
    check_arguments(x, w=w)
    eps = 1e-14

    # Scaling constraints
    objective = match_arg(objective, ("cov", "cor"), "objective")
    scope = match_arg(scope, ("block", "global"), "scope")
    if objective == "cor" and scope == "global":
        raise ValueError(
            "Argument values 'objective = cor' and 'scope = global' are incompatible."
        )

    # Data dimensions
    p = [xi.shape[:-1] for xi in x]
    d = [len(pi) for pi in p]
    pp = [int(np.prod(pi)) for pi in p]
    n = x[0].shape[-1]

    # Reshape and center data
    xmat = []
    xc = []
    for i in range(m):
        xi = unfold_last(x[i])
        xbar = xi.mean(axis=1)
        if np.any(np.abs(xbar) > 1e-16):
            xi = xi - xbar[:, None]
        xmat.append(xi)
        xc.append(xi.reshape(x[i].shape, order="F"))

    # Search method in combinatorial optimization
    if optim is None:
        optim = "exact" if m <= 5 else "greedy"
    else:
        optim = match_arg(optim, ("exact", "greedy"), "optim")

    # Truncation order in SVD
    k = _truncation(k, pp, n, m)

    # Objective weights
    w = weight_matrix(w, m, scalar="ones")

    # Calculate truncated SVD of each unfolded dataset
    # if necessary or computationally efficient
    ux = [None] * m
    vx = [None] * m
    reduce = [
        (k[i] < min(pp[i], n))
        or (k[i] <= pp[i] / 2)
        or (objective == "cor")
        or (w[i, i] > 0)
        for i in range(m)
    ]
    for i in range(m):
        if not reduce[i]:
            continue
        ui, di, vti = top_svd(xmat[i], k[i])
        # R-DIFF D1 (see docs/porting-notes.md).
        # Singular values that are numerically zero are dropped. The R
        # function compares them to 1e-14 whatever the scale of the data;
        # the rule of mcca_init_svd (relative to the largest one) is used
        # here so that the result does not depend on rounding errors
        if _compat.SINGULAR_VALUES:
            pos = di > eps
        else:
            pos = di > max(1e-8 * di[0], eps) if di.size else np.zeros(0, dtype=bool)
        if not np.all(pos):
            k[i] = int(np.sum(pos))
            ui, di, vti = ui[:, pos], di[pos], vti[pos, :]
        if objective == "cov":
            ux[i] = ui
            vx[i] = vti * di[:, None]
        else:
            ux[i] = ui / di[None, :]
            vx[i] = vti

    # Calculate CCA for each pair of datasets. a[i][:, j] is the first left
    # canonical vector associated to Xi Xj'; for j > i, a[j][:, i] is the
    # first right canonical vector associated to Xi Xj'
    a = [np.zeros((ppi, m)) for ppi in pp]
    for i in range(m):
        xi = vx[i] if reduce[i] else xmat[i]
        for j in range(i + 1):
            if w[i, j] == 0:
                continue
            if (reduce[i] and k[i] == 0) or (reduce[j] and k[j] == 0):
                continue  # R-DIFF E7: a dataset is zero, its candidates stay zero
            if i == j:
                a[i][:, i] = ux[i][:, 0]
                continue
            xj = vx[j] if reduce[j] else xmat[j]
            uij, _, vtij = top_svd(xi @ xj.T, 1)
            a[i][:, j] = ux[i] @ uij[:, 0] if reduce[i] else uij[:, 0]
            a[j][:, i] = ux[j] @ vtij[0, :] if reduce[j] else vtij[0, :]

    # Approximate long canonical vectors by rank-1 tensors
    v = new_vmat(m, m)
    covblock = objective == "cov" and scope == "block"
    for i in range(m):
        for j in range(m):
            aij = a[i][:, j].reshape(p[i], order="F")
            v[i, j] = tnsr_rk1(aij, scale=covblock, maxit=maxit, tol=tol)

    # Scale canonical tensors if needed
    if objective == "cor":
        v = _scale_vmat(v, "var", "block", xc)

    # Find best combination of canonical vectors across datasets
    score = _scores(xc, v)
    if optim == "exact":
        best = optim_combn_exact(score, w)
    else:
        best = optim_combn_greedy(score, w)
    v = [[vk.copy() for vk in v[i, best["idx"][i]]] for i in range(m)]
    for i in range(m):
        if best["sign"][i] == -1:
            v[i][0] = -v[i][0]

    # Case: maximize sum of covariances with global norm constraint
    if objective == "cov" and scope == "global":
        score = _scores(xc, _as_column(v))[:, :, 0]
        cov = (score.T @ score) / (n - 1)
        s = np.sqrt(m) * top_eigenvector(w * cov)
        sgns = np.sign(s)
        for i in range(m):
            if d[i] <= 1:
                si = np.array([s[i]])
            else:
                si = np.full(d[i], abs(s[i]) ** (1.0 / d[i]))
                si[0] = si[0] * sgns[i]
            v[i] = [vk * sk for vk, sk in zip(v[i], si)]
    return v


# ---------------------------------------------------------------------------
# Combinatorial search for the best combination of candidates
# ---------------------------------------------------------------------------


def _which_max_f(a):
    """Position of the first maximum in column-major order, ignoring NaN."""
    flat = a.reshape(-1, order="F")
    if np.all(np.isnan(flat)):
        raise FloatingPointError("No candidate canonical weights could be compared.")
    return np.unravel_index(int(np.nanargmax(flat)), a.shape, order="F")


def optim_combn_exact(score, w):
    """Exhaustive search of the best combination of candidates and signs.

    ``score`` has shape ``(n, m, m)``: ``score[:, i, j]`` are the scores of
    candidate ``j`` of dataset ``i``. Returns the selected candidate of each
    dataset (``idx``) and its sign (``sign``). The sign of the first dataset
    is fixed.
    """
    n, m = score.shape[0], score.shape[1]
    shape = (m,) + (2 * m,) * (m - 1)
    objective = np.zeros(shape)

    def expand(arr, axes):
        """Reshape ``arr`` to broadcast along ``axes`` of ``objective``."""
        new = [1] * m
        for ax, size in zip(axes, arr.shape):
            new[ax] = size
        return arr.reshape(new)

    for i in range(m):
        for j in range(i, m):
            if w[i, j] == 0:
                continue
            if i == 0 and j == 0:
                cp = (w[0, 0] / n) * np.sum(score[:, 0, :] ** 2, axis=0)
            elif i == 0:
                cp = (w[i, j] / n) * (score[:, i, :].T @ score[:, j, :])
                cp = np.hstack([cp, -cp])
            elif i == j:
                cp = (w[i, j] / n) * np.sum(score[:, i, :] ** 2, axis=0)
                cp = np.concatenate([cp, cp])
            else:
                cp = (w[i, j] / n) * (score[:, i, :].T @ score[:, j, :])
                cp = np.hstack([cp, -cp])
                cp = np.vstack([cp, -cp])
            if i == j:
                objective = objective + expand(cp, (i,))
            else:
                # the pair counts twice: w[i, j] and w[j, i]
                objective = objective + 2.0 * expand(cp, (i, j))

    idx = np.array(_which_max_f(objective))
    return {
        "idx": np.where(idx < m, idx, idx - m).astype(int),
        "sign": np.where(idx < m, 1, -1).astype(int),
    }


def optim_combn_greedy(score, w):
    """Greedy search of the best combination of candidates and signs."""
    n, m = score.shape[0], score.shape[1]

    # Simpler case m = 2
    if m == 2:
        a = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                a[i, j] = (
                    w[0, 0] * np.sum(score[:, 0, i] * score[:, 0, i])
                    + w[0, 1] * np.sum(score[:, 0, i] * score[:, 1, j])
                    + w[1, 0] * np.sum(score[:, 1, j] * score[:, 0, i])
                    + w[1, 1] * np.sum(score[:, 1, j] * score[:, 1, j])
                )
        idx = _which_max_f(a)
        return {
            "idx": np.array(idx, dtype=int),
            "sign": np.array([1, 1]),
            "objective": a[idx] / n,
        }

    # Cross-products between scores
    score = score.copy()
    for i in range(m):
        for j in range(m):
            if w[i, j] == 0:
                score[:, i, j] = np.nan
    cp = np.full((m, m, m, m), np.nan)
    for i in range(m):
        for j in range(i, m):
            if w[i, j] == 0:
                continue
            if i == j:
                mat = np.full((m, m), np.nan)
                np.fill_diagonal(mat, w[i, i] * np.sum(score[:, i, :] ** 2, axis=0))
                cp[:, :, i, i] = mat
            else:
                cp[:, :, i, j] = w[i, j] * (score[:, i, :].T @ score[:, j, :])

    # Greedy search
    idx_best = -np.ones(m, dtype=int)
    cpcopy = cp.copy()
    while not np.all(idx_best >= 0):
        idx = _which_max_f(cp)
        item = idx[0:2]
        dset = idx[2:4]
        cp[:, :, dset[0], dset[1]] = np.nan
        for it, ds in zip(item, dset):
            mask = np.ones(m, dtype=bool)
            mask[it] = False
            cp[mask, :, ds, :] = np.nan
            cp[:, mask, :, ds] = np.nan
        for it, ds in zip(item, dset):
            if idx_best[ds] < 0:
                idx_best[ds] = it
    cp = np.nan_to_num(cpcopy, nan=0.0)

    objective = np.empty((m, m))
    for i in range(m):
        for j in range(i, m):
            objective[i, j] = objective[j, i] = cp[idx_best[i], idx_best[j], i, j]
    objective_best = objective_sum = float(np.sum(objective))
    sign_best = np.ones(m, dtype=int)

    # Check if sign flips can improve objective
    others = list(range(1, m))
    for size in range(1, m):
        for flip in combinations(others, size):
            flip = list(flip)
            keep = [i for i in range(m) if i not in flip]
            objective_tmp = objective_sum - 4.0 * float(
                np.sum(objective[np.ix_(flip, keep)])
            )
            if objective_tmp > objective_best:
                objective_best = objective_tmp
                sign_best = np.ones(m, dtype=int)
                sign_best[flip] = -1

    return {"idx": idx_best, "sign": sign_best, "objective": objective_best}
