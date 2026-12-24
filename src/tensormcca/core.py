"""Canonical scores, scaling of canonical weights, argument checks,
objective functions and their gradient."""

from __future__ import annotations

import numpy as np

from ._utils import (
    as_data_list,
    from_vmat,
    new_vmat,
    to_vmat,
    vkind,
    weight_matrix,
)
from .tensor import tnsr_vec_prod

__all__ = [
    "canon_scores",
    "scale_v",
    "check_arguments",
    "objective_cov",
    "objective_cor",
    "objective_gradient",
]


# ---------------------------------------------------------------------------
# Canonical scores
# ---------------------------------------------------------------------------


def _scores(x, vmat):
    """Centered scores for data in list form and weights in matrix form."""
    m = len(x)
    n = x[0].shape[-1]
    r = vmat.shape[1]
    score = np.empty((n, m, r))
    for i in range(m):
        modes = list(range(x[i].ndim - 1))
        for l in range(r):
            score[:, i, l] = tnsr_vec_prod(x[i], vmat[i, l], modes)
    score -= score.mean(axis=0, keepdims=True)
    return score


def canon_scores(x, v):
    """Canonical scores.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets. The last axis of each array indexes the
        individuals; all arrays have the same last dimension ``n``.
    v : list or object array
        Canonical weights: a list of ``m`` rank-1 tensors (one component) or
        an object array of shape ``(m, r)`` (``r`` components).

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n, m, r)``. Entry ``[t, i, l]`` is the inner product
        of the data of individual ``t`` in dataset ``i`` with the canonical
        weights ``v[i, l]``. The scores are centered: each column
        ``[:, i, l]`` has mean zero.
    """
    x = as_data_list(x)
    if vkind(v) == "tensor":
        v = [v]
    vmat, _ = to_vmat(v)
    m = len(x)
    if vmat.shape[0] != m:
        raise ValueError(
            "'v' must be a list of the same length as 'x' or an object array "
            "whose number of rows equals the length of 'x'."
        )
    n = [xi.shape[-1] for xi in x]
    if any(ni != n[0] for ni in n):
        raise ValueError("All arrays in 'x' must have the same last dimension.")
    return _scores(x, vmat)


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------


def _scale_vmat(vmat, type="norm", scope="block", x=None):
    """Scale an ``(m, r)`` object array of weights; returns a new array."""
    m, r = vmat.shape
    eps = 1e-15  # numerical tolerance for zero
    d = [len(vmat[i, 0]) for i in range(m)]
    p = [[vk.size for vk in vmat[i, 0]] for i in range(m)]
    nrmv = new_vmat(m, r)
    nrmt = np.empty((m, r))
    for i in range(m):
        for l in range(r):
            nrmv[i, l] = np.array([np.sqrt(np.sum(vk * vk)) for vk in vmat[i, l]])
            nrmt[i, l] = np.prod(nrmv[i, l])
    out = new_vmat(m, r)

    if type == "norm" and scope == "block":
        # rescale each canonical vector by its norm
        zero = nrmt < eps
        for i in range(m):
            for l in range(r):
                if zero[i, l]:
                    out[i, l] = [np.zeros(pk) for pk in p[i]]
                else:
                    out[i, l] = [vk / nk for vk, nk in zip(vmat[i, l], nrmv[i, l])]
    elif type == "norm" and scope == "global":
        # rescale each canonical tensor by the same factor
        # in a way that its canonical vectors are balanced
        sl = np.sqrt(np.mean(nrmt**2, axis=0))  # grand scaling factor
        zero = nrmt < eps
        for i in range(m):
            for l in range(r):
                if zero[i, l]:
                    out[i, l] = [np.zeros(pk) for pk in p[i]]
                else:
                    sil = (nrmt[i, l] / sl[l]) ** (1.0 / d[i]) / nrmv[i, l]
                    out[i, l] = [vk * sk for vk, sk in zip(vmat[i, l], sil)]
    else:  # type == "var"
        score = _scores(x, vmat)
        sd = np.mean(score**2, axis=0) - np.mean(score, axis=0) ** 2
        sd = np.sqrt(np.maximum(sd, 0.0))
        with np.errstate(invalid="ignore"):
            # R-DIFF E11: an undefined variance gives zero weights (the R
            # function stops with an error)
            zero = (nrmt < eps) | (sd < eps) | ~np.isfinite(sd)
        for i in range(m):
            for l in range(r):
                if zero[i, l]:
                    out[i, l] = [np.zeros(pk) for pk in p[i]]
                else:
                    sil = (nrmt[i, l] / sd[i, l]) ** (1.0 / d[i]) / nrmv[i, l]
                    out[i, l] = [vk * sk for vk, sk in zip(vmat[i, l], sil)]
    return out


def scale_v(v, type="norm", scope="block", x=None, check_args=True):
    """Scale canonical weights.

    Parameters
    ----------
    v : list or object array
        A rank-1 tensor (list of vectors), a list of ``m`` rank-1 tensors, or
        an object array of shape ``(m, r)``.
    type : {"norm", "var"}
        ``"norm"`` scales the Euclidean norm of the weights; ``"var"`` scales
        the weights so that the canonical scores have variance 1 (``x`` is
        then required).
    scope : {"block", "global"}
        Used with ``type="norm"``. ``"block"``: every canonical vector gets
        norm 1, so every canonical tensor has norm 1. ``"global"``: for each
        component, the canonical tensors are divided by the same number so
        that the mean of their squared norms over the datasets is 1, and the
        vectors of each tensor are given equal norms.
    x : list of array_like, optional
        The datasets, required for ``type="var"``.
    check_args : bool
        Check the compatibility of ``x`` and ``v``.

    Returns
    -------
    list or object array
        Scaled weights in the same form as ``v``. Canonical tensors that are
        (numerically) zero, or whose scores have zero variance when
        ``type="var"``, are returned as zero.
    """
    if type not in ("norm", "var"):
        raise ValueError("'type' must be 'norm' or 'var'.")
    if scope not in ("block", "global"):
        raise ValueError("'scope' must be 'block' or 'global'.")
    if type == "var" and x is None:
        raise ValueError("'x' is required when 'type' is 'var'.")
    vmat, kind = to_vmat(v)
    if x is not None:
        x = as_data_list(x)
        if check_args:
            check_arguments(x, vmat)
    return from_vmat(_scale_vmat(vmat, type, scope, x), kind)


# ---------------------------------------------------------------------------
# Argument checks
# ---------------------------------------------------------------------------


def check_arguments(x, v=None, w=None, **kwargs):
    """Check the arguments of the main functions of the package.

    Parameters
    ----------
    x : list of array_like
        The datasets.
    v : list or object array, optional
        Canonical weights.
    w : scalar or array_like, optional
        Objective weights.
    **kwargs
        Optional values of ``r``, ``objective``, ``scope``, ``optim`` and
        ``ortho`` whose compatibility is checked.

    Raises
    ------
    TypeError, ValueError
        If an argument is invalid. Nothing is returned otherwise.
    """
    r = kwargs.get("r")
    objective = kwargs.get("objective")
    scope = kwargs.get("scope")
    optim = kwargs.get("optim")
    ortho = kwargs.get("ortho")

    # Check argument types
    if isinstance(x, np.ndarray) and x.dtype != object:
        raise TypeError("'x' must be a list of arrays.")
    if not isinstance(x, (list, tuple, np.ndarray)):
        raise TypeError("'x' must be a list of arrays.")
    try:
        xs = [np.asarray(xi, dtype=float) for xi in x]
    except (TypeError, ValueError) as err:
        raise TypeError("Components of 'x' must be numerical arrays.") from err
    if any(xi.ndim == 0 for xi in xs):
        raise TypeError("Components of 'x' must be numerical arrays.")
    # R-DIFF E3: a vector is a dataset with one variable in all functions
    xs = [xi.reshape(1, -1) if xi.ndim == 1 else xi for xi in xs]
    if v is not None and not isinstance(v, (list, tuple, np.ndarray)):
        raise TypeError("Argument 'v' must be left unspecified (None) or be a list.")

    # Check the required number of canonical components
    if r is not None and not r > 0:
        raise ValueError("'r' must be positive.")

    # Data dimensions
    m = len(xs)
    dimx = [xi.shape for xi in xs]

    # Check that all datasets have same number of instances/individuals
    n = [dims[-1] for dims in dimx]
    if any(ni != n[0] for ni in n):
        raise ValueError(
            "All components of 'x' must have the same dimension in the last mode."
        )

    # Check that there are at least 2 datasets and 2 instances
    if m < 2:
        raise ValueError(
            "Make sure that 'x' has length at least 2 (number of datasets)."
        )
    if n[0] < 2:
        raise ValueError(
            "Make sure that the arrays in 'x' have their last dimension "
            "at least 2 (number of instances)."
        )

    # Check that the data contain no missing values or NaN
    if any(np.isnan(xi).any() for xi in xs):
        raise ValueError("The data arrays in 'x' must not contain NaN values.")

    # Check optional argument 'v'
    if v is not None and len(v) > 0:
        if vkind(v) == "tensor":
            raise ValueError(
                "If specified, 'v' must be a list of rank-1 tensors of the same "
                "length as 'x' or an object array with as many rows as the "
                "length of 'x'."
            )
        vmat, _ = to_vmat(v)
        if vmat.shape[0] != m:
            raise ValueError(
                "Argument 'v' must have its number of rows (if object array) "
                "or length (if list) equal to the length of 'x'."
            )
        for i in range(m):
            p = dimx[i][:-1]
            for l in range(vmat.shape[1]):
                vil = vmat[i, l]
                if vil is None or len(vil) != len(p):
                    raise ValueError(
                        f"Component v[{i}, {l}] must be a list of length the "
                        f"number of dimensions of x[{i}] minus 1."
                    )
                if any(vk.size != pk for vk, pk in zip(vil, p)):
                    raise ValueError(
                        f"Component v[{i}, {l}] must be a list of numerical "
                        f"vectors whose lengths match the dimensions of x[{i}] "
                        "(except the last)."
                    )
                if any(np.isnan(vk).any() for vk in vil):
                    raise ValueError(
                        "The canonical vectors in 'v' must not contain NaN values."
                    )

    # Check optional argument 'w'
    if w is not None:
        try:
            wa = np.asarray(w, dtype=float)
        except (TypeError, ValueError) as err:
            raise TypeError("'w' must be numeric.") from err
        test1 = wa.size == 1
        test2 = wa.ndim == 2 and wa.shape == (m, m)
        if not (test1 or test2):
            raise ValueError(
                "If specified, 'w' must either be a single number or a square "
                "matrix with numbers of rows and columns equal to the length "
                "of 'x' (the number of datasets)."
            )
        if not (np.all(wa >= 0) and np.any(wa > 0)):
            raise ValueError(
                "The objective weights in 'w' must be nonnegative "
                "and at least one must be positive."
            )

    # Check compatibility of optimization method and orthogonality
    # constraints for 'mcca_cov'
    test1 = objective is not None and optim is not None and r is not None
    test2 = ortho is not None or scope is not None
    if test1 and test2 and objective == "cov":
        if (
            optim in ("grad.scale", "grad.rotate")
            and r > 1
            and (ortho == "score" or scope == "global")
        ):
            raise ValueError(
                "The gradient-based methods do not support orthogonality "
                "constraints on canonical scores nor do they support global "
                "orthogonality constraints. If 'optim' is set to 'grad.scale' "
                "or 'grad.rotate', please either set 'r = 1' or set "
                "'ortho = weight' and 'scope = block'."
            )

    # Check compatibility of optimization method and orthogonality
    # constraints for 'mcca_cor'
    if test1 and ortho is not None and objective == "cor":
        if optim in ("grad.scale", "grad.rotate") and r > 1 and ortho == "score":
            raise ValueError(
                "The gradient-based methods do not support orthogonality "
                "constraints on canonical scores. If 'optim' is set to "
                "'grad.scale' or 'grad.rotate', please either set 'r = 1' "
                "or set 'ortho = weight'."
            )


# ---------------------------------------------------------------------------
# Objective functions
# ---------------------------------------------------------------------------


def objective_internal(x, v, w):
    """Weighted sum of covariances, without argument checks (internal).

    ``x`` is a list of arrays, ``v`` a list of rank-1 tensors or an object
    array of shape ``(m, r)``, ``w`` an ``m x m`` matrix. To get the sum of
    correlations the weights must first be scaled to unit score variance.
    """
    if isinstance(v, np.ndarray) and v.ndim == 2:
        vmat = v
    else:
        vmat = new_vmat(len(v), 1)
        for i in range(len(v)):
            vmat[i, 0] = v[i]
    n = x[0].shape[-1]
    score = _scores(x, vmat)
    out = 0.0
    for l in range(vmat.shape[1]):
        s = score[:, :, l]
        out += np.sum(w * (s.T @ s)) / n
    return float(out)


def objective_cov(x, v, w=None):
    """Sum of covariances between canonical scores.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets.
    v : list or object array
        Canonical weights: a list of ``m`` rank-1 tensors or an object array
        of shape ``(m, r)``.
    w : scalar or (m, m) array_like, optional
        Objective weights. By default all pairs of distinct datasets have
        weight 1 and the variances (diagonal) have weight 0. A scalar gives
        the same weight to all pairs, variances included. A matrix is
        symmetrized.

    Returns
    -------
    float
        The weighted sum, over the pairs of datasets and over the
        components, of the covariances between canonical scores. The
        covariances are calculated with denominator ``n``.
    """
    x = as_data_list(x)
    check_arguments(x, v, w)
    m = len(x)
    n = x[0].shape[-1]
    w = weight_matrix(w, m)
    vmat, _ = to_vmat(v)
    score = _scores(x, vmat)
    out = 0.0
    for l in range(vmat.shape[1]):
        s = score[:, :, l]
        out += np.sum(w * (s.T @ s)) / n
    return float(out)


def objective_cor(x, v, w=None):
    """Sum of correlations between canonical scores.

    Parameters
    ----------
    x, v, w
        See :func:`objective_cov`. A matrix ``w`` is used as given.

    Returns
    -------
    float
        The weighted sum, over the pairs of datasets and over the
        components, of the correlations between canonical scores. Datasets
        whose weights are all zero are ignored.
    """
    x = as_data_list(x)
    check_arguments(x, v, w)
    m = len(x)
    w = weight_matrix(w, m, symmetrize=False)
    vmat, _ = to_vmat(v)
    # Ignore datasets that do not contribute to the objective:
    # their scores may be constant and their correlations undefined
    keep = np.flatnonzero((w != 0).sum(axis=1) + (w != 0).sum(axis=0) > 0)
    score = _scores(x, vmat)
    wk = w[np.ix_(keep, keep)]
    out = 0.0
    for l in range(vmat.shape[1]):
        s = score[:, keep, l]
        with np.errstate(invalid="ignore", divide="ignore"):
            sd = np.sqrt(np.sum(s * s, axis=0))
            cor = (s.T @ s) / np.outer(sd, sd)
        out += np.sum(wk * cor)
    return float(out)


def objective_gradient(x, v, w):
    """Gradient of the sum of covariances with respect to the canonical vectors.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets.
    v : list or object array
        Canonical weights: a list of ``m`` rank-1 tensors or an object array
        of shape ``(m, r)``.
    w : scalar or (m, m) array_like
        Objective weights. A matrix is symmetrized.

    Returns
    -------
    list or object array
        Gradient arranged like the canonical weights: for one component, a
        list of ``m`` lists of vectors; for an object array with several
        columns, an object array of the same shape (one gradient per
        component). The data are centered in the calculation.
    """
    x = as_data_list(x)
    m = len(x)
    kind = vkind(v)
    if kind == "tensor":
        v = [v]
    vmat, _ = to_vmat(v)
    if vmat.shape[0] != m:
        raise ValueError("'v' must have one row per dataset.")
    w = weight_matrix(w, m)
    r = vmat.shape[1]
    if kind == "matrix" and r > 1:
        grad = new_vmat(m, r)
        for l in range(r):
            gl = _gradient(x, [vmat[i, l] for i in range(m)], w)
            for i in range(m):
                grad[i, l] = gl[i]
        return grad
    return _gradient(x, [vmat[i, 0] for i in range(m)], w)


def _gradient(x, v, w):
    """Gradient for one component; ``w`` is a symmetric matrix."""
    m = len(x)
    n = x[0].shape[-1]
    d = [xi.ndim - 1 for xi in x]
    tvprod = [None] * m
    score = np.zeros((n, m))
    for i in range(m):
        if d[i] == 1:
            score[:, i] = x[i].T @ v[i][0]
            continue
        tvprod[i] = []
        for k in range(d[i]):
            others = [j for j in range(d[i]) if j != k]
            tvprod[i].append(tnsr_vec_prod(x[i], [v[i][j] for j in others], others))
        score[:, i] = tvprod[i][-1].T @ v[i][-1]
    # Centering the scores is equivalent to centering the data
    score = score - score.mean(axis=0, keepdims=True)
    grad = []
    for i in range(m):
        yy = score @ ((2.0 / n) * w[:, i])
        if d[i] == 1:
            grad.append([x[i] @ yy])
        else:
            grad.append([tv @ yy for tv in tvprod[i]])
    return grad
