"""Tensor utilities: products, rank-1 tensors and rank-1 approximations."""

from __future__ import annotations

from functools import reduce

import numpy as np
import scipy.linalg as sla

from . import _compat
from ._utils import (
    Bunch,
    from_vmat,
    is_tensor,
    new_vmat,
    qr_null,
    to_vmat,
    top_svd,
    vkind,
)

__all__ = [
    "tnsr_vec_prod",
    "tnsr_mat_prod",
    "outer_prod",
    "tnsr_rk1_expand",
    "tnsr_rk1_nrm",
    "tnsr_rk1_cp",
    "tnsr_rk1",
    "tnsr3d_rk1",
    "hosvd",
]


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------


def _as_vector_list(v):
    """List of 1-D float arrays from a vector or a list of vectors."""
    if isinstance(v, np.ndarray) and v.dtype != object:
        return [v.reshape(-1).astype(float, copy=False)]
    if np.isscalar(v):
        return [np.array([v], dtype=float)]
    v = list(v)
    if len(v) > 0 and all(np.isscalar(vk) for vk in v):
        return [np.asarray(v, dtype=float)]
    return [np.asarray(vk, dtype=float).reshape(-1) for vk in v]


def tnsr_vec_prod(x, v, modes=None):
    """Tensor-vector products.

    Contracts the array ``x`` with the vectors in ``v`` along the given modes.

    Parameters
    ----------
    x : array_like
        Array with ``d`` axes.
    v : array_like or list of array_like
        A vector or a list of vectors.
    modes : int or sequence of int, optional
        Axes of ``x`` (numbered from 0) to which the vectors apply, in the
        order of ``v``. May be omitted when ``v`` has one vector per axis.

    Returns
    -------
    numpy.ndarray or float
        Array whose axes are the axes of ``x`` that were not contracted, in
        their original order; a ``float`` if all axes were contracted.

    Notes
    -----
    The R function returns a one-column matrix when a single axis is left;
    this function returns a one-dimensional array in that case.
    """
    x = np.asarray(x, dtype=float)
    v = _as_vector_list(v)
    if len(v) == 0:
        return x
    d = x.ndim
    if modes is None:
        if len(v) != d:
            raise ValueError(
                "'modes' must be specified unless 'v' has one vector per axis of 'x'."
            )
        modes = list(range(d))
    modes = [int(k) for k in np.atleast_1d(modes)]
    if len(modes) != len(v):
        raise ValueError("'v' and 'modes' must have the same length.")
    if any(k < 0 or k >= d for k in modes) or len(set(modes)) != len(modes):
        raise ValueError("'modes' must be distinct axes of 'x'.")
    # contract the highest axes first so that the remaining axis numbers hold
    order = sorted(range(len(modes)), key=lambda j: modes[j], reverse=True)
    out = x
    for j in order:
        k = modes[j]
        if v[j].size != out.shape[k]:
            raise ValueError(
                f"The vector for mode {k} has length {v[j].size} "
                f"but 'x' has dimension {out.shape[k]} in this mode."
            )
        out = np.tensordot(out, v[j], axes=([k], [0]))
    if out.ndim == 0:
        return float(out)
    return out


def tnsr_mat_prod(x, mat, modes=None):
    """Tensor-matrix products.

    Multiplies the array ``x`` by the matrices in ``mat`` along the given
    modes: in mode ``k`` each mode-``k`` fiber ``u`` of ``x`` is replaced by
    ``mat @ u``.

    Parameters
    ----------
    x : array_like
        Array with ``d`` axes (a vector is taken as a one-column matrix).
    mat : array_like or list of array_like
        A matrix or a list of matrices. The matrix for mode ``k`` must have
        as many columns as ``x`` has entries along axis ``k``.
    modes : int or sequence of int, optional
        Axes of ``x`` (numbered from 0), in the order of ``mat``. May be
        omitted when ``mat`` has one matrix per axis.

    Returns
    -------
    numpy.ndarray
        Array with the same number of axes as ``x``.
    """
    x = np.asarray(x, dtype=float)
    if isinstance(mat, np.ndarray) and mat.dtype != object:
        mat = [mat]
    mat = [np.asarray(a, dtype=float) for a in mat]
    if len(mat) == 0:
        return x
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    d = x.ndim
    if modes is None:
        if len(mat) != d:
            raise ValueError(
                "'modes' must be specified unless 'mat' has one matrix per axis of 'x'."
            )
        modes = list(range(d))
    modes = [int(k) for k in np.atleast_1d(modes)]
    if len(modes) != len(mat):
        raise ValueError("'mat' and 'modes' must have the same length.")
    for a, k in zip(mat, modes):
        if a.ndim != 2:
            raise ValueError("The elements of 'mat' must be matrices.")
        x = np.moveaxis(np.tensordot(a, x, axes=([1], [k])), 0, k)
    return x


def tnsr_rk1_mat_prod(v, mat, modes, transpose_mat=False):
    """Multiply the vectors of rank-1 tensors by matrices (internal).

    ``v`` is a rank-1 tensor (``mat`` and ``modes`` are then a list of
    matrices and a list of modes) or a list of rank-1 tensors (``mat`` and
    ``modes`` are then lists with one such element per tensor).
    """
    if is_tensor(v):
        v = [np.asarray(vk, dtype=float).reshape(-1) for vk in v]
        if isinstance(mat, np.ndarray) and mat.dtype != object:
            mat = [mat]
        modes = [int(k) for k in np.atleast_1d(modes)]
        if len(modes) != len(mat):
            raise ValueError("'mat' and 'modes' must have the same length.")
        for a, k in zip(mat, modes):
            v[k] = (a.T @ v[k]) if transpose_mat else (a @ v[k])
        return v
    m = len(v)
    if len(mat) != m or len(modes) != m:
        raise ValueError(
            "If 'v' is a list of rank-1 tensors, 'mat' and 'modes' "
            "must be lists of the same length as 'v'."
        )
    out = []
    for i in range(m):
        vi = [np.asarray(vk, dtype=float).reshape(-1) for vk in v[i]]
        for a, k in zip(mat[i], modes[i]):
            k = int(k)
            vi[k] = (a.T @ vi[k]) if transpose_mat else (a @ vi[k])
        out.append(vi)
    return out


# ---------------------------------------------------------------------------
# Rank-1 tensors
# ---------------------------------------------------------------------------


def outer_prod(v):
    """Outer product of vectors.

    Parameters
    ----------
    v : list of array_like
        Vectors ``v[0], ..., v[d-1]``.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(v[0]), ..., len(v[d-1]))`` whose entry
        ``[i_0, ..., i_{d-1}]`` is ``v[0][i_0] * ... * v[d-1][i_{d-1}]``.
    """
    if not isinstance(v, (list, tuple)):
        raise TypeError("'v' must be a list of vectors.")
    vecs = [np.asarray(vk, dtype=float).reshape(-1) for vk in v]
    return reduce(np.multiply.outer, vecs)


def outer_prod_nodim(v):
    """Vectorized outer product of vectors, in the order of R (internal)."""
    vecs = [np.asarray(vk, dtype=float).reshape(-1) for vk in v]
    if len(vecs) == 1:
        return vecs[0].copy()
    return reduce(np.multiply.outer, vecs).reshape(-1, order="F")


def tnsr_rk1_expand(v):
    """Expand rank-1 tensors from lists of vectors to arrays.

    Parameters
    ----------
    v : list
        A rank-1 tensor (list of vectors), a list of rank-1 tensors, or an
        object array of rank-1 tensors.

    Returns
    -------
    numpy.ndarray, list or object array
        The array of the rank-1 tensor, or a container of the same form as
        ``v`` holding one array per rank-1 tensor.
    """
    kind = vkind(v)
    if kind == "tensor":
        return outer_prod(v)
    vmat, _ = to_vmat(v)
    out = new_vmat(*vmat.shape)
    for i in range(vmat.shape[0]):
        for l in range(vmat.shape[1]):
            out[i, l] = outer_prod(vmat[i, l])
    return from_vmat(out, kind)


def tnsr_rk1_nrm(v, norm="block"):
    """Euclidean norms of rank-1 tensors.

    Parameters
    ----------
    v : list or object array
        A list of ``m`` rank-1 tensors or an ``(m, r)`` object array of
        rank-1 tensors.
    norm : {"block", "global"}
        ``"block"`` returns the norm of each rank-1 tensor. ``"global"``
        returns, for each column, the square root of the mean of the squared
        norms over the ``m`` tensors of the column.

    Returns
    -------
    numpy.ndarray or float
        For ``norm="block"``: an array with the form of ``v`` (length ``m``
        or shape ``(m, r)``). For ``norm="global"``: a ``float`` if ``v`` is
        a list, an array of length ``r`` otherwise.
    """
    if norm not in ("block", "global"):
        raise ValueError("'norm' must be 'block' or 'global'.")
    vmat, kind = to_vmat(v)
    m, r = vmat.shape
    out = np.empty((m, r))
    for i in range(m):
        for l in range(r):
            out[i, l] = np.prod([np.sum(vk * vk) for vk in vmat[i, l]])
    if norm == "block":
        out = np.sqrt(out)
        if kind == "matrix":
            return out
        if kind == "tensor":
            return float(out[0, 0])
        return out[:, 0]
    if kind == "matrix":
        return np.sqrt(out.mean(axis=0))
    return float(np.sqrt(out[:, 0].mean()))


def _cp(a, b):
    """Inner product of two rank-1 tensors."""
    return float(np.prod([np.sum(ak * bk) for ak, bk in zip(a, b)]))


def tnsr_rk1_cp(v1, v2=None):
    """Inner products between rank-1 tensors.

    Parameters
    ----------
    v1 : list or object array
        A list of ``m`` rank-1 tensors or an ``(m, r)`` object array.
    v2 : list or object array, optional
        Container of the same form as ``v1``.

    Returns
    -------
    numpy.ndarray
        If ``v2`` is omitted: an array of shape ``(r, r, m)`` whose entry
        ``[k, l, i]`` is the inner product of ``v1[i, k]`` and ``v1[i, l]``.
        Otherwise: an array with the form of ``v1`` holding the inner product
        of each tensor of ``v1`` with the corresponding tensor of ``v2``.
    """
    if len(v1) == 0:
        return 1.0
    a, kind = to_vmat(v1)
    m, r = a.shape
    if v2 is None:
        out = np.empty((r, r, m))
        for i in range(m):
            for k in range(r):
                for l in range(k + 1):
                    out[k, l, i] = out[l, k, i] = _cp(a[i, k], a[i, l])
        return out
    b, _ = to_vmat(v2)
    if b.shape != a.shape:
        raise ValueError("'v1' and 'v2' must have the same form.")
    out = np.empty((m, r))
    for i in range(m):
        for l in range(r):
            out[i, l] = _cp(a[i, l], b[i, l])
    if kind == "matrix":
        return out
    if kind == "tensor":
        return float(out[0, 0])
    return out[:, 0]


# ---------------------------------------------------------------------------
# Rank-1 approximations
# ---------------------------------------------------------------------------


def _norm(a):
    return float(np.sqrt(np.sum(a * a)))


def tnsr_rk1(x, scale=False, init=None, maxit=100, tol=1e-6):
    """Best rank-1 approximation of a tensor of any order.

    The approximation is calculated by alternating least squares, started
    from a rank-1 truncated higher-order SVD unless ``init`` is given.

    Parameters
    ----------
    x : array_like
        Array with ``d`` axes.
    scale : bool
        If ``True`` the vectors have unit norm. If ``False`` the outer
        product of the vectors approximates ``x`` and the vectors have equal
        norms.
    init : list of array_like, optional
        Starting vectors (arrays with more than 3 axes or exactly 3 axes).
    maxit : int
        Maximum number of iterations.
    tol : float
        Relative tolerance on the objective for convergence.

    Returns
    -------
    list of numpy.ndarray
        One vector per axis of ``x``.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        x = x.reshape(1)
    d = x.ndim
    p = x.shape

    # Trivial case: null tensor
    if not np.any(x):
        return [np.zeros(pk) for pk in p]

    # 1D case
    if d == 1:
        nrmv = _norm(x) if scale else 1.0
        return [x / nrmv]

    # 2D case
    if d == 2:
        u, s, vt = top_svd(x, 1)
        fac = 1.0 if scale else np.sqrt(s[0])
        return [u[:, 0] * fac, vt[0, :] * fac]

    # 3D case
    if d == 3:
        return tnsr3d_rk1(x, scale, init, maxit, tol)

    # Initialization
    if init is None:
        svdx = hosvd(x, 1)
        v = [f[:, 0].copy() for f in svdx["factors"]]
        core = float(np.asarray(svdx["core"]).reshape(-1)[0])
        if core < 0:  # R-DIFF E4: the R function returns NaN in this case
            v[0] = -v[0]
        if not scale:
            s = abs(core) ** (1.0 / d)  # vector balancing
            v = [vk * s for vk in v]
    else:
        v = [np.asarray(vk, dtype=float).reshape(-1) for vk in init]
        nrmv = np.array([_norm(vk) for vk in v])
        if np.any(nrmv == 0):
            v = [np.zeros(pk) for pk in p]
        else:
            if not scale:
                nrmv = nrmv / np.prod(nrmv) ** (1.0 / d)  # vector balancing
            v = [vk / nk for vk, nk in zip(v, nrmv)]
    maxit = int(maxit)
    if maxit <= 0:  # R-DIFF E4: the R function stops with an error
        return v

    objective = tnsr_vec_prod(x, v, list(range(d)))
    nrm = 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(maxit):
            objective_prev = objective
            for k in range(d):
                others = [j for j in range(d) if j != k]
                v[k] = tnsr_vec_prod(x, [v[j] for j in others], others)
                nrm = _norm(v[k])
                v[k] = v[k] / nrm
            objective = nrm**2
            if objective <= (1 + tol) * objective_prev:
                break
        if scale:
            return v
        s = nrm ** (1.0 / d)
        return [vk * s for vk in v]


def tnsr3d_rk1(x, scale=False, init=None, maxit=100, tol=1e-6):
    """Best rank-1 approximation of a tensor of order 3.

    Parameters
    ----------
    x : array_like
        Array with 3 axes.
    scale, init, maxit, tol
        See :func:`tnsr_rk1`.

    Returns
    -------
    list of numpy.ndarray
        Three vectors, one per axis of ``x``.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 3:
        raise ValueError("'x' must be an array with 3 axes.")
    p = x.shape
    if not np.any(x):
        if scale:
            return [np.full(pk, 1.0 / np.sqrt(pk)) for pk in p]
        return [np.zeros(pk) for pk in p]
    maxit = int(maxit)
    if maxit < 0:
        raise ValueError("'maxit' must be nonnegative.")

    # Initialization
    if init is None:
        # Rank-1 HOSVD
        # R-DIFF D2: the first singular value of each decomposition is used
        # below. When a matrix has a dimension of 2 or less, the R function
        # uses the whole vector of singular values, recycled over the entries
        # of the vectors (with a warning).
        mat1 = x.reshape((p[0], p[1] * p[2]), order="F")
        u, s1, vt = top_svd(mat1, min(mat1.shape))
        v1 = u[:, 0]
        mat2 = vt[0, :].reshape((p[1], p[2]), order="F")
        u2, s2, vt2 = top_svd(mat2, min(mat2.shape))
        v = [v1, u2[:, 0], vt2[0, :]]
        if not scale:
            if _compat.RANK1_START:
                # behavior of the R function: all singular values of a matrix
                # with a dimension of 2 or less, recycled over the entries
                f1 = s1 if min(mat1.shape) <= 2 else s1[:1]
                f2 = s2 if min(mat2.shape) <= 2 else s2[:1]
                size = max(f1.size, f2.size)
                fac = (np.resize(f1, size) * np.resize(f2, size)) ** (1.0 / 3)
                v = [vk * np.resize(fac, vk.size) for vk in v]
            else:
                fac = (s1[0] * s2[0]) ** (1.0 / 3)
                v = [vk * fac for vk in v]
    else:
        if len(init) != 3:
            raise ValueError("'init' must be a list of 3 vectors.")
        v = [np.asarray(vk, dtype=float).reshape(-1) for vk in init]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = [vk / _norm(vk) for vk in v]
    if maxit == 0:  # R-DIFF E4: the R function stops with an error (unless scale)
        return v

    objective = tnsr_vec_prod(x, v, [0, 1, 2])
    nrm = 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(maxit):
            objective_prev = objective
            xv = np.tensordot(x, v[2], axes=([2], [0]))  # p1 x p2
            a = xv @ v[1]
            v[0] = a / _norm(a)
            a = xv.T @ v[0]
            v[1] = a / _norm(a)
            xv = np.tensordot(v[0], x, axes=([0], [0]))  # p2 x p3
            v[2] = xv.T @ v[1]
            objective = float(np.sum(v[2] ** 2))
            nrm = np.sqrt(objective)
            v[2] = v[2] / nrm
            if objective < (1 + tol) * objective_prev:
                break
        s = 1.0 if scale else nrm ** (1.0 / 3)
        return [vk * s for vk in v]


def tnsr_rk1_ortho(v0, ortho, maxit, tol):
    """Approximate rank-1 tensors under orthogonality constraints (internal).

    Parameters
    ----------
    v0 : list of rank-1 tensors
        The ``m`` targets.
    ortho : object array of shape (m, L) or list of length m, or None
        Tensors to which the approximations must be orthogonal. Each entry
        is a rank-1 tensor or an array with the dimensions of the target.

    Returns
    -------
    list of rank-1 tensors
    """
    m = len(v0)
    v0 = [[np.asarray(vk, dtype=float).reshape(-1) for vk in vi] for vi in v0]
    if ortho is None:
        return v0
    if isinstance(ortho, np.ndarray) and ortho.dtype == object:
        omat = ortho.reshape(m, -1) if ortho.ndim == 1 else ortho
        rows = [[omat[i, l] for l in range(omat.shape[1])] for i in range(m)]
    else:
        if len(ortho) != m:
            raise ValueError("'ortho' must have one row per tensor of 'v0'.")
        rows = [[ortho[i]] for i in range(m)]
    for i in range(m):
        rows[i] = [
            outer_prod(o) if isinstance(o, (list, tuple)) else np.asarray(o, dtype=float)
            for o in rows[i]
        ]
    d = [len(vi) for vi in v0]
    v = [[vk.copy() for vk in vi] for vi in v0]

    for i in range(m):
        objective = np.inf
        cp_v0v = np.array([np.sum(a * b) for a, b in zip(v0[i], v[i])])
        cp_vv = np.array([np.sum(a * a) for a in v[i]])
        pi = [vk.size for vk in v0[i]]
        vzero = all(not np.any(vk) for vj in v for vk in vj)
        if vzero:
            continue
        for it in range(1, int(maxit) + 1):
            objective_old = objective
            for k in range(d[i]):
                # Matrix of orthogonality constraints for v(i,k)
                if d[i] == 1:
                    mik = np.column_stack([o.reshape(-1) for o in rows[i]])
                else:
                    others = [j for j in range(d[i]) if j != k]
                    mik = np.column_stack(
                        [
                            np.reshape(
                                tnsr_vec_prod(
                                    o.reshape(pi, order="F") if o.ndim == 1 else o,
                                    [v[i][j] for j in others],
                                    others,
                                ),
                                -1,
                            )
                            for o in rows[i]
                        ]
                    )
                qnull, rank = qr_null(mik)
                if rank == pi[k]:
                    v[i] = [np.zeros(pk) for pk in pi]
                    vzero = True
                    break
                if rank == 0:
                    proj = v0[i][k]
                else:
                    proj = qnull @ (qnull.T @ v0[i][k])
                with np.errstate(invalid="ignore", divide="ignore"):
                    fac = np.prod(np.delete(cp_v0v, k)) / np.prod(np.delete(cp_vv, k))
                v[i][k] = fac * proj
                cp_v0v[k] = np.sum(v0[i][k] * v[i][k])
                cp_vv[k] = np.sum(v[i][k] ** 2)
            if vzero:
                break
            objective = sum(
                float(np.sum((a - b) ** 2)) for a, b in zip(v0[i], v[i])
            )
            delta = abs(objective - objective_old)
            if it > 1 and delta <= tol * max(1.0, objective_old):
                break
    return v


# ---------------------------------------------------------------------------
# Higher-order SVD
# ---------------------------------------------------------------------------


def _left_singular_vectors(x, k):
    """Matrix with ``k`` orthonormal columns: leading left singular vectors.

    If ``k`` exceeds the rank of ``x`` the extra columns complete the first
    ones to an orthonormal set.
    """
    p = x.shape[0]
    s = np.max(np.abs(x)) if x.size else 0.0
    if s == 0:
        return np.eye(p, k)
    x = x / s  # singular vectors do not depend on the scale of the matrix
    full = k > min(x.shape)
    try:
        u = np.linalg.svd(x, full_matrices=full)[0]
    except np.linalg.LinAlgError:
        u = sla.svd(x, full_matrices=full, lapack_driver="gesvd")[0]
    return u[:, :k]


def hosvd(x, r=None):
    """Higher-order singular value decomposition (sequentially truncated).

    Parameters
    ----------
    x : array_like
        Array with ``d`` axes.
    r : int or sequence of int, optional
        Number of singular vectors to keep in each mode (recycled over the
        modes and capped by the dimensions of ``x``). All are kept by default.

    Returns
    -------
    Bunch
        ``factors``: list of ``d`` matrices with orthonormal columns
        (shape ``(p_k, r_k)``); ``core``: core array of shape
        ``(r_1, ..., r_d)``. The product of the core by the factors in all
        modes approximates ``x`` and equals ``x`` when nothing is truncated.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim <= 1:
        x = x.reshape(-1)
        p = (x.size,)
        r = [1]
    else:
        p = x.shape
    d = len(p)
    if x.ndim > 1:
        if r is None:
            r = list(p)
        else:
            r = [int(rk) for rk in np.atleast_1d(r)]
            if any(rk <= 0 for rk in r):
                raise ValueError("'r' must be positive.")
            r = [min(r[k % len(r)], p[k]) for k in range(d)]

    # Case of a vector: unit vector and Euclidean norm,
    # calculated without overflow or underflow
    if d == 1:
        s = np.max(np.abs(x)) if x.size else 0.0
        if s == 0:
            u = np.full(p[0], 1.0 / np.sqrt(p[0]))
            nrm = 0.0
        else:
            u = x / s
            nrm = np.sqrt(np.sum(u * u))
            u = u / nrm
            nrm = nrm * s
        return Bunch(factors=[u.reshape(-1, 1)], core=np.array([nrm]))

    # Sequentially truncated HOSVD: for each mode in turn, the core tensor
    # is projected on the leading left singular vectors of its unfolding
    core = x
    factors = []
    for k in range(d):
        moved = np.moveaxis(core, k, 0)
        shape = moved.shape
        unf = moved.reshape(shape[0], -1)
        u = _left_singular_vectors(unf, r[k])
        factors.append(u)
        unf = u.T @ unf
        core = np.moveaxis(unf.reshape((r[k],) + shape[1:]), 0, k)
    return Bunch(factors=factors, core=core)
