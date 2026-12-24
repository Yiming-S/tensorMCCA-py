"""Orthogonality constraints, deflation and separability of the objective
weights (internal functions)."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ._utils import Bunch, as_rng, match_arg, qr_null, qr_range, unfold_last
from .tensor import outer_prod_nodim


def set_ortho_mode(x, r, cnstr=None, method=None, rng=None):
    """Choose the modes that carry the orthogonality constraints on weights.

    Parameters
    ----------
    x : list of numpy.ndarray
        The ``m`` datasets.
    r : int
        Number of canonical components.
    cnstr : int or sequence of int, optional
        Mode (numbered from 0) carrying the constraints in every dataset, or
        one mode per dataset.
    method : {"cyclical", "random", "alldim", "maxdim"}, optional
        Used when ``cnstr`` is not given. ``"cyclical"``: the modes are used
        in turn over the pairs of components. ``"random"``: the mode is drawn
        at random for each pair. ``"alldim"``: all modes carry the
        constraints. ``"maxdim"``: the mode of largest dimension.

    Returns
    -------
    numpy.ndarray
        Object array of shape ``(m, r, r)``. Entry ``[i, k, l]`` is an
        integer array with the modes of dataset ``i`` in which the canonical
        vectors of components ``k`` and ``l`` are orthogonal (``None`` on the
        diagonal).
    """
    if r < 1:
        raise ValueError("'r' must be at least 1.")
    r = int(r)
    method = match_arg(method, ("cyclical", "random", "alldim", "maxdim"), "method")
    m = len(x)
    p = [xi.shape[:-1] for xi in x]
    d = [len(pi) for pi in p]
    ortho_mode = np.empty((m, r, r), dtype=object)
    if r == 1:
        return ortho_mode

    if cnstr is not None:
        cnstr = [int(c) for c in np.atleast_1d(cnstr)]
        if len(cnstr) not in (1, m):
            raise ValueError(
                "'cnstr' must be a single integer or a sequence of integers "
                "with same length as 'x'."
            )
        cnstr = [cnstr[i % len(cnstr)] for i in range(m)]
        if not all(0 <= c < di for c, di in zip(cnstr, d)):
            raise ValueError(
                "The values in 'cnstr' must be nonnegative integers less than "
                "the number of modes in the corresponding component of 'x' "
                "(modes are numbered from 0)."
            )
        for i in range(m):
            for k in range(r):
                for l in range(r):
                    if k != l:
                        ortho_mode[i, k, l] = np.array([cnstr[i]])
    elif method in ("cyclical", "random"):
        # pairs (k, l), k < l, in the column-major order of R's upper.tri()
        pairs = [(k, l) for l in range(r) for k in range(l)]
        npairs = len(pairs)
        rng = as_rng(rng) if method == "random" else None
        for i in range(m):
            if method == "cyclical":
                vals = [j % d[i] for j in range(npairs)]
            else:
                vals = rng.integers(0, d[i], size=npairs)
            for (k, l), val in zip(pairs, vals):
                ortho_mode[i, k, l] = np.array([int(val)])
                ortho_mode[i, l, k] = np.array([int(val)])
    else:
        for i in range(m):
            if method == "alldim":
                vals = np.arange(d[i])
            else:
                vals = np.array([int(np.argmax(p[i]))])
            for k in range(r):
                for l in range(r):
                    if k != l:
                        ortho_mode[i, k, l] = vals.copy()
    return ortho_mode


def set_ortho_mat(v, modes):
    """Bases of the spaces orthogonal to previous canonical vectors.

    Parameters
    ----------
    v : object array of shape (m, L)
        Canonical weights of the ``L`` previous components.
    modes : object array of shape (m, L)
        ``modes[i, l]`` holds the modes of dataset ``i`` in which the new
        canonical vectors must be orthogonal to those of component ``l``.

    Returns
    -------
    Bunch
        ``mat``: for each dataset, a list of matrices with orthonormal rows;
        ``modes``: for each dataset, the modes of these matrices; ``vzero``:
        for each dataset, whether the constraints leave only the zero vector
        in some mode.
    """
    m = v.shape[0]
    ortho_mat, out_modes = [], []
    vzero = np.zeros(m, dtype=bool)
    for i in range(m):
        di = len(v[i, 0])
        mats = [None] * di
        for k in range(di):
            idx = [
                l
                for l in range(v.shape[1])
                if modes[i, l] is not None and k in np.atleast_1d(modes[i, l])
            ]
            if len(idx) == 0:
                continue
            vik = np.column_stack([v[i, l][k] for l in idx])
            pik = vik.shape[0]
            qnull, rik = qr_null(vik)
            if 0 < rik < pik:
                mats[k] = qnull.T.copy()
            elif rik == pik:
                mats[k] = np.zeros((1, pik))
                vzero[i] = True
        modei = [k for k in range(di) if mats[k] is not None]
        ortho_mat.append([mats[k] for k in modei])
        out_modes.append(modei)
    return Bunch(mat=ortho_mat, modes=out_modes, vzero=vzero)


def _vectorize(o):
    """Vectorize a constraint given as a rank-1 tensor or as an array."""
    if isinstance(o, (list, tuple)):
        return outer_prod_nodim(o)
    return np.asarray(o, dtype=float).reshape(-1, order="F")


def deflate_x(x, ortho, scope="block"):
    """Deflate data tensors.

    Each dataset, unfolded along its last mode, is projected on the
    orthogonal complement of the space spanned by its constraints (block
    scope), or multiplied by the corresponding block of the projector built
    from the constraints stacked over the datasets (global scope).

    Parameters
    ----------
    x : list of numpy.ndarray
        The ``m`` datasets.
    ortho : object array of shape (m, L) or list of length m
        Constraints: rank-1 tensors or arrays with the dimensions of the
        datasets without the last mode.
    scope : {"block", "global"}

    Returns
    -------
    list of numpy.ndarray
        Deflated datasets, with the shapes of the input.
    """
    m = len(x)
    if isinstance(ortho, np.ndarray) and ortho.dtype == object:
        omat = ortho.reshape(m, -1) if ortho.ndim == 1 else ortho
        if omat.shape[0] != m:
            raise ValueError("'ortho' must have one row per dataset.")
        cols = [[_vectorize(omat[i, l]) for l in range(omat.shape[1])] for i in range(m)]
    else:
        if len(ortho) != m:
            raise ValueError("'ortho' must have one row per dataset.")
        cols = [[_vectorize(ortho[i])] for i in range(m)]
    out = [None] * m

    if scope == "block":
        for i in range(m):
            orthoi = np.column_stack(cols[i])
            qi, rank = qr_range(orthoi)
            if rank == 0:
                out[i] = x[i].copy()
                continue
            xi = unfold_last(x[i])
            xi = xi - qi @ (qi.T @ xi)
            out[i] = xi.reshape(x[i].shape, order="F")
        return out

    if scope != "global":
        raise ValueError("'scope' must be 'block' or 'global'.")
    pp = [int(np.prod(xi.shape[:-1])) for xi in x]
    csum = np.concatenate(([0], np.cumsum(pp)))
    orthoall = np.vstack([np.column_stack(cols[i]) for i in range(m)])
    qall, rank = qr_range(orthoall)
    if rank == 0:
        return [xi.copy() for xi in x]
    for i in range(m):
        qi = qall[csum[i] : csum[i + 1], :]
        xi = unfold_last(x[i])
        xi = xi - qi @ (qi.T @ xi)
        out[i] = xi.reshape(x[i].shape, order="F")
    return out


def separable(x, freediag=False):
    """Test whether a symmetric nonnegative matrix is separable.

    A matrix ``x`` is separable if ``x = a a'`` for some vector ``a``. With
    ``freediag=True`` the diagonal of ``x`` is ignored: the test is whether
    the diagonal can be chosen so that ``x`` is separable.

    Returns
    -------
    Bunch
        ``separable`` (bool) and ``a`` (vector, or ``None``).

    Notes
    -----
    With ``freediag=True`` and more than 3 datasets having nonzero weights,
    the R function always reports that the matrix is not separable (its
    linear system is then rectangular and cannot be solved by ``solve``).
    This behavior is reproduced so that both packages take the same path.
    """
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any():
        raise ValueError("'x' must not contain NaN values.")
    if not (np.all(x >= 0) and np.any(x > 0)):
        raise ValueError(
            "'x' must have nonnegative entries and at least one positive entry."
        )
    if x.size == 1:
        return Bunch(separable=True, a=np.sqrt(x.reshape(-1)))
    if x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError("'x' must be a number or a square matrix.")
    if not np.array_equal(x, x.T):
        raise ValueError("'x' must be symmetric.")
    m = x.shape[0]

    # Case: all matrix elements are fixed
    if not freediag:
        vals, vecs = np.linalg.eigh(x)
        vals, vecs = vals[::-1], vecs[:, ::-1]
        if np.all(np.abs(vals[1:]) <= max(1e-15, 1e-12 * abs(vals[0]))):
            return Bunch(separable=True, a=np.sqrt(vals[0]) * np.abs(vecs[:, 0]))
        return Bunch(separable=False, a=None)

    # Case: nondiagonal matrix elements are fixed, diagonal elements are free
    if m == 2:
        return Bunch(separable=True, a=np.repeat(np.sqrt(x[0, 1]), 2))

    off = ~np.eye(m, dtype=bool)
    iszero = (x == 0) & off
    colzero = np.all((x == 0) | ~off, axis=0)
    elemzero = np.argwhere(iszero)
    if elemzero.shape[0] > 0:
        # If element (i,j) is zero, then i-th or j-th column must be zero
        # for the matrix to be separable
        test = colzero[elemzero[:, 0]] | colzero[elemzero[:, 1]]
        # R-DIFF E2: the R function stops with an error here when several
        # weights are zero (R >= 4.3)
        if not np.all(test) or np.all(colzero):
            return Bunch(separable=False, a=None)
        x = x[np.ix_(~colzero, ~colzero)]

    mm = x.shape[0]  # number of rows/cols with nonzero (fixed) elements

    # General case: log-transform the positive entries and check if they
    # satisfy the associated system of linear equations
    if mm < 2:
        return Bunch(separable=False, a=None)
    idx = list(combinations(range(mm), 2))
    if len(idx) != mm:
        # rectangular system: not solved by the R function (see Notes)
        return Bunch(separable=False, a=None)
    logx = np.log(np.array([x[i, j] for i, j in idx]))
    mat = np.zeros((len(idx), mm))
    for row, (i, j) in enumerate(idx):
        mat[row, i] = 1.0
        mat[row, j] = 1.0
    try:
        logaa = np.linalg.solve(mat, logx)
    except np.linalg.LinAlgError:
        return Bunch(separable=False, a=None)
    a = np.zeros(m)
    a[~colzero] = np.exp(logaa)
    return Bunch(separable=True, a=a)
