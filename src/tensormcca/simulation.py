"""Simulation of canonical weights and of factor models for tensor data.

The functions request their random numbers from the generator in the same
order and in the same quantities as the R functions request them from
``runif`` and ``rnorm`` (and from ``sample.int`` for the option
``"random"``), so that the two packages can be compared on the same random
numbers.
"""

from __future__ import annotations

import warnings

import numpy as np

from ._utils import Bunch, as_rng, match_arg, new_vmat
from .constraints import set_ortho_mode
from .tensor import outer_prod_nodim

__all__ = [
    "simulate_v",
    "simulate_factor_model_cov",
    "simulate_factor_model_cor",
]

_ORTHO = ("cyclical", "random", "alldim", "maxdim", "none")


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _is_number(z):
    """True for a real number (not a boolean), as R's ``is.numeric``."""
    if isinstance(z, (bool, np.bool_)):
        return False
    if isinstance(z, np.ndarray):
        return z.ndim == 0 and z.dtype.kind in "iuf"
    return isinstance(z, (int, float, np.integer, np.floating))


def _as_dims(p):
    """Dimensions of the datasets as a list of tuples of integers.

    A list or tuple has one element per dataset (an integer or a sequence of
    integers). Anything else (an integer, a one-dimensional integer array) is
    taken as the dimensions of a single dataset, as R does for a ``p`` that
    is not a list. The dimensions must be at least 1; they are truncated to
    integers as by ``as.integer``.
    """
    if isinstance(p, (list, tuple)):
        sets = list(p)
    elif isinstance(p, np.ndarray) and p.dtype == object:
        sets = list(p.reshape(-1))
    else:
        sets = [p]
    if len(sets) == 0:
        raise ValueError("'p' must have at least one element.")
    out = []
    for pi in sets:
        try:
            dims = np.asarray(pi, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            raise TypeError(
                "'p' must be a list whose elements are integers or sequences "
                "of integers."
            ) from None
        if dims.size == 0 or not np.all(np.isfinite(dims)) or not np.all(dims >= 1):
            raise ValueError("All the dimensions in 'p' must be at least 1.")
        out.append(tuple(int(pk) for pk in dims))
    return out


def _as_count(r, name="r"):
    """Number of components: a single nonnegative number, truncated."""
    try:
        val = np.asarray(r, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise TypeError(f"'{name}' must be a nonnegative integer.") from None
    if val.size != 1 or not np.isfinite(val[0]) or not val[0] >= 0:
        raise ValueError(f"'{name}' must be a single nonnegative integer.")
    return int(val[0])


def _numeric_form(a):
    """Classify an argument as R does and convert it.

    Returns ``(kind, value)`` where ``kind`` is

    * ``"vector"``: a number, a one-dimensional numeric array or a list of
      numbers (R: a numeric vector); ``value`` is a 1-D float array;
    * ``"array"``: a numeric array with 2 axes or more (R: a matrix or an
      array); ``value`` is a float array;
    * ``"list"``: a list, a tuple or an object array with elements that are
      not all numbers (R: a list); ``value`` is the list of the elements;
    * ``"other"``: anything else (R: not numeric and not a list).
    """
    if isinstance(a, np.ndarray) and a.dtype != object:
        if a.dtype.kind not in "iuf":
            return "other", a
        if a.ndim <= 1:
            return "vector", a.astype(float).reshape(-1)
        return "array", a.astype(float)
    if _is_number(a):
        return "vector", np.array([float(a)])
    if isinstance(a, np.ndarray):
        a = list(a.reshape(-1))
    if isinstance(a, (list, tuple)):
        if all(_is_number(z) for z in a):
            return "vector", np.array([float(z) for z in a])
        return "list", list(a)
    if a is not None and not isinstance(a, (str, bytes, bool, np.bool_, dict)):
        # other array-likes (range, ...)
        try:
            arr = np.asarray(a)
        except (TypeError, ValueError):
            return "other", a
        if arr.dtype != object and arr.dtype.kind in "iuf":
            return _numeric_form(arr)
    return "other", a


def _rep_len(x, k):
    """Counterpart of ``rep_len`` for a 1-D float array (``NaN`` if empty)."""
    if x.size == 0:
        return np.full(k, np.nan)
    return x[np.arange(k) % x.size]


def _as_matrix(a, name):
    """Element of a list of covariance matrices as a float array.

    Anything that is not a matrix becomes a one-column matrix, as with
    ``as.matrix``.
    """
    try:
        a = np.asarray(a, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"The covariance matrices in '{name}' must be numeric and finite."
        ) from None
    if a.ndim != 2:
        a = a.reshape((-1, 1), order="F")
    return a


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------


_ZERO_PIVOT = 1e-10  # relative size below which a pivot entry is taken as zero


# R-DIFF D5 (see docs/porting-notes.md)
def _reflection_sign(pivot, norm):
    """Sign of a Householder reflection: the sign of the pivot entry.

    LINPACK takes the sign of the entry whatever its size, and a positive
    sign for a null entry. When the columns were themselves obtained from
    such decompositions, the entry can be zero up to rounding errors and its
    sign is then the sign of a rounding error. Such an entry is taken here as
    an exact zero, so that the result does not depend on rounding errors.
    """
    if abs(pivot) <= _ZERO_PIVOT * norm:
        return 1.0
    return 1.0 if pivot > 0 else -1.0


def _qr_linpack(x, tol=1e-7):
    """QR decomposition calculated as by R's ``qr`` (LINPACK ``dqrdc2``).

    Householder reflections with limited column pivoting: a column whose
    norm, after the previous reflections, has fallen below ``tol`` times its
    original norm is moved to the end. The simulated weights are columns of
    the orthogonal factor, so the decomposition of R is reproduced step by
    step: the sign conventions and the pivoting are those of R (see
    :func:`_reflection_sign` for the one difference).

    Returns
    -------
    Bunch
        ``qr`` (the triangular factor and the reflections, as stored by R),
        ``qraux``, ``rank`` and ``pivot`` (indices from 0).
    """
    x = np.array(x, dtype=float, order="F")
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    n, p = x.shape
    # norms of the columns: current values and original values
    qraux = np.sqrt(np.sum(x * x, axis=0))
    work = np.where(qraux == 0, 1.0, qraux)
    pivot = np.arange(p)
    k = p  # number of columns not moved to the end
    for l in range(min(n, p)):
        # cycle the columns from l to p left-to-right until one with
        # non-negligible norm is located
        while l < k and qraux[l] < work[l] * tol:
            x[:, l:] = np.roll(x[:, l:], -1, axis=1)
            for a in (pivot, qraux, work):
                a[l:] = np.roll(a[l:], -1)
            k -= 1
        if l == n - 1:
            break
        # Householder transformation for column l
        nrmxl = np.sqrt(np.sum(x[l:, l] ** 2))
        if nrmxl == 0:
            continue
        nrmxl *= _reflection_sign(x[l, l], nrmxl)
        x[l:, l] *= 1.0 / nrmxl
        x[l, l] += 1.0
        # apply the transformation to the remaining columns, updating the norms
        for j in range(l + 1, p):
            t = -(x[l:, l] @ x[l:, j]) / x[l, l]
            x[l:, j] += t * x[l:, l]
            if qraux[j] != 0:
                tt = max(1.0 - (abs(x[l, j]) / qraux[j]) ** 2, 0.0)
                if tt < 1e-6:
                    qraux[j] = np.sqrt(np.sum(x[l + 1:, j] ** 2))
                else:
                    qraux[j] *= np.sqrt(tt)
        # save the transformation
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    return Bunch(qr=x, qraux=qraux, rank=min(k, n), pivot=pivot)


def _qr_qy(qr, y):
    """Product ``Q y`` for a decomposition of :func:`_qr_linpack`.

    As R's ``qr.qy``, only the reflections of the first ``rank`` columns are
    applied.
    """
    a, qraux = qr.qr, qr.qraux
    n = a.shape[0]
    qy = np.array(y, dtype=float)
    for j in range(min(qr.rank, n - 1) - 1, -1, -1):
        if qraux[j] != 0:
            h = a[j:, j].copy()
            h[0] = qraux[j]
            t = -(h @ qy[j:]) / h[0]
            qy[j:] += np.multiply.outer(h, t)
    return qy


def _qr_q(qr, complete=False):
    """Orthogonal factor, as R's ``qr.Q``."""
    n, p = qr.qr.shape
    return _qr_qy(qr, np.eye(n, n if complete else min(n, p)))


def _eigen_sym(s):
    """Eigenvalue decomposition of a symmetric matrix, as ``eigen(s, TRUE)``.

    The eigenvalues are in decreasing order. Only the lower triangle of the
    matrix is used.
    """
    values, vectors = np.linalg.eigh(np.asarray(s, dtype=float), UPLO="L")
    return values[::-1].copy(), vectors[:, ::-1].copy()


def _eigen_cov(s, name):
    """Eigenvalue decomposition of a covariance matrix.

    The matrix must be symmetric and positive semidefinite up to rounding
    errors. Eigenvalues within rounding errors of zero are set to zero.
    """
    if not np.all(np.isfinite(s)):
        raise ValueError(
            f"The covariance matrices in '{name}' must be numeric and finite."
        )
    if np.max(np.abs(s - s.T)) > 1e-10 * np.max(np.abs(s)):
        raise ValueError(f"The covariance matrices in '{name}' must be symmetric.")
    values, vectors = _eigen_sym(s)
    eigtol = 1e-10 * np.max(np.abs(values))
    if np.any(values < -eigtol):
        raise ValueError(
            f"The covariance matrices in '{name}' must be positive semidefinite."
        )
    values[values <= eigtol] = 0.0
    return values, vectors


# ---------------------------------------------------------------------------
# Canonical weights
# ---------------------------------------------------------------------------


def _randvec(rng, p, r=1):
    """Random vectors with unit norm: a vector or the columns of a matrix."""
    if r == 1:
        x = rng.uniform(-1.0, 1.0, p)
        return x / np.sqrt(np.sum(x**2))
    x = rng.uniform(-1.0, 1.0, p * r).reshape((p, r), order="F")
    return x / np.sqrt(np.sum(x**2, axis=0))


def simulate_v(p, r, scale=1, ortho="cyclical", rng=None):
    """Generate random sets of rank-1 tensors.

    The tensors of a set have the same dimensions; the dimensions may differ
    from one set to another. The Euclidean norm of the tensors and the
    orthogonality constraints between the tensors of a set can be chosen.

    Parameters
    ----------
    p : list
        Dimensions of the tensors, one element per set: an integer (vectors)
        or a sequence of integers. A tuple is read as a list. A single
        integer or a one-dimensional integer array given in place of the
        list is taken as the dimensions of a single set.
    r : int
        Number of tensors to generate in each set.
    scale : float or sequence of float
        Euclidean norm of the tensors: a single nonnegative number, used for
        all sets, or one number per set.
    ortho : str, int or sequence of int
        Modes in which the tensors of a set are orthogonal to each other
        (see the Notes): ``"cyclical"``, ``"random"``, ``"alldim"``,
        ``"maxdim"`` or ``"none"``, or a mode (numbered from 0) used for all
        sets, or one mode per set.
    rng : None, int or numpy.random.Generator
        Random number generator or seed.

    Returns
    -------
    numpy.ndarray
        Object array of shape ``(m, r)`` with ``m`` the number of sets. The
        entry ``[i, l]`` is a list of one-dimensional arrays of lengths
        ``p[i][0], p[i][1], ...``: the rank-1 tensor is their outer product.
        With ``r = 1`` the array has shape ``(m, 1)``. With ``r = 0`` the
        result is, as in R, an array of shape ``(m, 1)`` of tensors equal to
        zero.

    Raises
    ------
    ValueError
        If an argument is invalid or if the orthogonality constraints cannot
        be satisfied (too many tensors for the dimensions).

    Notes
    -----
    Let ``m`` be the number of sets and ``d_i`` the number of modes of the
    tensors of set ``i``. The tensors ``v[i, 0], ..., v[i, r-1]`` have norm
    ``scale[i]``. Two rank-1 tensors are orthogonal in mode ``k`` if their
    vectors of mode ``k`` are orthogonal. The modes in which the tensors
    ``v[i, l1]`` and ``v[i, l2]`` (``l1 < l2``) are orthogonal depend on
    ``ortho``:

    ``"cyclical"``
        The mode runs cyclically through ``0, ..., d_i - 1, 0, ...`` as
        ``(l1, l2)`` runs through ``(0, 1), (0, 2), (1, 2), (0, 3), ...``
        (the pairs are ordered by ``l2``, then by ``l1``).
    ``"random"``
        The mode is drawn at random for each pair.
    ``"alldim"``
        The tensors are orthogonal in all modes.
    ``"maxdim"``
        The mode is the one of largest dimension.
    ``"none"``
        No orthogonality constraint.
    integer(s)
        The given mode.

    The entries of the vectors are drawn from the uniform distribution on
    ``[-1, 1]`` and the vectors are scaled to unit norm. Orthogonal vectors
    are obtained from a QR decomposition calculated as by R's ``qr``. The
    vector of the first mode is then multiplied by ``scale[i]``.
    """
    rng = as_rng(rng)

    # Check input arguments
    p = _as_dims(p)
    m = len(p)
    d = [len(pi) for pi in p]
    r = _as_count(r)
    try:
        scale = np.asarray(scale, dtype=float).reshape(-1, order="F")
    except (TypeError, ValueError):
        raise TypeError("'scale' must be numeric.") from None
    if scale.size not in (1, m):
        raise ValueError(
            "'scale' must be a single number or have one entry for each "
            "element of 'p'."
        )
    if not np.all(scale >= 0):
        raise ValueError("The values in 'scale' must be nonnegative.")

    # Preprocess input arguments
    if r == 0:
        r = 1
        scale = np.zeros(m)
    if scale.size < m:
        scale = np.repeat(scale, m)
    ortho_mode = None
    kind, modes = _numeric_form(ortho)
    if kind in ("vector", "array"):
        modes = modes.reshape(-1, order="F")
        if modes.size not in (1, m) or np.any(modes != np.round(modes)):
            raise ValueError(
                "If numeric, 'ortho' must be a single integer or a sequence "
                "of integers with one entry for each element of 'p'."
            )
        ortho = [int(modes[i % modes.size]) for i in range(m)]
        invalid = [i for i in range(m) if ortho[i] < 0 or ortho[i] >= d[i]]
        if invalid:
            raise ValueError(
                f"Invalid mode in 'ortho' for dataset {invalid[0]}: it must "
                f"be an integer between 0 and {d[invalid[0]] - 1} (modes are "
                "numbered from 0)."
            )
    else:
        ortho = match_arg(ortho, _ORTHO, "ortho")
        if ortho in ("cyclical", "random"):
            # set_ortho_mode only reads the dimensions of the datasets
            x = [np.broadcast_to(0.0, pi + (1,)) for pi in p]
            ortho_mode = set_ortho_mode(x, r, method=ortho, rng=rng)

    # Error message
    err = (
        "Orthogonality constraints cannot be accommodated. Consider using a "
        "different type of constraint in 'ortho' or setting a smaller value "
        "for 'r'."
    )

    # Output
    v = new_vmat(m, r)

    # Main loop
    for i in range(m):
        pi = p[i]
        if scale[i] == 0:
            for l in range(r):
                v[i, l] = [np.zeros(pk) for pk in pi]
            continue
        if ortho_mode is not None:
            v[i, 0] = [_randvec(rng, pk) for pk in pi]
            for l in range(1, r):
                vil = []
                for k in range(d[i]):
                    # previous tensors to which tensor l is orthogonal in mode k
                    idx = [j for j in range(l)
                           if k in np.atleast_1d(ortho_mode[i, j, l])]
                    if len(idx) == 0:
                        vil.append(_randvec(rng, pi[k]))
                    else:
                        vecs = np.column_stack([v[i, j][k] for j in idx])
                        qrvecs = _qr_linpack(vecs)
                        if qrvecs.rank == pi[k]:
                            raise ValueError(err)
                        # column of the complete orthogonal factor that
                        # follows the basis of the previous vectors
                        unit = np.zeros(pi[k])
                        unit[qrvecs.rank] = 1.0
                        vil.append(_qr_qy(qrvecs, unit))
                v[i, l] = vil
        else:
            if isinstance(ortho, list):
                kk = [ortho[i]]
            elif ortho == "alldim":
                kk = list(range(d[i]))
            elif ortho == "maxdim":
                kk = [int(np.argmax(pi))]
            else:
                kk = []
            for l in range(r):
                v[i, l] = [None] * d[i]
            for k in range(d[i]):
                vik = _randvec(rng, pi[k], r).reshape((pi[k], r), order="F")
                if k in kk:
                    if r > pi[k]:
                        raise ValueError(err)
                    vik = _qr_q(_qr_linpack(vik))
                for l in range(r):
                    v[i, l][k] = vik[:, l].copy()

        # Rescale tensors if needed
        if scale[i] != 1:
            for l in range(r):
                v[i, l][0] = v[i, l][0] * scale[i]
    return v


# ---------------------------------------------------------------------------
# Factor model associated to covariance-based MCCA
# ---------------------------------------------------------------------------

# X(i,t) = sum(l=1:r) s(t,l) V(i,l) + E(i,t) with V(i,l) rank-1


def simulate_factor_model_cov(n, p, r, scale_v=1, score_cov=None, noise_cov=None,
                              ortho_v="cyclical", center=True, rng=None):
    """Simulate the factor models associated with covariance-based MCCA.

    Generates tensor datasets from the global factor model or from the block
    factor model: each data tensor is a sum of rank-1 tensors of canonical
    weights multiplied by random scores, plus noise.

    Parameters
    ----------
    n : int
        Number of individuals (sample size).
    p : list
        Dimensions of the datasets, one element per dataset: an integer (a
        dataset of vectors) or a sequence of integers (see
        :func:`simulate_v`). The dimensions do not include ``n``, which is
        the size of the last axis of all datasets.
    r : int
        Number of canonical components in the model.
    scale_v : float or sequence of float
        Norms of the tensors of canonical weights: a single number or one
        number per dataset (argument ``scale`` of :func:`simulate_v`).
    score_cov : float, array_like or list, optional
        Covariance structure of the scores, in one of these forms.

        * A number, a one-dimensional array or a list of numbers: variances
          of the scores of the components, recycled to length ``r`` (global
          factor model).
        * An array of shape ``(m, m, r)`` with ``m`` the number of datasets:
          ``score_cov[:, :, l]`` is the covariance matrix of the scores of
          the ``m`` datasets for component ``l`` (block factor model). An
          array of shape ``(m, m)`` is accepted if ``r = 1``.
        * A list of ``m x m`` arrays, recycled to length ``r``: one
          covariance matrix per component (block factor model).

        Covariance matrices must be symmetric and positive semidefinite. The
        default is a variance of 1 for all components.
    noise_cov : float, array_like or list, optional
        Covariance structure of the noise, in one of these forms.

        * A number, an array or a list of numbers: variances of the noise in
          the datasets, recycled to length ``m`` (white noise).
        * A list of ``m`` arrays of shapes ``(P_i, P_i)`` with ``P_i`` the
          product of the dimensions ``p[i]``: covariance matrices of the
          vectorized noise tensors (vectorized in column-major order, as
          ``x.reshape(-1, order="F")``).

        Covariance matrices must be symmetric and positive semidefinite. The
        default is a variance of 1 for all datasets.
    ortho_v : str, int or sequence of int
        Modes in which the tensors of canonical weights of a dataset are
        orthogonal to each other (argument ``ortho`` of :func:`simulate_v`).
    center : bool
        Center the simulated data and scores.
    rng : None, int or numpy.random.Generator
        Random number generator or seed.

    Returns
    -------
    Bunch
        ``x``: list of ``m`` arrays of shapes ``p[i] + (n,)`` (the last axis
        indexes the individuals).
        ``v``: canonical weights, object array of shape ``(m, r)`` whose
        entry ``[i, l]`` is a list of one-dimensional arrays (one per mode);
        if ``r = 0``, a list of ``m`` rank-1 tensors equal to zero, as in R.
        ``score``: array of scores of shape ``(n, m, r)``; if ``r = 0``, an
        array of zeros of shape ``(n, m, 1)``, as in R.

    Notes
    -----
    The global factor model is

    ``X(i,t) = s(t,1) v(i,1) + ... + s(t,r) v(i,r) + E(i,t)``

    and the block factor model is

    ``X(i,t) = s(i,t,1) v(i,1) + ... + s(i,t,r) v(i,r) + E(i,t)``

    where ``i`` is the dataset and ``t`` the individual. The scores have mean
    zero and are independent across individuals and components; the
    ``v(i,l)`` are rank-1 tensors of canonical weights; the ``E(i,t)`` are
    noise tensors. In the global factor model the scores are the same in all
    datasets (``score[:, i, l]`` does not depend on ``i``) and their
    variances are given by ``score_cov``. The global factor model is also
    the block factor model with constant ``m x m`` covariance matrices.

    The scores are the coefficients of the tensors of canonical weights in
    the model: the signal in ``x[i][..., t]`` is the sum over ``l`` of
    ``score[t, i, l]`` times the rank-1 tensor ``v[i, l]``. They are equal to
    the inner products between this signal and the tensors of canonical
    weights only if the latter are orthonormal in each dataset, which does
    not hold in general if ``ortho_v="none"`` or if ``scale_v`` differs from
    1.

    A list of numbers is a vector of variances. To give covariance matrices
    with a single row (``m = 1``, or a dataset with a single variable) put
    two-dimensional arrays in the list.

    As in R, a numeric array ``noise_cov`` with two axes or more is not taken
    as a covariance matrix: its values (in column-major order) are variances
    recycled to length ``m``. Negative variances in ``noise_cov`` give a
    warning and missing values in the data.

    Scores and noise with a given covariance matrix are calculated from its
    eigenvectors: with the same random numbers they depend on the signs and,
    for repeated eigenvalues, on the choice of the eigenvectors.
    """
    rng = as_rng(rng)

    # Data dimensions
    p = _as_dims(p)
    m = len(p)
    pp = [int(np.prod(pi)) for pi in p]
    n = int(n)
    r = _as_count(r)
    if isinstance(ortho_v, str):
        ortho_v = match_arg(ortho_v, _ORTHO, "ortho_v")

    # Preprocess score covariance
    if score_cov is None:
        score_cov = 1
    kind, sigma = _numeric_form(score_cov)
    global_model = kind == "vector"
    if kind == "vector":
        sigma = _rep_len(sigma, r)
        if not np.all(sigma >= 0):
            raise ValueError("The variances in 'score_cov' must be nonnegative.")
    elif kind == "list":
        mats = []
        for l in range(r):
            mat = _as_matrix(sigma[l % len(sigma)], "score_cov")
            if mat.shape != (m, m):
                raise ValueError(
                    "If 'score_cov' is a list, its elements must be matrices "
                    "of shape (m, m) with m the length of 'p'."
                )
            mats.append(mat)
        sigma = np.stack(mats, axis=2) if r > 0 else np.zeros((m, m, 0))
    elif kind == "array":
        # Matrix (single component) or array with one matrix per component
        if sigma.ndim == 2 and r == 1:
            sigma = sigma[:, :, np.newaxis]
        if sigma.shape != (m, m, r):
            raise ValueError(
                "If 'score_cov' is an array, its shape must be (m, m, r) "
                "with m the length of 'p'."
            )
    else:
        raise TypeError(
            "'score_cov' must be a numeric vector, a numeric array of shape "
            "(m, m, r) or a list of matrices."
        )

    # Preprocess noise covariance
    if noise_cov is None:
        noise_cov = 1
    kind, psi = _numeric_form(noise_cov)
    white_noise = kind in ("vector", "array")
    if white_noise:
        psi = _rep_len(psi.reshape(-1, order="F"), m)
    elif kind == "list":
        if len(psi) != m:
            raise ValueError(
                "If 'noise_cov' is a list, it must have the same length as 'p'."
            )
        for i in range(m):
            psi[i] = _as_matrix(psi[i], "noise_cov")
            if psi[i].shape != (pp[i], pp[i]):
                raise ValueError(
                    "If 'noise_cov' is a list, its elements must be square "
                    "matrices whose dimensions match 'p'."
                )
    else:
        raise TypeError(
            "'noise_cov' must be a numeric vector or a list of matrices."
        )

    # Outputs
    x = [None] * m
    if r == 0:
        v = [[np.zeros(pk) for pk in pi] for pi in p]
        score = np.zeros((n, m, 1))
    else:
        v = simulate_v(p, r, scale_v, ortho_v, rng)
        score = np.zeros((n, m, r))
        if global_model:
            for l in range(r):
                sl = np.sqrt(sigma[l]) * rng.standard_normal(n)
                score[:, :, l] = sl[:, np.newaxis]
        else:
            for l in range(r):
                values, vectors = _eigen_cov(sigma[:, :, l], "score_cov")
                k = int(np.sum(values > 0))
                if k == 0:
                    continue
                z = rng.standard_normal(n * k).reshape((n, k), order="F")
                root = vectors[:, :k].T * np.sqrt(values[:k])[:, np.newaxis]
                score[:, :, l] = z @ root

    if white_noise and not np.all(psi >= 0):
        warnings.warn(
            "Negative or missing variances in 'noise_cov': NaNs produced.",
            RuntimeWarning,
            stacklevel=2,
        )
    for i in range(m):
        # Simulate signal
        signal = 0.0
        if r > 0:
            signal = np.zeros((pp[i], n))
            for l in range(r):
                vil = outer_prod_nodim(v[i, l])
                signal += np.multiply.outer(vil, score[:, i, l])
        # Simulate noise
        if white_noise:
            with np.errstate(invalid="ignore"):
                noise = np.sqrt(psi[i]) * rng.standard_normal(pp[i] * n)
            noise = noise.reshape((pp[i], n), order="F")
        else:
            values, vectors = _eigen_cov(psi[i], "noise_cov")
            k = int(np.sum(values > 0))
            if k == 0:
                noise = np.zeros((pp[i], n))
            else:
                z = rng.standard_normal(n * k).reshape((k, n), order="F")
                noise = (vectors[:, :k] * np.sqrt(values[:k])) @ z
        x[i] = (signal + noise).reshape(p[i] + (n,), order="F")

    if center:
        for i in range(m):
            x[i] = x[i] - x[i].mean(axis=-1, keepdims=True)
        score = score - score.mean(axis=0, keepdims=True)

    return Bunch(x=x, v=v, score=score)


# ---------------------------------------------------------------------------
# Factor model associated to correlation-based MCCA
# ---------------------------------------------------------------------------

# X(i,t) = A(i) [sum(l=1:p(i)) (s(t,l) + e(i,t,l)) V(i,l)]
# with A(i) square root covariance operator and V(i,l) rank-1
# var(s(t,l) + e(i,t,l)) = 1, s(t,l) = 0 for l > r
# The scores returned by the function are the coefficients s(t,l) + e(i,t,l)
# of the tensors V(i,l), l = 1, ..., r. If these tensors are not orthonormal
# (ortho_v = "none"), the scores differ from the inner products
# < X(i,t), V(i,l) >.


def simulate_factor_model_cor(n, p, r, score_var, x_cov=None, ortho_v="cyclical",
                              center=True, rng=None):
    """Simulate a factor model associated with correlation-based MCCA.

    Generates tensor datasets whose canonical scores have unit variance and
    a given correlation between datasets.

    Parameters
    ----------
    n : int
        Number of individuals (sample size).
    p : list
        Dimensions of the datasets, one element per dataset: an integer (a
        dataset of vectors) or a sequence of integers (see
        :func:`simulate_v`). The dimensions do not include ``n``, which is
        the size of the last axis of all datasets.
    r : int
        Number of canonical components in the model. It is reduced to the
        smallest number of variables of a dataset (product of its
        dimensions) if it exceeds this number.
    score_var : float or sequence of float
        Variances of the common factors: numbers between 0 and 1, recycled
        to length ``r`` and sorted in decreasing order.
    x_cov : float, array_like or list, optional
        Covariance structure of the data, in one of these forms.

        * A number, an array or a list of numbers: variances, recycled to
          length ``m`` (the number of datasets).
        * A list of ``m`` two-dimensional arrays of shapes ``(P_i, P_i)``
          with ``P_i`` the product of the dimensions ``p[i]``: covariance
          matrices of the vectorized data tensors (vectorized in column-major
          order), symmetric and positive semidefinite.

        The default is a variance of 1 for all datasets.
    ortho_v : str, int or sequence of int
        Modes in which the tensors of canonical weights of a dataset are
        orthogonal to each other (argument ``ortho`` of :func:`simulate_v`).
    center : bool
        Center the simulated data and scores.
    rng : None, int or numpy.random.Generator
        Random number generator or seed.

    Returns
    -------
    Bunch
        ``x``: list of ``m`` arrays of shapes ``p[i] + (n,)`` (the last axis
        indexes the individuals).
        ``v``: canonical weights, object array of shape ``(m, r)`` whose
        entry ``[i, l]`` is a list of one-dimensional arrays (one per mode);
        ``None`` if ``r = 0``, as in R.
        ``score``: array of scores of shape ``(n, m, r)``; ``None`` if
        ``r = 0``, as in R.

    Notes
    -----
    For each component ``l``, the scores of the ``m`` datasets are
    ``s(t,l) + e(i,t,l)`` where the common factor ``s(t,l)`` has variance
    ``score_var[l]`` and the dataset-specific terms ``e(i,t,l)`` are
    independent with variance ``1 - score_var[l]``. The scores have variance
    1 and the correlation between the scores of two datasets is
    ``score_var[l]``. The tensors of canonical weights have unit norm. Each
    data tensor is the sum of its scores times the tensors of canonical
    weights and of standard Gaussian noise in the orthogonal complement of
    these tensors. The result is multiplied by a square root of the
    covariance structure ``x_cov``: the square root of the variance if
    ``x_cov`` is numeric, the symmetric square root of the covariance matrix
    otherwise (applied to the vectorized data tensors).

    The scores are the coefficients of the tensors of canonical weights
    before the multiplication by the square root of ``x_cov``. If these
    tensors are not orthonormal (``ortho_v="none"``), the scores differ from
    the inner products between the data and the tensors.

    A list of numbers is a vector of variances. As in R, a numeric array
    ``x_cov`` with two axes or more is not taken as a covariance matrix: its
    values (in column-major order) are variances recycled to length ``m``.
    """
    rng = as_rng(rng)

    # Data dimensions
    p = _as_dims(p)
    m = len(p)
    pp = [int(np.prod(pi)) for pi in p]
    n = int(n)
    r = min(_as_count(r), min(pp))
    if isinstance(ortho_v, str):
        ortho_v = match_arg(ortho_v, _ORTHO, "ortho_v")
    no_ortho = isinstance(ortho_v, str) and ortho_v == "none"

    # Preprocess score variance
    kind, score_var = _numeric_form(score_var)
    if kind not in ("vector", "array"):
        raise TypeError("'score_var' must be numeric.")
    score_var = score_var.reshape(-1, order="F")
    if not np.all((score_var >= 0) & (score_var <= 1)):
        raise ValueError("The values in 'score_var' must be between 0 and 1.")
    if r > 0 and score_var.size == 0:
        raise ValueError("'score_var' must not be empty.")
    score_var = np.sort(_rep_len(score_var, r))[::-1]

    # Preprocess data covariance
    if x_cov is None:
        x_cov = 1
    kind, x_cov = _numeric_form(x_cov)
    variances = kind in ("vector", "array")
    if variances:
        x_cov = x_cov.reshape(-1, order="F")
        if not np.all(x_cov >= 0):
            raise ValueError(
                "If 'x_cov' is a numeric vector, its entries represent "
                "variances and must be nonnegative."
            )
        x_cov = _rep_len(x_cov, m)
    elif kind == "list":
        err = (
            "If 'x_cov' is specified as a list, it must have the same length "
            "as 'p' and contain square matrices whose dimensions match 'p'."
        )
        if len(x_cov) != m:
            raise ValueError(err)
        for i in range(m):
            try:
                x_cov[i] = np.asarray(x_cov[i], dtype=float)
            except (TypeError, ValueError):
                raise ValueError(
                    "The matrices in 'x_cov' must be finite and symmetric."
                ) from None
        if not all(mat.ndim == 2 for mat in x_cov):
            raise ValueError(err)
        for i in range(m):
            if x_cov[i].shape != (pp[i], pp[i]):
                raise ValueError(err)
    else:
        raise TypeError("'x_cov' must be a numeric vector or a list of matrices.")

    # Calculate square root covariance matrices (symmetric square roots)
    if not variances:
        sqrt_x_cov = [None] * m
        for i in range(m):
            s = x_cov[i]
            if (not np.all(np.isfinite(s))
                    or np.max(np.abs(s - s.T)) > 1e-10 * np.max(np.abs(s))):
                raise ValueError(
                    "The matrices in 'x_cov' must be finite and symmetric."
                )
            values, vectors = _eigen_sym(s)
            if np.any(values < -1e-10 * np.max(np.abs(values))):
                raise ValueError(
                    "The matrices in 'x_cov' must be positive semidefinite."
                )
            sqrt_x_cov[i] = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T

    # Generate factor loadings
    v = None if r == 0 else simulate_v(p, r, 1, ortho_v, rng)

    # Generate factors = scores
    if r > 0:
        s = np.empty((n, r))
        for l in range(r):
            s[:, l] = np.sqrt(score_var[l]) * rng.standard_normal(n)
        score = np.empty((n, m, r))
        for l in range(r):
            e = np.sqrt(1 - score_var[l]) * rng.standard_normal(m * n)
            score[:, :, l] = s[:, [l]] + e.reshape((n, m), order="F")
    else:
        score = None

    # Generate data tensors
    x = [None] * m
    for i in range(m):
        xx = rng.standard_normal(n * pp[i]).reshape((pp[i], n), order="F")
        if r > 0:
            vi = np.column_stack([outer_prod_nodim(v[i, l]) for l in range(r)])
            vvi = _qr_q(_qr_linpack(vi)) if no_ortho else vi
            xx = xx - vvi @ (vvi.T @ xx)
            xx = xx + vi @ score[:, i, :].T
        if variances:
            xi = np.sqrt(x_cov[i]) * xx
        else:
            xi = sqrt_x_cov[i] @ xx
        x[i] = xi.reshape(p[i] + (n,), order="F")

    # Center data and scores if needed
    if center:
        for i in range(m):
            x[i] = x[i] - x[i].mean(axis=-1, keepdims=True)
        if r > 0:
            score = score - score.mean(axis=0, keepdims=True)

    return Bunch(x=x, v=v, score=score)
