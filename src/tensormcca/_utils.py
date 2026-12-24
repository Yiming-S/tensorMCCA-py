"""Internal helpers shared by the modules of the package.

Conventions used throughout the package
---------------------------------------
* A dataset is a NumPy array whose **last** axis indexes the individuals
  (objects); the other axes are the modes of the tensor measured on each
  individual. A one-dimensional array of length ``n`` is a dataset with a
  single variable and is handled as an array of shape ``(1, n)``.
* A rank-1 tensor of canonical weights is a ``list`` of one-dimensional
  arrays, one per mode.
* Canonical weights for ``m`` datasets and one component are a ``list`` of
  ``m`` rank-1 tensors (or a one-dimensional object array). Canonical weights
  for ``m`` datasets and ``r`` components are a NumPy object array of shape
  ``(m, r)`` whose entry ``[i, l]`` is a rank-1 tensor.
* Reshaping follows the column-major (Fortran) order of R, so that
  vectorized tensors are laid out exactly as in the R package.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as sla

class Bunch(dict):
    """Dictionary whose items can also be read and set as attributes.

    This is the Python counterpart of the named lists returned by the R
    functions: ``fit["v"]`` and ``fit.v`` are the same object.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as err:
            raise AttributeError(name) from err

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError as err:
            raise AttributeError(name) from err

    def __dir__(self):
        return list(self.keys()) + list(super().__dir__())


def match_arg(value, choices, name):
    """Counterpart of R's ``match.arg`` for a single character value.

    ``None`` selects the first choice. Unambiguous prefixes are accepted.
    """
    if value is None:
        return choices[0]
    if not isinstance(value, str):
        raise ValueError(f"'{name}' must be one of {list(choices)}.")
    if value in choices:
        return value
    hits = [c for c in choices if c.startswith(value)]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"'{name}' must be one of {list(choices)}.")


def as_rng(rng=None):
    """Return a random number generator.

    ``rng`` may be ``None`` (fresh generator), an integer seed, or an existing
    :class:`numpy.random.Generator`, which is returned unchanged. An object
    with the methods of a generator is also returned unchanged (the tests use
    one to replay random draws recorded in R).
    """
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is not None and hasattr(rng, "standard_normal") and hasattr(rng, "uniform"):
        return rng
    return np.random.default_rng(rng)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def as_data_list(x, copy=False):
    """Return the datasets as a list of float arrays with at least 2 axes.

    A single array is taken as one dataset. One-dimensional arrays (datasets
    with a single variable) are reshaped to ``(1, n)``.
    """
    if isinstance(x, np.ndarray) and x.dtype != object:
        x = [x]
    out = []
    for xi in x:
        xi = np.array(xi, dtype=float, copy=True) if copy else np.asarray(xi, dtype=float)
        if xi.ndim == 0:
            raise ValueError("Each dataset in 'x' must be an array.")
        if xi.ndim == 1:
            xi = xi.reshape(1, -1)
        out.append(xi)
    return out


def unfold_last(x):
    """Unfold an array along its last axis: shape ``(prod(p), n)``, R order."""
    n = x.shape[-1]
    return x.reshape((-1, n), order="F")


def weight_matrix(w, m, default="offdiag", symmetrize=True, scalar="fill"):
    """Build the ``m x m`` matrix of objective weights.

    Parameters
    ----------
    w : None, scalar or (m, m) array
    default : {"offdiag", "ones"}
        Matrix used when ``w`` is ``None``: ones off the diagonal, or ones.
    symmetrize : bool
        Replace a matrix ``w`` by ``(w + w.T) / 2``.
    scalar : {"fill", "ones"}
        A scalar ``w`` gives a matrix filled with this value, or with ones.
    """
    if w is None:
        return np.ones((m, m)) - np.eye(m) if default == "offdiag" else np.ones((m, m))
    w = np.asarray(w, dtype=float)
    if w.size == 1:
        val = float(w.reshape(-1)[0]) if scalar == "fill" else 1.0
        return np.full((m, m), val)
    w = w.reshape(m, m)
    return (w + w.T) / 2 if symmetrize else w.copy()


# ---------------------------------------------------------------------------
# Containers of canonical weights
# ---------------------------------------------------------------------------


def _is_number_array(a):
    if isinstance(a, np.ndarray):
        return a.dtype != object
    return np.isscalar(a)


def is_tensor(v):
    """True if ``v`` is a single rank-1 tensor (a list of numeric vectors)."""
    if isinstance(v, np.ndarray):
        return False
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        return False
    return all(_is_number_array(vk) or _is_flat_numeric(vk) for vk in v)


def _is_flat_numeric(a):
    """True for a list or tuple of plain numbers (a vector written as a list)."""
    return isinstance(a, (list, tuple)) and len(a) > 0 and all(np.isscalar(z) for z in a)


def vkind(v):
    """Kind of container: 'tensor', 'list', 'objvec' or 'matrix'."""
    if isinstance(v, np.ndarray):
        if v.dtype != object:
            raise TypeError("Canonical weights must be given as lists of vectors.")
        if v.ndim == 1:
            return "objvec"
        if v.ndim == 2:
            return "matrix"
        raise TypeError("An array of canonical weights must have 1 or 2 axes.")
    if isinstance(v, (list, tuple)):
        if len(v) == 0:
            raise TypeError("Empty list of canonical weights.")
        if is_tensor(v):
            return "tensor"
        return "list"
    raise TypeError("Canonical weights must be given as lists of vectors.")


def _as_tensor(t):
    """Rank-1 tensor as a list of 1-D float arrays."""
    if t is None:
        return None
    return [np.asarray(tk, dtype=float).reshape(-1) for tk in t]


def new_vmat(m, r):
    """Empty object array of shape ``(m, r)``."""
    return np.empty((m, r), dtype=object)


def to_vmat(v):
    """Convert canonical weights to an object array of shape ``(m, r)``.

    Returns the array and the kind of the input, to be passed to
    :func:`from_vmat` to give a result the form of the input.
    """
    kind = vkind(v)
    if kind == "tensor":
        out = new_vmat(1, 1)
        out[0, 0] = _as_tensor(v)
    elif kind in ("list", "objvec"):
        m = len(v)
        out = new_vmat(m, 1)
        for i in range(m):
            out[i, 0] = _as_tensor(v[i])
    else:
        m, r = v.shape
        out = new_vmat(m, r)
        for i in range(m):
            for l in range(r):
                out[i, l] = _as_tensor(v[i, l])
    return out, kind


def from_vmat(vmat, kind):
    """Inverse of :func:`to_vmat`."""
    if kind == "matrix":
        return vmat
    if kind == "tensor":
        return vmat[0, 0]
    if kind == "list":
        return [vmat[i, 0] for i in range(vmat.shape[0])]
    out = np.empty(vmat.shape[0], dtype=object)
    for i in range(vmat.shape[0]):
        out[i] = vmat[i, 0]
    return out


def copy_weights(v):
    """Deep copy of a list of rank-1 tensors."""
    return [[np.array(vk, dtype=float).reshape(-1) for vk in vi] for vi in v]


def column(vmat, l):
    """Column ``l`` of an ``(m, r)`` object array as a list of rank-1 tensors."""
    return [vmat[i, l] for i in range(vmat.shape[0])]


def set_column(vmat, l, v):
    """Store a list of rank-1 tensors in column ``l`` of an object array."""
    for i in range(vmat.shape[0]):
        vmat[i, l] = v[i]


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------

_QR_TOL = 1e-7  # tolerance of R's qr() for the numerical rank


# R-DIFF D7: the rank is decided on a pivoted decomposition; R processes the
# columns in their order. The two rules can differ only for a column whose
# independent part is within a factor of about 1e-7 of its norm.
def _pivoted_qr(a, complete):
    """Pivoted QR of the column-normalized matrix and its numerical rank.

    R's ``qr`` (LINPACK) declares a column dependent when the norm of its part
    orthogonal to the previous columns falls below ``1e-7`` times its original
    norm. The same rule is applied here to the columns scaled to unit norm.

    Returns an orthogonal matrix whose first ``rank`` columns span the column
    space of ``a`` (all columns of the square matrix if ``complete``) and the
    rank.
    """
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    nrow, ncol = a.shape
    nrm = np.sqrt(np.sum(a * a, axis=0)) if ncol else np.zeros(0)
    pos = nrm > 0
    if nrow == 0 or not np.any(pos):
        return np.eye(nrow), 0
    q, rmat, _ = sla.qr(a[:, pos] / nrm[pos], mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(rmat)) > _QR_TOL))
    q = q[:, :rank]
    if complete and rank < nrow:
        # complete the basis of the column space to a basis of the whole space
        q = np.linalg.qr(q, mode="complete")[0] if rank > 0 else np.eye(nrow)
    return q, rank


def qr_rank(a):
    """Numerical rank of a matrix, with the tolerance of R's ``qr``."""
    return _pivoted_qr(a, complete=False)[1]


def qr_range(a):
    """Orthonormal basis of the column space of ``a`` and its rank."""
    q, rank = _pivoted_qr(a, complete=False)
    return q[:, :rank], rank


def qr_null(a):
    """Orthonormal basis of the orthogonal complement of the column space.

    Returns the basis (as columns) and the rank of ``a``. If ``a`` has rank
    zero the basis is the identity matrix.
    """
    q, rank = _pivoted_qr(a, complete=True)
    return q[:, rank:], rank


def top_svd(a, k=1):
    """Leading ``k`` singular triplets ``(u, d, vt)`` of a matrix (LAPACK)."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if not np.all(np.isfinite(a)):
        raise ValueError("The matrix to decompose contains infinite or missing values.")
    try:
        u, d, vt = np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        u, d, vt = sla.svd(a, full_matrices=False, lapack_driver="gesvd")
    k = min(k, d.size)
    return u[:, :k], d[:k], vt[:k, :]


def top_left_singular_vector(a):
    """Leading left singular vector of a matrix, as a 1-D array (LAPACK)."""
    u, _, _ = top_svd(a, 1)
    return u[:, 0]


def top_eigenvector(a):
    """Eigenvector of a symmetric matrix for its largest eigenvalue."""
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError("The matrix to decompose contains infinite or missing values.")
    _, vec = np.linalg.eigh((a + a.T) / 2)
    return vec[:, -1]


def solve_or_pinv(sigma, a):
    """Solve ``sigma z = a``; use the pseudo-inverse if ``sigma`` is singular.

    Mirrors ``tryCatch(solve(sigma, a), error = ginv(sigma) %*% a)``: R's
    ``solve`` fails when the reciprocal condition number is below the machine
    epsilon, and ``MASS::ginv`` discards the singular values below
    ``sqrt(eps)`` times the largest one.
    """
    sigma = np.asarray(sigma, dtype=float)
    a = np.asarray(a, dtype=float).reshape(-1)
    if np.all(np.isfinite(sigma)) and np.all(np.isfinite(a)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                z = sla.solve(sigma, a)
            if np.all(np.isfinite(z)):
                return z
        except (sla.LinAlgError, ValueError, Warning):
            pass
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.linalg.pinv(sigma, rcond=np.sqrt(np.finfo(float).eps)) @ a
        except np.linalg.LinAlgError:
            pass
    return np.full(a.shape, np.nan)


def brent_fmin(f, lower, upper, tol):
    """Minimize a function of one variable on an interval.

    Line-by-line port of ``Brent_fmin`` (golden section search with parabolic
    interpolation), the routine behind R's ``optimize``.
    """
    fun = f

    def f(z):
        # R's optimize() replaces non-finite values by a very large one
        val = fun(z)
        return val if np.isfinite(val) else np.finfo(float).max

    c = (3.0 - np.sqrt(5.0)) * 0.5
    eps = np.sqrt(np.finfo(float).eps)
    a, b = float(lower), float(upper)
    v = a + c * (b - a)
    w = v
    x = v
    d = 0.0
    e = 0.0
    fx = f(x)
    fv = fx
    fw = fx
    tol3 = tol / 3.0
    while True:
        xm = (a + b) * 0.5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.0
        if abs(x - xm) <= t2 - (b - a) * 0.5:
            break
        p = 0.0
        q = 0.0
        r = 0.0
        if abs(e) > tol1:  # fit parabola
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * 0.5 * r) or p <= q * (a - x) or p >= q * (b - x):
            # golden-section step
            e = b - x if x < xm else a - x
            d = c * e
        else:
            # parabolic-interpolation step
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:
                d = tol1
                if x >= xm:
                    d = -d
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.0:
            u = x + tol1
        else:
            u = x - tol1
        fu = f(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x


def optimize_max(f, lower, upper, tol):
    """Counterpart of ``optimize(f, c(lower, upper), maximum = TRUE)``."""
    xmax = brent_fmin(lambda z: -f(z), lower, upper, tol)
    return xmax, f(xmax)
