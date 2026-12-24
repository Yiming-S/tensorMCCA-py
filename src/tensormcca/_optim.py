"""Block updates of the block coordinate ascent algorithms (internal).

In this module the orthogonality constraints of a dataset are passed as one
array ``cc`` whose last axis indexes the constraints: shape ``(p, L)`` for a
vector of weights, ``(p1, p2, L)`` for a matrix of weights, and so on.
``None`` means no constraint.
"""

from __future__ import annotations

import numpy as np

from . import _compat
from ._utils import qr_null, solve_or_pinv, top_svd
from .tensor import tnsr_rk1, tnsr_vec_prod

_EPS = 1e-14


def _zeroin(f, ax, bx, fa, fb, tol, maxit=1000):
    """Root of a function on an interval: port of ``R_zeroin2`` (R's ``uniroot``)."""
    eps = np.finfo(float).eps
    a, b = ax, bx
    c, fc = a, fa
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    for _ in range(maxit + 1):
        prev_step = b - a
        if abs(fc) < abs(fb):
            # swap data for b to be the best approximation
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol_act = 2 * eps * abs(b) + tol / 2
        new_step = (c - b) / 2
        if abs(new_step) <= tol_act or fb == 0.0:
            return b
        # decide if the interpolation can be tried
        if abs(prev_step) >= tol_act and abs(fa) > abs(fb):
            cb = c - b
            if a == c:
                # linear interpolation
                t1 = fb / fa
                p = cb * t1
                q = 1.0 - t1
            else:
                # inverse quadratic interpolation
                q = fa / fc
                t1 = fb / fc
                t2 = fb / fa
                p = t2 * (cb * q * (q - t1) - (b - a) * (t1 - 1.0))
                q = (q - 1.0) * (t1 - 1.0) * (t2 - 1.0)
            if p > 0:
                q = -q
            else:
                p = -p
            if p < (0.75 * cb * q - abs(tol_act * q) / 2) and p < abs(prev_step * q / 2):
                new_step = p / q
        if abs(new_step) < tol_act:
            new_step = tol_act if new_step > 0 else -tol_act
        a, fa = b, fb
        b = b + new_step
        fb = f(b)
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c, fc = a, fa
    return b


# ---------------------------------------------------------------------------
# Sum of covariances
# ---------------------------------------------------------------------------


def optim_block_cov(v, a, b, cc, maxit=1000, tol=1e-6):
    """Update the canonical weights of one dataset (sum of covariances).

    Parameters
    ----------
    v : list of numpy.ndarray
        Current canonical vectors of the dataset.
    a : numpy.ndarray or None
        Data tensor for the quadratic term (``None`` if there is none).
    b : numpy.ndarray
        Tensor of the linear term.
    cc : numpy.ndarray or None
        Orthogonality constraints (last axis indexes the constraints).
    """
    if len(v) == 1:
        return [optim1d_cov(a, b, cc)]
    if len(v) == 2:
        return optim2d_cov(v, a, b, cc, maxit, tol)
    return optim_gen_cov(v, a, b, cc, maxit, tol)


def optim1d_cov(a, b, cc):
    """Maximize ``v'AA'v + 2 v'b`` subject to ``v'v = 1`` and ``C'v = 0``.

    ``a`` is a ``p x n`` matrix or ``None``, ``b`` a vector of length ``p``,
    ``cc`` a matrix with ``p`` rows or ``None``. Returns a vector.
    """
    b = np.asarray(b, dtype=float).reshape(-1)
    p = b.size

    # Trivial case: v scalar
    if p == 1:
        test = cc is None or np.all(np.abs(cc) <= _EPS)
        if test and b[0] >= 0:
            return np.array([1.0])
        if test and b[0] < 0:
            return np.array([-1.0])
        return np.array([0.0])

    # Handle orthogonality constraints by changing variables
    qq = None
    if cc is not None:
        cc = np.asarray(cc, dtype=float).reshape(p, -1)
        qq, rank = qr_null(cc)
        if rank == p:
            return np.zeros(p)
        if rank == 0 and not _compat.ZERO_CONSTRAINTS:
            # R-DIFF D3: no constraint. The R function drops the first
            # direction of the search space in this case.
            qq = None
        else:
            if rank == 0:
                qq = np.eye(p)[:, 1:]
            if a is not None:
                a = qq.T @ a
            b = qq.T @ b

    def back(z):
        return z if qq is None else qq @ z

    # Trivial case: A = 0
    if a is None or np.all(np.abs(a) <= _EPS):
        nrm = np.sqrt(np.sum(b * b))
        if nrm > _EPS:
            return back(b) / nrm
        if qq is None:
            return np.full(p, 1.0 / np.sqrt(p))
        return qq[:, 0].copy()

    # SVD of A
    pmat, dvals, _ = top_svd(a, min(a.shape))
    delta = dvals**2

    # Change variables
    b = pmat.T @ b

    # Trivial case: no linear term in objective
    if np.all(np.abs(b) <= _EPS):
        return back(pmat[:, 0])

    # Find Lagrange multiplier
    def g(lam):
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.sum((b / (lam - delta)) ** 2) - 1.0)

    e1 = delta == delta[0]
    lb = delta[0] + max(np.sqrt(np.sum(b[e1] ** 2)), _EPS)
    glb = g(lb)
    if glb >= 0:  # easy case
        # Find root of rational function
        ub = delta[0] + np.sqrt(np.sum(b * b))
        if lb < ub:
            gub = g(ub)
            # R-DIFF E8: without a change of sign (rounding), uniroot stops
            # with an error in R; the upper bound is used here
            lam = _zeroin(g, lb, ub, glb, gub, 1e-8) if glb * gub <= 0 else ub
        else:
            lam = ub
        # Recover primal solution
        v = pmat @ (b / (lam - delta))
    else:  # hard/boundary case
        lam = delta[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            v = b / (lam - delta)
        v[e1] = 0.0
        v[0] = np.sqrt(1.0 - np.sum(v * v))
        v = pmat @ v
    return back(v)


def optim2d_cov(v, a, b, cc, maxit=1000, tol=1e-6):
    """Maximize ``sum_t (v1' A(t) v2)^2 + 2 v1' B v2`` under unit norms.

    ``a`` has shape ``(p1, p2, n)`` (or is ``None``), ``b`` shape
    ``(p1, p2)``, ``cc`` shape ``(p1, p2, L)`` (or is ``None``). The
    constraints are ``v1' C(l) v2 = 0``.
    """
    v = [np.asarray(vk, dtype=float).reshape(-1) for vk in v]
    p = [vk.size for vk in v]
    b = np.asarray(b, dtype=float).reshape(p)
    n = a.shape[2] if a is not None else 1
    azero = a is None or not np.any(a)
    northo = cc.shape[-1] if cc is not None else 0

    # Trivial case: A(t) = 0 for all t and no constraint
    if azero and cc is None:
        if not np.any(b):
            return [np.zeros(pk) for pk in p]
        u, _, vt = top_svd(b, 1)
        return [u[:, 0], vt[0, :]]

    # Trivial case: A(t) = 0 for all t and B = 0
    # R-DIFF E5: in the second branch the R function returns a list of the
    # wrong length (misplaced parenthesis)
    if azero and cc is not None and not np.any(b) and northo < max(p):
        if northo < p[0]:
            qnull, _ = qr_null(cc[:, 0, :])
            e = np.zeros(p[1])
            e[0] = 1.0
            return [qnull[:, 0].copy(), e]
        qnull, _ = qr_null(cc[0, :, :])
        e = np.zeros(p[0])
        e[0] = 1.0
        return [e, qnull[:, 0].copy()]

    # MAIN LOOP
    # R-DIFF D4: the contractions below are the general formulas. With a
    # quadratic term and a first mode of dimension 1, the R function lays
    # the data out in the wrong order.
    objective = np.zeros(int(maxit))
    for it in range(int(maxit)):
        # Update canonical vector in dimension 1
        aa = None if azero else np.tensordot(a, v[1], axes=([1], [0]))  # p1 x n
        bb = b @ v[1]
        ccmat = None if cc is None else np.tensordot(cc, v[1], axes=([1], [0]))
        v[0] = optim1d_cov(aa, bb, ccmat)

        # Update canonical vector in dimension 2
        aa = None if azero else np.tensordot(v[0], a, axes=([0], [0]))  # p2 x n
        if _compat.LAYOUT and not azero and p[0] == 1:
            # behavior of the R function: the values are laid out by rows of
            # the individuals instead of rows of the second mode
            aa = (a[0].T * v[0][0]).reshape(-1, order="F").reshape((p[1], n), order="F")
        bb = b.T @ v[0]
        ccmat = None if cc is None else np.tensordot(v[0], cc, axes=([0], [0]))
        v[1] = optim1d_cov(aa, bb, ccmat)

        # Calculate objective
        lin = (2.0 / n) * float(bb @ v[1])
        objective[it] = lin if azero else float(np.mean((aa.T @ v[1]) ** 2)) + lin

        # Check convergence
        if it > 0 and abs(objective[it] - objective[it - 1]) <= max(
            1e-15, tol * objective[it - 1]
        ):
            break
    return v


def _contract_others(arr, v, k, d):
    """Contract the first ``d`` axes of ``arr`` except axis ``k`` with ``v``."""
    others = [j for j in range(d) if j != k]
    return tnsr_vec_prod(arr, [v[j] for j in others], others)


def optim_gen_cov(v, a, b, cc, maxit=1000, tol=1e-6):
    """Maximize ``sum_t <v, a(t)>^2 + 2 <v, b>`` over rank-1 tensors ``v``
    of unit norm subject to ``<c(l), v> = 0``.

    ``a`` has ``d + 1`` axes (or is ``None``), ``b`` has ``d`` axes and
    ``cc`` has ``d + 1`` axes (or is ``None``).
    """
    v = [np.asarray(vk, dtype=float).reshape(-1) for vk in v]
    d = len(v)
    azero = a is None or not np.any(a)

    # Trivial case
    if azero and cc is None:
        return tnsr_rk1(b, scale=True, maxit=maxit, tol=tol)

    # MAIN LOOP
    objective = -np.inf
    aa = None
    bb = None
    for it in range(int(maxit)):
        objective_old = objective

        # Update canonical vector in dimension k = 1,...,d
        for k in range(d):
            aa = None if azero else _contract_others(a, v, k, d)  # p_k x n
            bb = _contract_others(b, v, k, d)
            ccmat = None if cc is None else _contract_others(cc, v, k, d)
            v[k] = optim1d_cov(aa, bb, ccmat)

        # Calculate objective
        lin = 2.0 * float(np.sum(bb * v[d - 1]))
        objective = lin if azero else float(np.sum((aa.T @ v[d - 1]) ** 2)) + lin

        # Check convergence
        if it > 0:
            delta = objective - objective_old
            if delta <= tol * objective_old:
                break
    return v


# ---------------------------------------------------------------------------
# Sum of correlations
# ---------------------------------------------------------------------------


def optim_block_cor(v, obj, scale, cc, maxit, tol):
    """Update the canonical weights of one dataset (sum of correlations).

    Parameters
    ----------
    v : list of numpy.ndarray
        Current canonical vectors of the dataset.
    obj : numpy.ndarray
        Tensor of the linear objective.
    scale : numpy.ndarray
        Data tensor of the dataset (scaling constraint).
    cc : numpy.ndarray or None
        Orthogonality constraints (last axis indexes the constraints).
    """
    if len(v) == 1:
        return [optim1d_cor(obj, scale, cc)]
    if len(v) == 2:
        return optim2d_cor(v, obj, scale, cc, maxit, tol)
    if len(v) == 3:
        return optim3d_cor(v, obj, scale, cc, maxit, tol)
    return optim_gen_cor(v, obj, scale, cc, maxit, tol)


def optim1d_cor(a, b, cc):
    """Maximize ``a'v`` subject to ``(1/n) v'BB'v = 1`` and ``C'v = 0``.

    ``a`` is a vector of length ``p``, ``b`` a ``p x n`` matrix, ``cc`` a
    matrix with ``p`` rows or ``None``. Returns a vector.
    """
    a = np.asarray(a, dtype=float).reshape(-1)
    p = a.size
    b = np.asarray(b, dtype=float).reshape(p, -1)
    qq = None
    if cc is not None:
        cc = np.asarray(cc, dtype=float).reshape(p, -1)
        qnull, rank = qr_null(cc)
        if rank == p:
            return np.zeros(p)
        if rank > 0:
            qq = qnull
            a = qq.T @ a
            b = qq.T @ b
    if a.size == 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.sign(a[0]) / np.sqrt(np.mean(b * b))
        if np.isnan(val):
            val = 0.0
        if qq is not None:
            return val * qq[:, 0]
        return np.array([val])
    n = b.shape[1]
    sigma = (b @ b.T) / n
    v = solve_or_pinv(sigma, a)
    s = float(np.sum(a * v))
    v = v / np.sqrt(s) if s > _EPS else np.zeros(v.size)
    if qq is not None:
        v = qq @ v
    return v


def optim2d_cor(v, a, b, cc, maxit=1000, tol=1e-6):
    """Maximize ``v1' A v2`` subject to ``(1/n) sum_t (v1' B(t) v2)^2 = 1``
    and ``v1' C(l) v2 = 0``.

    ``a`` has shape ``(p1, p2)``, ``b`` shape ``(p1, p2, n)``, ``cc`` shape
    ``(p1, p2, L)`` (or is ``None``).
    """
    v = [np.asarray(vk, dtype=float).reshape(-1) for vk in v]
    p = b.shape[:2]
    a = np.asarray(a, dtype=float).reshape(p)
    if cc is not None:
        if np.all(np.abs(cc) <= 1e-14):
            cc = None
        elif any(pk == 1 for pk in p):
            return [np.zeros(pk) for pk in p]

    # MAIN LOOP
    objective = -np.inf
    for it in range(int(maxit)):
        objective_old = objective

        # Update canonical vector in dimension 1
        aa = a @ v[1]
        bb = np.tensordot(b, v[1], axes=([1], [0]))  # p1 x n
        ccmat = None if cc is None else np.tensordot(cc, v[1], axes=([1], [0]))
        v[0] = optim1d_cor(aa, bb, ccmat)

        # Update canonical vector in dimension 2
        aa = a.T @ v[0]
        bb = np.tensordot(v[0], b, axes=([0], [0]))  # p2 x n
        ccmat = None if cc is None else np.tensordot(v[0], cc, axes=([0], [0]))
        v[1] = optim1d_cor(aa, bb, ccmat)

        # Calculate objective
        objective = float(np.sum(aa * v[1]))

        # Check convergence
        if it > 0 and abs(objective - objective_old) <= max(
            1e-15, tol * abs(objective_old)
        ):
            break
    return v


def optim3d_cor(v, a, b, cc, maxit=1000, tol=1e-6):
    """Maximize ``<v, a>`` over rank-1 tensors ``v`` of order 3 subject to
    ``(1/n) sum_t <v, b(t)>^2 = 1`` and ``<c(l), v> = 0``.

    ``a`` has shape ``(p1, p2, p3)``, ``b`` shape ``(p1, p2, p3, n)``, ``cc``
    shape ``(p1, p2, p3, L)`` (or is ``None``).

    Notes
    -----
    As in the R function, the convergence test is also made in the first
    iteration, where the previous objective value is ``-Inf`` and the test is
    met: each call makes a single pass over the three modes.
    """
    v = [np.asarray(vk, dtype=float).reshape(-1) for vk in v]
    if cc is not None and np.all(np.abs(cc) <= 1e-14):
        cc = None

    # MAIN LOOP
    objective = -np.inf
    for _ in range(int(maxit)):
        objective_old = objective

        # Update canonical vector in dimension k = 1,2,3
        aa = None
        for k in range(3):
            aa = _contract_others(a, v, k, 3)
            bb = _contract_others(b, v, k, 3)  # p_k x n
            ccmat = None if cc is None else _contract_others(cc, v, k, 3)
            v[k] = optim1d_cor(aa, bb, ccmat)

        # Calculate objective
        objective = float(np.sum(aa * v[2]))

        # Check convergence
        if abs(objective - objective_old) <= max(1e-15, tol * abs(objective_old)):
            break
    return v


def optim_gen_cor(v, a, b, cc, maxit=1000, tol=1e-6):
    """Maximize ``<v, a>`` over rank-1 tensors ``v`` of any order subject to
    ``(1/n) sum_t <v, b(t)>^2 = 1`` and ``<c(l), v> = 0``.

    ``a`` has ``d`` axes, ``b`` and ``cc`` have ``d + 1`` axes.

    Notes
    -----
    The R function stops with an error in its second iteration (R >= 4.3).
    Here the objective monitored for convergence is the linear form
    ``<v, a>``, as in the functions for orders 2 and 3.
    """
    v = [np.asarray(vk, dtype=float).reshape(-1) for vk in v]
    d = len(v)

    # MAIN LOOP
    objective = -np.inf
    for it in range(int(maxit)):
        objective_old = objective

        # Update canonical vector in dimension k = 1,...,d
        aa = None
        for k in range(d):
            aa = _contract_others(a, v, k, d)
            bb = _contract_others(b, v, k, d)  # p_k x n
            ccmat = None if cc is None else _contract_others(cc, v, k, d)
            v[k] = optim1d_cor(aa, bb, ccmat)

        # Calculate objective
        # R-DIFF E1: the R function stops with an error here (R >= 4.3)
        objective = float(np.sum(aa * v[d - 1]))

        # Check convergence
        if it > 0 and abs(objective - objective_old) <= max(
            1e-15, tol * abs(objective_old)
        ):
            break
    return v
