"""Optimality diagnostics: Karush-Kuhn-Tucker (KKT) equations and Hessian
matrix of the Lagrange function."""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from ._utils import Bunch, as_data_list, to_vmat
from .core import check_arguments
from .tensor import tnsr_vec_prod

__all__ = ["kkt", "hessian"]

_QR_TOL = 1e-7  # tolerance of R's qr() for the numerical rank


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fit_weights(fit, m):
    """Canonical weights of a fit as an ``(m, r)`` object array."""
    v, _ = to_vmat(fit["v"])
    if v.shape[0] != m:
        raise ValueError("'fit' must have canonical weights for each dataset in 'x'.")
    return v


def _objective_weights(w, m):
    """Objective weights saved in a fit: an ``(m, m)`` matrix."""
    w = np.asarray(w, dtype=float)
    if w.shape != (m, m):
        raise ValueError(
            "The objective weights saved in 'fit' must form a square matrix "
            "with as many rows as there are datasets in 'x'."
        )
    return w


def _previous_components(call_args, r):
    """Components calculated before each component.

    The components are returned by decreasing objective value, which can
    differ from the order of calculation. Item ``l`` of the result holds the
    indices (in the returned order, increasing) of the components that were
    calculated before component ``l``: those subject to orthogonality
    constraints with it. Fits without ``comp_order`` are taken to be in the
    order of calculation.
    """
    comp_order = call_args.get("comp_order")
    if comp_order is None:
        comp_order = np.arange(r)
    comp_order = np.asarray(comp_order).reshape(-1)
    if comp_order.size != r:
        raise ValueError(
            "'comp_order' must have one value per canonical component of 'fit'."
        )
    return [np.flatnonzero(comp_order < comp_order[l]) for l in range(r)]


def _mode_products(xi, vil):
    """Products of a dataset with all the vectors of a rank-1 tensor but one.

    Item ``k`` of the result is the array of shape ``(p_k, n)`` obtained by
    contracting the dataset with the vectors of ``vil`` in all modes except
    mode ``k`` (and except the last mode, the individuals).
    """
    d = xi.ndim - 1
    n = xi.shape[-1]
    out = []
    for k in range(d):
        others = [j for j in range(d) if j != k]
        tv = tnsr_vec_prod(xi, [vil[j] for j in others], others)
        out.append(np.asarray(tv, dtype=float).reshape(xi.shape[k], n))
    return out


def _gradfun(x, y=None):
    """Gradient of the inner product of two rank-1 tensors (auxiliary).

    Gradient of ``prod_k <x[k], y[k]>`` with respect to the vectors of ``x``,
    stacked over the modes. With ``y`` omitted, half the gradient of the
    squared norm of ``x``.
    """
    if y is None:
        y = x
    d = len(x)
    if d == 1:
        return np.array(y[0], dtype=float)
    cp = np.array([np.sum(x[k] * y[k]) for k in range(d)])
    return np.concatenate([np.prod(np.delete(cp, k)) * y[k] for k in range(d)])


def _nrm2(z):
    """Euclidean norm of a vector (BLAS ``dnrm2``; 0 for an empty vector)."""
    return float(np.linalg.norm(z)) if z.size else 0.0


def _qr_pivot(a, tol=_QR_TOL):
    """Independent columns of a matrix, chosen as R's ``qr`` chooses them.

    Port of the limited column pivoting of LINPACK's ``dqrdc2``, the routine
    behind R's ``qr``: the columns are processed from left to right by
    Householder transformations and a column whose norm, once the previous
    columns have been swept out, has fallen below ``tol`` times its original
    norm is moved to the end.

    Returns
    -------
    pivot : numpy.ndarray
        Permutation of the columns (R's ``qr(a)$pivot``, numbered from 0).
    rank : int
        Numerical rank (R's ``qr(a)$rank``). The columns ``pivot[:rank]`` are
        the independent ones; the others are aliased.
    """
    x = np.array(a, dtype=float, order="F")
    n, p = x.shape
    pivot = np.arange(p)
    # Norms of the columns: current (qraux) and original (work2)
    qraux = np.array([_nrm2(x[:, j]) for j in range(p)])
    work2 = np.where(qraux == 0.0, 1.0, qraux)
    k = p  # the columns from position k on have been found negligible
    for l in range(min(n, p)):
        # Cycle the columns from l to p left-to-right until one with
        # non-negligible norm is located. A column is considered to have
        # become negligible if its norm has fallen below tol times its
        # original norm.
        while l < k and qraux[l] < work2[l] * tol:
            x[:, l:] = np.roll(x[:, l:], -1, axis=1)
            pivot[l:] = np.roll(pivot[l:], -1)
            qraux[l:] = np.roll(qraux[l:], -1)
            work2[l:] = np.roll(work2[l:], -1)
            k -= 1
        if l == n - 1:
            continue
        # Householder transformation for column l
        nrmxl = _nrm2(x[l:, l])
        if nrmxl == 0.0:
            continue
        if x[l, l] != 0.0:
            nrmxl = float(np.copysign(nrmxl, x[l, l]))
        x[l:, l] /= nrmxl
        x[l, l] += 1.0
        # Apply the transformation to the remaining columns, updating the norms
        for j in range(l + 1, p):
            t = -np.dot(x[l:, l], x[l:, j]) / x[l, l]
            x[l:, j] += t * x[l:, l]
            if qraux[j] == 0.0:
                continue
            tt = max(1.0 - (abs(x[l, j]) / qraux[j]) ** 2, 0.0)
            if abs(tt) < 1e-6:
                qraux[j] = _nrm2(x[l + 1:, j])
            else:
                qraux[j] *= np.sqrt(tt)
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    return pivot, int(min(k, n))


def _ols(g, y):
    """Regress a vector on the columns of a matrix as R's ``qr`` does.

    Counterpart of ``qr.coef`` and ``qr.resid``: least squares on the
    independent columns of ``g``. The coefficients of the aliased columns
    (``NA`` in R) are set to zero.

    Returns the coefficients (one per column of ``g``) and the residuals.
    """
    coef = np.zeros(g.shape[1])
    pivot, rank = _qr_pivot(g)
    if rank == 0:
        return coef, np.array(y, dtype=float)
    keep = pivot[:rank]
    q, rmat = np.linalg.qr(g[:, keep])
    qty = q.T @ y
    coef[keep] = sla.solve_triangular(rmat, qty)
    return coef, y - q @ qty


# ---------------------------------------------------------------------------
# KKT equations
# ---------------------------------------------------------------------------


def kkt(x, fit):
    """Solve the Karush-Kuhn-Tucker (KKT) equations of tensor MCCA.

    Returns the gradients of the objective function and of the constraint
    functions (scaling and orthogonality constraints), the associated
    Lagrange multipliers and the residuals of the KKT equations.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets. The last axis of each array indexes the
        individuals. A one-dimensional array is a dataset with a single
        variable.
    fit : Bunch
        Result of a call to :func:`mcca_cov` or :func:`mcca_cor` on ``x``.

    Returns
    -------
    Bunch
        Let ``(p_i1, ..., p_id_i, n)`` be the shape of dataset ``i`` and
        ``P`` be the sum of all the ``p_ik``: the number of canonical weights
        of one component. The canonical weights are arranged in a vector of
        length ``P``, the datasets in order and, in each dataset, the modes
        in order: ``(v_11, ..., v_1d_1, ..., v_m1, ..., v_md_m)``. The
        components are in the order of ``fit``.

        ``grad_objective`` : numpy.ndarray of shape ``(P, r)``
            Gradient of the objective function for each component (column).
        ``grad_constraints`` : list of ``r`` numpy.ndarray
            Gradients of the constraint functions for each component: item
            ``l`` has ``P`` rows and one column per constraint. Let ``k`` be
            the number of components that were calculated before component
            ``l`` and to which it is orthogonal. In general ``k = l``
            (components numbered from 0), but the components are returned by
            decreasing objective value, which can differ from the order in
            which they were calculated. The earlier components are taken by
            increasing index.

            * Block constraints (``scope="block"``) with orthogonality of the
              scores: ``m * (k + 1)`` columns. Column ``c * m + i`` is the
              orthogonality constraint with the ``c``-th earlier component in
              dataset ``i`` (``c < k``); the last ``m`` columns are the
              scaling constraints of the datasets.
            * Global constraints (``scope="global"``): ``k + 1`` columns, one
              per earlier component followed by the scaling constraint.
            * Block constraints with orthogonality of the weights: one column
              for each earlier component, dataset and mode in which
              orthogonality is enforced (nested in this order), followed by
              the ``m`` scaling constraints of the datasets.
        ``multipliers`` : list of ``r`` numpy.ndarray
            Lagrange multipliers, in the order of the columns of
            ``grad_constraints``. Item ``l`` is a one-dimensional array with
            one value per column, except for block constraints with
            orthogonality of the scores, where it is an array of shape
            ``(m, k + 1)`` whose entry ``[i, c]`` is the multiplier of column
            ``c * m + i``. Redundant constraints have a zero multiplier.
        ``residuals`` : numpy.ndarray of shape ``(P, r)``
            KKT residuals for each component (column).

    Notes
    -----
    The KKT equations are first-order necessary conditions for a solution of
    a constrained optimization problem to be locally optimal.

    For each component, the gradient of the objective function is regressed
    on the gradients of the constraint functions by ordinary least squares.
    The regression coefficients are taken as Lagrange multipliers and the
    regression residuals are the KKT residuals. If the KKT residuals are not
    close to zero (up to the optimization error), the solution is not a local
    optimizer. The gradients of the constraints and the multipliers are
    needed to calculate the Hessian matrix of the Lagrange function and its
    projection (see :func:`hessian`).

    The objective function used here is half the objective value reported by
    :func:`mcca_cov` and :func:`mcca_cor`: each pair of distinct datasets is
    counted once instead of twice. Accordingly, ``grad_objective`` is half
    the gradient of the reported objective value. The Lagrange multipliers
    and the function :func:`hessian` follow the same convention. This scaling
    does not change whether the KKT residuals are zero.

    The regression follows R's ``qr``: a constraint is redundant when the
    part of its gradient that is orthogonal to the gradients of the previous
    constraints (in the order of the columns) has norm less than ``1e-7``
    times the norm of the gradient.

    References
    ----------
    Nocedal and Wright (2006). Numerical Optimization, Chapter 12.
    """
    # Numeric vectors are datasets with a single feature
    x = as_data_list(x)
    call_args = fit["call_args"]

    # Check compatibility of arguments
    check_arguments(x, fit["v"], call_args["w"])

    # Calculate data dimensions
    m = len(x)
    p = [xi.shape[:-1] for xi in x]
    n = x[0].shape[-1]

    # Extract relevant quantities
    v = _fit_weights(fit, m)
    r = v.shape[1]
    w = _objective_weights(call_args["w"], m)
    scope = call_args["scope"]
    ortho = call_args["ortho_type"]
    objective = call_args["objective_type"]
    ortho_cnstr = call_args.get("ortho_cnstr")

    # Components subject to orthogonality constraints with each component:
    # those calculated before it. The components are returned by decreasing
    # objective value, which can differ from the order of calculation.
    prev = _previous_components(call_args, r)

    sump = [int(sum(pi)) for pi in p]
    cumsump = np.concatenate(([0], np.cumsum(sump))).astype(int)
    pp = int(cumsump[m])
    axis_cnstr = ortho == "weight" and scope == "block"

    def axisgradfun(l):
        # Gradients of blockwise orthogonality constraints on canonical
        # weights. For each previous component ll, dataset i, and mode k on
        # which orthogonality is enforced between components ll and l, the
        # constraint is < v(i,ll)[k], v(i,l)[k] > = 0.
        out = []
        for ll in prev[l]:
            for i in range(m):
                modes = None if ortho_cnstr is None else ortho_cnstr[i, ll, l]
                if modes is None:
                    continue
                for k in np.atleast_1d(modes):
                    k = int(k)
                    start = cumsump[i] + int(sum(p[i][:k]))
                    g = np.zeros(pp)
                    g[start:start + p[i][k]] = v[i, ll][k]
                    out.append(g)
        if not out:
            return np.zeros((pp, 0))
        return np.column_stack(out)

    # Calculate gradients
    grad_obj = np.zeros((pp, r))
    grad_cnstr = []
    score = np.asarray(fit["block_score"], dtype=float).reshape((n, m, r), order="F") / n
    if ortho == "score" and scope == "global":
        global_score = np.asarray(fit["global_score"], dtype=float).reshape(
            (n, r), order="F") / n
    for l in range(r):
        # Number of constraints (per dataset if scope is block). The last one
        # is the scaling constraint. Mode-specific constraints are added later.
        pl = prev[l]
        npv = len(pl)
        nc = 1 if axis_cnstr else npv + 1
        gcl = np.zeros((pp, nc * m if scope == "block" else nc))
        for i in range(m):
            rows = slice(cumsump[i], cumsump[i + 1])
            cols = np.arange(nc) * m + i if scope == "block" else np.arange(nc)

            # Gradient of objective function
            tvprod = np.vstack(_mode_products(x[i], v[i, l]))
            scorei = score[:, :, l] @ w[:, i]
            grad_obj[rows, l] = tvprod @ scorei

            # Gradient of scaling constraint
            mat = np.empty((sump[i], nc))
            if objective == "cor":
                mat[:, nc - 1] = tvprod @ score[:, i, l]
            elif objective == "cov" and scope == "block":
                mat[:, nc - 1] = np.concatenate(v[i, l])
            else:
                mat[:, nc - 1] = _gradfun(v[i, l])

            # Gradient of orthogonality constraints
            if npv > 0 and not axis_cnstr:
                if ortho == "weight":  # ortho == "weight" and scope == "global"
                    for c in range(npv):
                        mat[:, c] = _gradfun(v[i, l], v[i, pl[c]])
                elif ortho == "score" and scope == "block":
                    mat[:, :npv] = tvprod @ score[:, i, :][:, pl]
                else:  # ortho == "score" and scope == "global"
                    mat[:, :npv] = tvprod @ global_score[:, pl]

            gcl[rows, cols] = mat
        if npv > 0 and axis_cnstr:
            gcl = np.hstack([axisgradfun(l), gcl])
        grad_cnstr.append(gcl)

    # Regress objective gradient against constraints gradients
    coefs = []
    residuals = np.zeros((pp, r))
    for l in range(r):
        coef, residuals[:, l] = _ols(grad_cnstr[l], grad_obj[:, l])
        # (redundant constraints have a zero multiplier)
        if scope == "block" and not axis_cnstr:
            coef = coef.reshape((m, len(prev[l]) + 1), order="F")
        coefs.append(coef)

    return Bunch(grad_objective=grad_obj, grad_constraints=grad_cnstr,
                 multipliers=coefs, residuals=residuals)


# ---------------------------------------------------------------------------
# Hessian of the Lagrange function
# ---------------------------------------------------------------------------


def hessian(x, fit, grad=None):
    """Hessian matrix of the Lagrange function and its projection.

    Calculates the Hessian matrix of the Lagrange function for MCCA
    solutions, one matrix for each set of canonical weights (component). The
    projection of the Hessian matrix on the orthogonal complement of the
    gradients of the constraint functions is also returned, to help determine
    whether a solution is locally optimal.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets. The last axis of each array indexes the
        individuals. A one-dimensional array is a dataset with a single
        variable.
    fit : Bunch
        Result of a call to :func:`mcca_cov` or :func:`mcca_cor` on ``x``.
    grad : Bunch, optional
        Gradients of the constraints and Lagrange multipliers: the result of
        ``kkt(x, fit)``, which is calculated if ``grad`` is not given.

    Returns
    -------
    Bunch
        ``H`` : numpy.ndarray of shape ``(P, P, r)``
            Hessian matrices of the Lagrange function: ``H[:, :, l]`` is the
            symmetric matrix of component ``l``. ``P`` is the number of
            canonical weights of one component; rows and columns follow the
            ordering of :func:`kkt` (datasets in order and, in each dataset,
            modes in order).
        ``projH`` : list of ``r`` numpy.ndarray
            Projected Hessian matrices. Item ``l`` is ``U.T @ H[:, :, l] @ U``
            where the columns of ``U`` form an orthonormal basis of the
            space orthogonal to the gradients of the constraints of
            component ``l``. It is a square matrix whose size is the number
            of directions orthogonal to these gradients; its shape is
            ``(0, 0)`` if there is no such direction. The basis ``U`` is not
            unique: only quantities that do not depend on it, such as the
            eigenvalues of the projected matrix, are determined.

    Notes
    -----
    A necessary second-order condition for an MCCA solution to be a local
    maximizer is that ``u.T @ H @ u <= 0`` for all vectors ``u`` orthogonal
    to the gradients of the constraints at the solution, where ``H`` is the
    Hessian matrix of the Lagrange function at the solution. If
    ``u.T @ H @ u < 0`` for all such nonzero vectors, the solution is a local
    maximizer (sufficient condition). Equivalently, the eigenvalues of the
    projected Hessian matrix are nonpositive (necessary condition) or
    negative (sufficient condition).

    As in :func:`kkt`, the objective function is half the objective value
    reported by :func:`mcca_cov` and :func:`mcca_cor`.

    The gradients of the constraints are scaled to unit norm before their
    rank is determined (singular values larger than ``1e-8`` times the
    largest one), so that the number of independent constraints does not
    depend on the units of the data.

    References
    ----------
    Nocedal and Wright (2006). Numerical Optimization, Chapter 12.
    """
    # Numeric vectors are datasets with a single feature
    x = as_data_list(x)

    # Constraint gradients and Lagrange multipliers
    if grad is None:
        grad = kkt(x, fit)
    lam = grad["multipliers"]
    grad = grad["grad_constraints"]
    pp = np.asarray(grad[0]).shape[0]

    r = int(fit["call_args"]["r"])
    if len(lam) < r or len(grad) < r:
        raise ValueError(
            "'grad' must hold the constraint gradients and the Lagrange "
            "multipliers of each canonical component of 'fit'."
        )

    # Calculate Hessian matrices of Lagrange function
    H = _hessian_internal(x, fit, lam)

    # Project Hessian matrices on orthogonal of constraint gradients
    projH = []
    for l in range(r):
        # The constraint gradients are first scaled to unit norm, so that the
        # number of independent constraints does not depend on the data units
        G = np.asarray(grad[l], dtype=float)
        nrm = np.sqrt(np.sum(G * G, axis=0))
        G = G[:, nrm > 0] / nrm[nrm > 0]
        if G.shape[1] == 0:
            U = np.eye(pp)
        else:
            u, sv, _ = np.linalg.svd(G, full_matrices=True)
            rank = int(np.sum(sv > max(1e-14, sv[0] * 1e-8)))
            # Basis of the orthogonal space: no column if this space is null
            U = u[:, rank:]
        projH.append(U.T @ (H[:, :, l] @ U))

    return Bunch(H=H, projH=projH)


def _hessian_internal(x, fit, lam_all):
    """Hessian matrices of the Lagrange function (internal).

    ``x`` is a list of arrays with at least 2 axes and ``lam_all`` the list
    of Lagrange multipliers returned by :func:`kkt`. Returns an array of
    shape ``(P, P, r)``.
    """
    call_args = fit["call_args"]
    m = len(x)
    p = [xi.shape[:-1] for xi in x]
    d = [len(pi) for pi in p]
    n = x[0].shape[-1]
    r = int(call_args["r"])

    # Canonical weights + scores and objective weights
    objective = call_args["objective_type"]
    ortho = call_args["ortho_type"]
    scope = call_args["scope"]
    v = _fit_weights(fit, m)
    if v.shape[1] < r:
        raise ValueError(
            "'fit' must have canonical weights for each of its components."
        )
    score = np.asarray(fit["block_score"], dtype=float)
    score = score.reshape((n, m, -1), order="F") / n
    ortho_score_block = ortho == "score" and scope == "block"
    ortho_score_global = ortho == "score" and scope == "global"
    if ortho_score_global:
        global_score = np.asarray(fit["global_score"], dtype=float)
        global_score = global_score.reshape((n, -1), order="F") / n
    w = _objective_weights(call_args["w"], m)

    # Block indices for output matrices
    cumsump = np.concatenate(([0], np.cumsum([pk for pi in p for pk in pi])))
    cumsump = cumsump.astype(int)
    idxH = []
    count = 0
    for i in range(m):
        idxH.append([])
        for k in range(d[i]):
            idxH[i].append(slice(cumsump[count], cumsump[count + 1]))
            count += 1
    pp = int(cumsump[count])

    # Components subject to orthogonality constraints with each component:
    # those calculated before it (same convention as in function 'kkt')
    prev = _previous_components(call_args, r)

    # Build Hessian matrices
    H = np.zeros((pp, pp, r))
    for l in range(r):
        # First pass
        tvprod = []
        for i in range(m):
            tvprod.append([tv - tv.mean(axis=1, keepdims=True)  # center data
                           for tv in _mode_products(x[i], v[i, l])])

        # Second pass
        pl = prev[l]  # components with orthogonality constraints
        npv = len(pl)  # the first npv Lagrange multipliers are associated to them
        if scope == "global":
            lam = np.asarray(lam_all[l], dtype=float).reshape(-1, order="F")
        for i in range(m):
            vil = v[i, l]
            if objective == "cov":
                # Inner products with components in pl (first columns)
                # and with component l itself (last column)
                cp = np.empty((d[i], npv + 1))
                for c, ll in enumerate(list(pl) + [l]):
                    for k in range(d[i]):
                        cp[k, c] = np.sum(v[i, ll][k] * vil[k])
            if scope == "block":
                # Orthogonality constraints on canonical weights are linear in
                # each dataset and mode so that only the scaling constraints
                # matter
                lam = np.asarray(lam_all[l], dtype=float)
                if ortho == "score":
                    lam = lam.reshape((m, -1), order="F")[i, :]
                else:
                    lam = lam.reshape(-1, order="F")[-m:][[i]]
            lam_scale = lam[-1]
            # Right-multiplier vector for matrix terms x(i,t) x_(-(k,kk)) v(i,l)
            scorei = score[:, :, l] @ w[:, i]
            if objective == "cor":
                scorei = scorei - lam_scale * score[:, i, l]
            if ortho_score_block and npv > 0:
                scorei = scorei - score[:, i, :][:, pl] @ lam[:npv]
            if ortho_score_global and npv > 0:
                scorei = scorei - global_score[:, pl] @ lam[:npv]
            for j in range(i + 1):
                # Multiplicative constant for matrix terms
                # x(i,t) x_(-k) v(i,l) (x(j,t) x_(-kk) v(j,l))^T
                test = objective == "cor" and i == j
                cst = (w[i, j] - (lam_scale if test else 0.0)) / n
                for k in range(d[i]):
                    for kk in range(d[j]):
                        idxrow = idxH[i][k]
                        idxcol = idxH[j][kk]
                        acc = np.zeros((p[i][k], p[j][kk]))
                        if cst != 0:  # obj + scale (cor)
                            acc = cst * (tvprod[i][k] @ tvprod[j][kk].T)
                        if i > j:
                            H[idxrow, idxcol, l] = acc
                            continue
                        if k != kk:  # obj + scale (cor) + ortho (score)
                            others = [a for a in range(d[i]) if a not in (k, kk)]
                            vs = [vil[a] for a in others] + [scorei]
                            tvprod2 = tnsr_vec_prod(x[i], vs, others + [d[i]])
                            if k > kk:
                                tvprod2 = tvprod2.T
                            acc = acc + tvprod2
                        if k == kk and objective == "cov":  # scale (cov)
                            val = lam_scale * np.prod(np.delete(cp[:, npv], k))
                            acc = acc - val * np.eye(p[i][k])
                        if k != kk and objective == "cov":  # scale (cov)
                            val = 2 * lam_scale * np.prod(
                                np.delete(cp[:, npv], [k, kk]))
                            acc = acc - val * np.outer(vil[k], vil[kk])
                        if (k != kk and npv > 0 and ortho == "weight"
                                and scope == "global"):  # ortho (weight)
                            for c in range(npv):
                                vill = v[i, pl[c]]
                                val = lam[c] * np.prod(np.delete(cp[:, c], [k, kk]))
                                acc = acc - val * np.outer(vill[k], vill[kk])
                        H[idxrow, idxcol, l] = acc
                if i > j:
                    idxrow = slice(idxH[i][0].start, idxH[i][-1].stop)
                    idxcol = slice(idxH[j][0].start, idxH[j][-1].stop)
                    H[idxcol, idxrow, l] = H[idxrow, idxcol, l].T

    return H
