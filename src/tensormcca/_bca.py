"""Optimization algorithms for one canonical component (internal):
block coordinate ascent and gradient-based methods."""

from __future__ import annotations

from itertools import product

import numpy as np

from . import _compat
from ._optim import optim_block_cor, optim_block_cov
from ._utils import (
    Bunch,
    as_rng,
    new_vmat,
    optimize_max,
    qr_null,
    qr_rank,
    top_eigenvector,
    top_left_singular_vector,
)
from .core import _gradient, _scale_vmat, _scores, objective_internal
from .tensor import tnsr_vec_prod


def _copy(v):
    return [[np.array(vk, dtype=float).reshape(-1) for vk in vi] for vi in v]


def _stack_constraints(ortho, i):
    """Constraints of dataset ``i`` as one array (last axis = constraints)."""
    if ortho is None:
        return None
    return np.stack([np.asarray(o, dtype=float) for o in ortho[i]], axis=-1)


def _say(verbose, it, value):
    if verbose:
        print(f"Iteration {it} Objective {value:.6g}")


# ---------------------------------------------------------------------------
# Sum of covariances, block constraints
# ---------------------------------------------------------------------------


def mcca_cov_bca_block(x, v, w, ortho, sweep, maxit, tol, verbose, rng=None):
    """Maximize the sum of covariances under block scaling constraints on the
    canonical weights and block orthogonality constraints on the scores.

    ``ortho`` is ``None`` or, for each dataset, a list of arrays with the
    dimensions of the canonical tensor.
    """
    m = len(x)
    n = x[0].shape[-1]
    d = [xi.ndim - 1 for xi in x]
    p = [xi.shape[:-1] for xi in x]
    v = _copy(v)
    maxit = int(maxit)

    objective = [objective_internal(x, v, w)]
    _say(verbose, 0, objective[0])

    score = np.zeros((n, m))  # canonical scores <X_it, v_i>
    s = np.diag(w).copy()  # scaling term
    s[s == 0] = 1.0
    idxi = list(range(m))
    cc = [_stack_constraints(ortho, i) for i in range(m)]
    if sweep == "random":
        rng = as_rng(rng)
    lastidx = None

    # Block coordinate ascent
    it = 0
    for it in range(1, maxit + 1):
        if sweep == "random":
            idxi = [int(i) for i in rng.permutation(m)]
        for ii in range(m):
            i = idxi[ii]
            # Calculate the scores <X_jt, v_j>. After the first iteration,
            # only the scores of the previous dataset need being updated
            if it == 1 and ii == 0:
                idxj = idxi[1:]
            elif ii == 0:
                idxj = [lastidx]
            else:
                idxj = [idxi[ii - 1]]
            for j in idxj:
                score[:, j] = tnsr_vec_prod(x[j], v[j], list(range(d[j])))

            # Set up quadratic program
            a = None if w[i, i] == 0 else x[i]  # quadratic component
            if m == 1:  # linear component
                b = np.zeros(p[i])
            else:
                others = [j for j in range(m) if j != i]
                coef = score[:, others] @ (w[others, i] / s[i])
                b = tnsr_vec_prod(x[i], coef, d[i])

            # Update canonical vectors
            v[i] = optim_block_cov(v[i], a, b, cc[i], maxit, tol)
        lastidx = idxi[m - 1]

        # Calculate objective value
        objective.append(objective_internal(x, v, w))
        _say(verbose, it, objective[it])

        # Check convergence
        if it > 1:
            delta = abs(objective[it] - objective[it - 1])
            if delta <= tol * abs(objective[it - 1]):
                break

    return Bunch(v=v, objective=objective[it], iters=it, trace=np.array(objective))


# ---------------------------------------------------------------------------
# Sum of covariances, global constraints
# ---------------------------------------------------------------------------


def _unit(x, default):
    """Unit-norm direction of ``x``, or ``default`` if ``x`` is zero."""
    s = np.max(np.abs(x))
    if s == 0:
        return default
    x = x / s  # avoid underflow
    return x / np.sqrt(np.sum(x * x))


def mcca_cov_bca_global(x, v, w, ortho, sweep, maxit, tol, verbose, rng=None):
    """Maximize the sum of covariances under global scaling and orthogonality
    constraints.

    ``ortho`` is ``None`` or, for each dataset, a list of constraints: rank-1
    tensors (constraints on the canonical weights) or arrays with the
    dimensions of the canonical tensor (constraints on the scores).
    """
    m = len(x)
    n = x[0].shape[-1]
    d = [xi.ndim - 1 for xi in x]
    p = [xi.shape[:-1] for xi in x]
    v = _copy(v)
    maxit = int(maxit)

    # Work with scale-free objective weights
    wmax = float(np.max(w))
    w = w / wmax

    objective = [objective_internal(x, v, w)]
    _say(verbose, 0, wmax * objective[0])

    # Identify type of orthogonality constraints
    if ortho is None:
        ortho_type = "none"
        northo = 0
    else:
        ortho_type = "weight" if isinstance(ortho[0][0], (list, tuple)) else "score"
        northo = len(ortho[0])

    # Define the blocks of optimization variables: one mode per dataset
    ngroups = int(np.prod(d))
    if sweep == "cyclical":
        # all combinations of modes, the first dataset varying fastest
        combos = [c[::-1] for c in product(*[range(di) for di in reversed(d)])]
        group = np.array(combos, dtype=int).T.reshape(m, ngroups)
    else:
        rng = as_rng(rng)

    # Directions (unit-norm vectors) of the canonical vectors. If a canonical
    # vector is zero, a direction is still needed to update the canonical
    # vectors of the same dataset in the other modes: the previous direction
    # is retained or, lacking one, a constant vector is used.
    dirs = [
        [_unit(vk, np.full(vk.size, 1.0 / np.sqrt(vk.size))) for vk in vi] for vi in v
    ]

    # Test if the objective weights are separable, i.e. w = a a'
    separable_w = qr_rank(w) == 1
    wsep = np.sqrt(np.diag(w)) if separable_w else np.ones(m)

    it = 0
    for it in range(1, maxit + 1):
        # Determine blocks of variables to update in each dataset
        # in case of a random sweeping pattern
        if sweep == "random":
            group = np.column_stack(
                [[int(rng.integers(0, di)) for di in d] for _ in range(ngroups)]
            ).reshape(m, ngroups)

        for g in range(ngroups):
            # Create block matrix of tensor-vector products between X_it and
            # the vectors v_il in all modes except the selected one. Each
            # block corresponds to one dataset; blocks are stacked vertically
            pg = [p[i][group[i, g]] for i in range(m)]
            end = np.cumsum(pg)
            start = end - np.array(pg)
            xv = np.zeros((int(end[-1]), n))
            vortho = np.zeros((int(end[-1]), northo)) if ortho is not None else None
            for i in range(m):
                k = int(group[i, g])  # selected mode for optimization
                others = [j for j in range(d[i]) if j != k]
                dothers = [dirs[i][j] for j in others]
                rows = slice(int(start[i]), int(end[i]))
                tvprod = tnsr_vec_prod(x[i], dothers, others)  # p_k x n
                xv[rows, :] = wsep[i] * tvprod

                # Set up orthogonality constraints
                if ortho_type == "weight":
                    for l in range(northo):
                        o = ortho[i][l]
                        iprod = np.prod(
                            [np.sum(dj * o[j]) for dj, j in zip(dothers, others)]
                        )
                        vortho[rows, l] = np.asarray(o[k]) * iprod
                elif ortho_type == "score":
                    for l in range(northo):
                        vortho[rows, l] = tnsr_vec_prod(ortho[i][l], dothers, others)

            # Find basis of solution space
            qq = None
            if ortho is not None:
                qnull, rank = qr_null(vortho)
                if rank == vortho.shape[0]:
                    continue  # degenerate case
                if rank > 0:
                    qq = qnull
                elif _compat.ZERO_CONSTRAINTS:
                    qq = np.eye(vortho.shape[0])[:, 1:]
                # R-DIFF D3: otherwise no constraint if the rank is zero

            # Update canonical vectors and objective value
            if separable_w:
                # Case: objective weight matrix separable (SVD)
                if qq is not None:
                    xv = qq.T @ xv
                vg = top_left_singular_vector(xv)
            else:
                # Case: objective weight matrix nonseparable (EVD)
                xv = xv @ xv.T
                for i in range(m):
                    for j in range(m):
                        xv[start[i] : end[i], start[j] : end[j]] *= w[i, j]
                # Project on orthogonality constraints
                if qq is not None:
                    xv = qq.T @ xv @ qq
                vg = top_eigenvector(xv)

            # Update canonical weight vectors
            if qq is not None:
                vg = qq @ vg
            for i in range(m):
                k = int(group[i, g])
                part = vg[int(start[i]) : int(end[i])]
                v[i] = [dk.copy() for dk in dirs[i]]
                v[i][k] = part * np.sqrt(m)
                dirs[i][k] = _unit(part, dirs[i][k])

        # Balance canonical weight vectors
        v = _scale_list(v, "norm", "global")
        objective.append(objective_internal(x, v, w))
        _say(verbose, it, wmax * objective[it])

        # Check convergence
        if it > 1:
            delta = abs(objective[it] - objective[it - 1])
            if delta <= tol * abs(objective[it - 1]):
                break

    # Report objective values for the original objective weights
    return Bunch(
        v=v,
        objective=wmax * objective[it],
        iters=it,
        trace=wmax * np.array(objective),
    )


def _scale_list(v, type, scope, x=None):
    """Scale a list of rank-1 tensors (one component)."""
    vmat = new_vmat(len(v), 1)
    for i in range(len(v)):
        vmat[i, 0] = v[i]
    out = _scale_vmat(vmat, type, scope, x)
    return [out[i, 0] for i in range(len(v))]


# ---------------------------------------------------------------------------
# Sum of correlations
# ---------------------------------------------------------------------------


def _satisfies(v, cc, tol=1e-8):
    """True if the canonical tensors are orthogonal to their constraints.

    ``cc[i]`` is ``None`` or the array of the constraints of dataset ``i``
    (last axis = constraints). The test is on the cosine of the angle
    between the canonical tensor and each constraint, so it does not depend
    on the scale of the data or of the weights.
    """
    for vi, ci in zip(v, cc):
        if ci is None:
            continue
        d = len(vi)
        cp = np.atleast_1d(tnsr_vec_prod(ci, vi, list(range(d))))
        nrmv = np.prod([np.sqrt(np.sum(vk * vk)) for vk in vi])
        nrmc = np.sqrt(np.sum(ci * ci, axis=tuple(range(d))))
        if not np.all(np.abs(cp) <= tol * nrmv * nrmc):
            return False
    return True


def mcca_cor_bca(x, v, w, ortho, sweep, maxit, tol, verbose, rng=None):
    """Maximize the sum of correlations one dataset at a time.

    ``ortho`` is ``None`` or, for each dataset, a list of arrays with the
    dimensions of the canonical tensor.
    """
    m = len(x)
    n = x[0].shape[-1]
    d = [xi.ndim - 1 for xi in x]
    p = [xi.shape[:-1] for xi in x]
    v = _copy(v)
    maxit = int(maxit)

    objective = [objective_internal(x, v, w)]
    _say(verbose, 0, objective[0])

    cc = [_stack_constraints(ortho, i) for i in range(m)]

    # The best point seen is returned.
    # R-DIFF F1, CORRECTION OF THE R ALGORITHM (see _compat.START): the
    # starting point is a candidate only if it satisfies the orthogonality
    # constraints. The R function takes it in any case, and then returns a
    # solution that violates the constraints when no later point has a larger
    # objective value. All later points satisfy the constraints.
    vbest = _copy(v)
    start_ok = _compat.START or _satisfies(v, cc)
    objective_best = objective[0] if start_ok else -np.inf

    score = np.zeros((n, m))  # canonical scores <X_it, v_i>
    idxi = list(range(m))
    if sweep == "random":
        rng = as_rng(rng)
    lastidx = None

    it = 0
    for it in range(1, maxit + 1):
        if sweep == "random":
            idxi = [int(i) for i in rng.permutation(m)]
        for ii in range(m):
            i = idxi[ii]
            # Calculate the inner products <X_jt, v_j>. After the first
            # iteration, only those of the previous dataset need an update
            if it == 1 and ii == 0:
                idxj = idxi[1:]
            elif ii == 0:
                idxj = [lastidx]
            else:
                idxj = [idxi[ii - 1]]
            for j in idxj:
                score[:, j] = tnsr_vec_prod(x[j], v[j], list(range(d[j])))

            # Set up linear program
            if m == 1:
                a = np.zeros(p[i])
            else:
                others = [j for j in range(m) if j != i]
                coef = score[:, others] @ (w[others, i] / n)
                a = tnsr_vec_prod(x[i], coef, d[i])

            # Update canonical vectors
            v[i] = optim_block_cor(v[i], a, x[i], cc[i], maxit, tol)
        lastidx = idxi[m - 1]

        # Calculate objective value
        objective.append(objective_internal(x, v, w))
        if objective[it] > objective_best:
            vbest = _copy(v)
            objective_best = objective[it]
        _say(verbose, it, objective[it])

        # Check convergence
        if it > 1 and abs(objective[it] - objective[it - 1]) <= tol * max(
            1.0, objective[it - 1]
        ):
            break

    if objective_best == -np.inf:
        # no point with a defined objective value after the starting point
        vbest = _copy(v)
        objective_best = objective[it]

    vmat = new_vmat(m, 1)
    for i in range(m):
        vmat[i, 0] = vbest[i]
    return Bunch(
        v=vbest,
        score=_scores(x, vmat),
        objective=objective_best,
        iters=it,
        trace=np.array(objective),
    )


# ---------------------------------------------------------------------------
# Gradient-based methods
# ---------------------------------------------------------------------------


def _step(v, direction, alpha):
    return [
        [vk + alpha * gk for vk, gk in zip(vi, gi)] for vi, gi in zip(v, direction)
    ]


def mcca_gradient_scale(x, v, w, type="norm", scope="block", maxit=1000, tol=1e-6,
                        verbose=False):
    """Gradient ascent with retraction by scaling."""
    m = len(x)
    maxit = int(maxit)
    v = _scale_list(_copy(v), type, scope, x)
    objective = [objective_internal(x, v, w)]
    _say(verbose, 0, objective[0])

    # Grid of step sizes
    alpha_grid = np.concatenate(([0.0], 10.0 ** np.arange(-5, 4)))
    nalpha = alpha_grid.size

    it = 0
    for it in range(1, maxit + 1):
        # Calculate gradient
        grad = _gradient(x, v, w)

        def objective_fn(alpha, v=v, grad=grad):
            vnew = _scale_list(_step(v, grad, alpha), type, scope, x)
            return objective_internal(x, vnew, w)

        # Grid search
        vals = np.array([objective_fn(alpha) for alpha in alpha_grid])

        # Line search
        idx = _which_max(vals)
        lb = alpha_grid[max(0, idx - 1)]
        ub = alpha_grid[min(nalpha - 1, idx + 1)]
        amax, fmax = optimize_max(objective_fn, lb, ub, 1e-7)

        # Update solution and objective
        if fmax > vals[idx]:
            alpha = amax
            objective.append(fmax)
        else:
            alpha = alpha_grid[idx]
            objective.append(vals[idx])
        v = _scale_list(_step(v, grad, alpha), type, scope, x)
        _say(verbose, it, objective[it])

        # Check progress
        increase = objective[it] - objective[it - 1]
        if it > 1 and increase <= tol * max(1.0, abs(objective[it - 1])):
            break

    vmat = new_vmat(m, 1)
    for i in range(m):
        vmat[i, 0] = v[i]
    return Bunch(
        v=v,
        score=_scores(x, vmat),
        objective=objective[it],
        iters=it,
        trace=np.array(objective),
    )


def _which_max(vals):
    """Index of the first maximum, ignoring NaN (as R's ``which.max``)."""
    if np.all(np.isnan(vals)):
        raise FloatingPointError("The objective is NaN for all step sizes.")
    return int(np.nanargmax(vals))


def mcca_gradient_rotate(x, v, w, maxit=1000, tol=1e-6, verbose=False):
    """Gradient ascent with retraction by rotation (unit-norm vectors)."""
    m = len(x)
    d = [xi.ndim - 1 for xi in x]
    p = [xi.shape[:-1] for xi in x]
    maxit = int(maxit)
    v = _scale_list(_copy(v), "norm", "block")
    objective = [objective_internal(x, v, w)]
    _say(verbose, 0, objective[0])

    # Grid of rotation parameters
    ntheta = 10
    theta_grid = np.linspace(-np.pi, np.pi, ntheta + 1)[1:]

    eps = 1e-14  # numeric tolerance for zero

    def rotate(v, h, theta, fixed):
        vnew = [
            [np.cos(theta) * vk + np.sin(theta) * hk for vk, hk in zip(vi, hi)]
            for vi, hi in zip(v, h)
        ]
        for i, k in fixed:
            vnew[i][k] = v[i][k]
        return vnew

    it = 0
    for it in range(1, maxit + 1):
        # Calculate gradient
        grad = _gradient(x, v, w)

        # Project each partial gradient on unit sphere
        # orthogonally to corresponding component of current solution
        h = [[None] * d[i] for i in range(m)]
        fixed = []
        for i in range(m):
            for k in range(d[i]):
                gik = grad[i][k]
                vik = v[i][k]
                nrmvik2 = np.sum(vik * vik)
                vikzero = nrmvik2 <= p[i][k] * eps**2
                hik = gik if vikzero else gik - (np.sum(gik * vik) / nrmvik2) * vik
                nrmhik = np.sqrt(np.sum(hik * hik))
                if nrmhik <= p[i][k] * eps:
                    h[i][k] = vik
                    fixed.append((i, k))
                else:
                    h[i][k] = hik / nrmhik
        # R lists the fixed vectors column by column (modes, then datasets)
        fixed.sort(key=lambda ik: (ik[1], ik[0]))

        def objective_fn(theta, v=v, h=h, fixed=fixed):
            return objective_internal(x, rotate(v, h, theta, fixed), w)

        # Grid search
        vals = np.array([objective_fn(theta) for theta in theta_grid])

        # Line search
        idx = _which_max(vals)
        lb = theta_grid[max(0, idx - 1)]
        ub = theta_grid[min(ntheta - 1, idx + 1)]
        tmax, fmax = optimize_max(objective_fn, lb, ub, 1e-7)

        # Update solution and objective
        if fmax > vals[idx]:
            theta = tmax
            objective.append(fmax)
        else:
            theta = theta_grid[idx]
            objective.append(vals[idx])
        v = rotate(v, h, theta, fixed)
        _say(verbose, it, objective[it])

        # Check progress
        increase = objective[it] - objective[it - 1]
        if it > 1 and increase <= tol * max(1.0, abs(objective[it - 1])):
            break

    return Bunch(v=v, objective=objective[it], iters=it, trace=np.array(objective))
