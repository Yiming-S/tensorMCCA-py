"""Internal functions of the R package that no function of the package calls.

They are ported line by line, with the behavior of the R code as it is, so
that every function of the R package has a counterpart. They are not part of
the public interface.
"""

from __future__ import annotations

import numpy as np

from ._utils import new_vmat, to_vmat, top_svd
from .core import scale_v
from .tensor import outer_prod_nodim, tnsr3d_rk1, tnsr_rk1, tnsr_rk1_cp, tnsr_rk1_nrm, tnsr_vec_prod


def cosine_dist(v1, v2):
    """Cosine distance between rank-1 tensors (R: ``cosine.dist``).

    ``v1`` and ``v2`` are containers of rank-1 tensors of the same form (a
    list of ``m`` tensors or an object array). Returns an array with the form
    of ``v1`` holding 1 minus the cosine of the angle between corresponding
    tensors, and 0 where a tensor is zero.
    """
    a, kind = to_vmat(v1)
    b, _ = to_vmat(v2)
    if a.shape != b.shape:
        raise ValueError("'v1' and 'v2' must have the same length.")
    out = np.zeros(a.shape)
    for i in range(a.shape[0]):
        for l in range(a.shape[1]):
            nrm1 = np.prod([np.sqrt(np.sum(z * z)) for z in a[i, l]])
            nrm2 = np.prod([np.sqrt(np.sum(z * z)) for z in b[i, l]])
            if nrm1 == 0 or nrm2 == 0:
                continue
            cp12 = np.prod([np.sum(y * z) for y, z in zip(a[i, l], b[i, l])])
            out[i, l] = 1 - (cp12 / nrm1 / nrm2)
    return out if kind == "matrix" else out[:, 0]


def reorient(score, w):
    """Signs of the canonical weights that increase the objective
    (R: ``reorient``).

    ``score`` is an ``n x m`` matrix of scores and ``w`` the ``m x m`` matrix
    of objective weights. Returns a dict with ``flip`` (datasets whose sign
    is changed) and ``objective`` (the sum of the weighted cross-products
    after the changes).
    """
    w = np.atleast_2d(np.asarray(w, dtype=float))
    score = np.asarray(score, dtype=float)
    m = w.shape[0]
    flip = np.zeros(m, dtype=bool)
    if m == 1:
        return {"flip": flip, "objective": float(np.sum(w * score**2))}
    x = (score.T @ score) * w
    if np.all(x >= 0):
        return {"flip": flip, "objective": float(np.sum(x))}
    d = np.diag(x).copy()
    csum = x.sum(axis=0) - d
    while np.any(csum < 0):
        i = int(np.argmin(csum))
        x[:, i] = -x[:, i]
        x[i, :] = x[:, i]
        x[i, i] = -x[i, i]
        flip[i] = not flip[i]
        csum = x.sum(axis=0) - d
    return {"flip": flip, "objective": float(np.sum(x))}


def tnsr_rk1_wrapper(redx, dimx=None):
    """Best rank-1 approximation of a data tensor without its last mode
    (R: ``tnsr.rk1.wrapper``).

    ``redx`` is the (possibly reduced) data tensor whose last axis indexes
    the individuals and ``dimx`` the original dimensions. Returns the list of
    canonical vectors. As in the R function, when some dimensions of ``dimx``
    equal 1 the vectors are placed in a list of ones and missing entries are
    ``None``.
    """
    redx = np.asarray(redx, dtype=float)
    if redx.ndim <= 1:
        dimredx = (1, redx.size)
        d = 1
    else:
        dimredx = redx.shape
        d = redx.ndim
    if dimx is None:
        dimx = dimredx
    dimx = [int(k) for k in dimx]

    # Calculate best approximation (canonical weights)
    if d == 1:
        v = [np.array([1.0])]
    elif d == 2:
        v = [top_svd(redx, 1)[0][:, 0]]
    elif d == 3:
        v = tnsr3d_rk1(redx)[0:2]
    else:
        v = tnsr_rk1(redx)[0 : d - 1]

    # Reshape tensor as needed
    dimv = dimx[:-1]
    if any(k == 1 for k in dimv):
        vtmp = [np.array([1.0]) for _ in range(len(dimv) - 1)]
        pos = [j for j, k in enumerate(dimv) if k > 1]
        for j, vec in zip(pos, v):
            while len(vtmp) <= j:
                vtmp.append(None)
            vtmp[j] = vec
        v = vtmp
    return v


def tnsr_rk1_score(x, cnstr, maxit=100, tol=1e-6):
    """Approximate a tensor by a rank-1 tensor whose scores on the data
    ``cnstr`` have variance 1 (R: ``tnsr.rk1.score``).

    ``x`` is the tensor to approximate and ``cnstr`` a data tensor with one
    more mode (the individuals). The approximation is found by gradient
    descent with a grid of step sizes, each step being followed by the
    scaling of the scores. Returns the list of vectors.
    """
    x = np.asarray(x, dtype=float)
    if not np.any(x):
        return [np.zeros(k) for k in (x.shape if x.ndim else (x.size,))]
    d = max(1, x.ndim)
    xvec = x.reshape(-1, order="F")

    def gradfun(v):
        if len(v) == 1:
            return [v[0] - xvec]
        nrmv = np.array([np.sum(vv * vv) for vv in v])
        out = []
        for k in range(len(v)):
            others = [j for j in range(len(v)) if j != k]
            out.append(
                np.prod(nrmv[others]) * v[k]
                - tnsr_vec_prod(x, [v[j] for j in others], others)
            )
        return out

    def objfun(a, v, grad):
        vnew = [v[k] - a * grad[k] for k in range(len(v))]
        vnew = scale_v(vnew, "var", x=cnstr, check_args=False)
        kronv = outer_prod_nodim(vnew)
        return float(np.sum((xvec - kronv) ** 2)), vnew

    v = tnsr_rk1(x)
    objective, v = objfun(0.0, v, [0.0] * d)
    agrid = 10.0 ** np.arange(-4, 2)
    for _ in range(int(maxit)):
        objective_old = objective
        grad = gradfun(v)
        objective_best = objective
        vbest = v
        for a in agrid:
            val, vnew = objfun(a, v, grad)
            if val < objective_best:
                objective_best = val
                vbest = vnew
        objective = objective_best
        v = vbest
        progress = objective_old - objective
        if progress <= tol * max(1.0, objective_old):
            break
    return v


def check_solution(v, score=None, ortho=None, scope="block", objective="cov",
                   tol=1e-12):
    """Check the scaling and orthogonality constraints of one canonical
    component (R: ``check.solution``).

    ``v`` is a list of ``m`` rank-1 tensors, ``score`` the ``n x m`` matrix of
    its scores (needed for ``objective="cor"`` or when ``ortho`` is an
    array), ``ortho`` the constraints: an object array of rank-1 tensors with
    ``m`` rows, or an array of scores whose first axis indexes the
    individuals. Returns a dict with the booleans ``scale`` and ``ortho``.
    """
    if objective == "cov":
        nrm2v = tnsr_rk1_nrm(v)
        scale_cnstr = bool(np.all(np.abs(nrm2v - 1) <= tol))
    else:
        canon_var = np.mean(np.asarray(score, dtype=float) ** 2, axis=0)
        scale_cnstr = bool(np.all(np.abs(canon_var - 1) <= tol))

    ortho_cnstr = True
    if ortho is not None:
        if isinstance(ortho, np.ndarray) and ortho.dtype != object:
            score = np.asarray(score, dtype=float)
            ortho = np.asarray(ortho, dtype=float)
            n = ortho.shape[0]
            if scope == "block":
                # the scores, taken as one vector, are recycled over 'ortho'
                svec = score.reshape(-1, order="F")
                flat = ortho.reshape(-1, order="F")
                prod = (flat * np.resize(svec, flat.size)).reshape(ortho.shape, order="F")
            else:
                global_score = score.mean(axis=1) if score.ndim > 1 else score
                flat = ortho.reshape(-1, order="F")
                prod = (flat * np.resize(global_score, flat.size)).reshape(
                    ortho.shape, order="F"
                )
            cp = prod.reshape(n, -1).mean(axis=1)
        else:
            omat, _ = to_vmat(ortho)
            m = omat.shape[0]
            vcol = new_vmat(m, 1)
            for i in range(m):
                vcol[i, 0] = v[i]
            cp = np.column_stack(
                [
                    tnsr_rk1_cp([omat[i, l] for i in range(m)], [vcol[i, 0] for i in range(m)])
                    for l in range(omat.shape[1])
                ]
            )
            if scope == "global":
                cp = cp.mean(axis=0)
        ortho_cnstr = bool(np.all(np.abs(cp) <= tol))

    return {"scale": scale_cnstr, "ortho": ortho_cnstr}
