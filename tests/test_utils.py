"""Internal helpers: numerical routines ported from R and containers."""

import numpy as np
import pytest
from scipy import optimize

from tensormcca._optim import _zeroin, optim1d_cor, optim1d_cov
from tensormcca._utils import (
    Bunch,
    as_data_list,
    as_rng,
    brent_fmin,
    from_vmat,
    match_arg,
    optimize_max,
    qr_null,
    qr_range,
    qr_rank,
    solve_or_pinv,
    to_vmat,
    top_eigenvector,
    top_svd,
    vkind,
    weight_matrix,
)


def test_bunch():
    b = Bunch(a=1, v=[1, 2])
    assert b.a == 1 and b["v"] == [1, 2] and "a" in dir(b)
    b.c = 3
    assert b["c"] == 3
    del b.c
    with pytest.raises(AttributeError):
        b.c
    with pytest.raises(AttributeError):
        del b.c


def test_match_arg():
    assert match_arg(None, ("block", "global"), "scope") == "block"
    assert match_arg("glob", ("block", "global"), "scope") == "global"
    for bad in ("x", "", 3):
        with pytest.raises(ValueError):
            match_arg(bad, ("block", "global"), "scope")
    with pytest.raises(ValueError):
        match_arg("grad", ("bca", "grad.scale", "grad.rotate"), "optim")  # ambiguous


def test_as_rng():
    gen = np.random.default_rng(1)
    assert as_rng(gen) is gen
    assert as_rng(3).random() == as_rng(3).random()
    assert isinstance(as_rng(), np.random.Generator)


def test_data_and_weight_helpers():
    x = as_data_list([np.arange(4), np.ones((2, 4))])
    assert x[0].shape == (1, 4) and x[0].dtype == float
    assert len(as_data_list(np.ones((2, 4)))) == 1
    with pytest.raises(ValueError):
        as_data_list([np.float64(1.0)])
    assert np.array_equal(weight_matrix(None, 3), 1 - np.eye(3))
    assert np.array_equal(weight_matrix(2, 2), np.full((2, 2), 2.0))
    assert np.array_equal(weight_matrix(2, 2, scalar="ones"), np.ones((2, 2)))
    w = np.array([[0.0, 2.0], [0.0, 1.0]])
    assert np.array_equal(weight_matrix(w, 2), [[0, 1], [1, 1]])
    assert np.array_equal(weight_matrix(w, 2, symmetrize=False), w)


def test_weight_containers():
    t = [np.ones(2), np.ones(3)]
    assert vkind(t) == "tensor" and vkind([t, t]) == "list"
    mat = np.empty((2, 1), dtype=object)
    mat[0, 0], mat[1, 0] = t, t
    assert vkind(mat) == "matrix" and vkind(mat[:, 0]) == "objvec"
    for v in (t, [t, t], mat, mat[:, 0]):
        vm, kind = to_vmat(v)
        assert vm.ndim == 2 and vkind(from_vmat(vm, kind)) == kind
    assert vkind([[1.0, 2.0], [3.0, 4.0, 5.0]]) == "tensor"  # vectors written as lists
    with pytest.raises(TypeError):
        vkind(np.ones(3))
    with pytest.raises(TypeError):
        vkind([])


def test_qr_helpers():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((6, 2))
    full = np.column_stack([a, a @ [1.0, 2.0], np.zeros(6)])
    assert qr_rank(full) == 2
    q, rank = qr_range(full)
    assert rank == 2 and np.allclose(q @ q.T @ a, a)
    z, rank = qr_null(full)
    assert z.shape == (6, 4) and np.allclose(z.T @ a, 0) and np.allclose(z.T @ z, np.eye(4))
    z, rank = qr_null(np.zeros((4, 2)))
    assert rank == 0 and np.allclose(z, np.eye(4))
    # columns of very different sizes: the rank is relative to each column, as in R
    assert qr_rank(np.column_stack([1e8 * a[:, 0], 1e-8 * a[:, 1]])) == 2
    # a column nearly in the span of the previous ones
    assert qr_rank(np.column_stack([a, a[:, 0] + 1e-9 * a[:, 1]])) == 2
    assert qr_rank(np.column_stack([a, a[:, 0] + 1e-5 * rng.standard_normal(6)])) == 3


def test_decompositions():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((5, 7))
    u, d, vt = top_svd(a, 2)
    assert u.shape == (5, 2) and vt.shape == (2, 7)
    assert np.allclose(d, np.linalg.svd(a, compute_uv=False)[:2])
    s = a @ a.T
    vec = top_eigenvector(s)
    assert np.isclose(vec @ s @ vec, np.linalg.eigvalsh(s)[-1])


def test_solve_or_pinv():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((4, 4))
    s = a @ a.T
    b = rng.standard_normal(4)
    assert np.allclose(solve_or_pinv(s, b), np.linalg.solve(s, b))
    sing = a[:, :2] @ a[:, :2].T  # rank 2
    z = solve_or_pinv(sing, sing @ b)
    assert np.allclose(sing @ z, sing @ b) and np.allclose(z, np.linalg.pinv(sing) @ sing @ b)
    assert np.all(np.isnan(solve_or_pinv(np.full((2, 2), np.nan), np.ones(2))))


@pytest.mark.parametrize("f,lo,hi", [
    (lambda z: (z - 0.3) ** 2, -1.0, 2.0),
    (lambda z: np.sin(3 * z) + 0.1 * z, 0.0, 2.5),
    (lambda z: abs(z - 1.2), 0.0, 4.0),
    (lambda z: -z, 0.0, 1.0),
])
def test_brent_fmin_agrees_with_fminbound(f, lo, hi):
    ours = brent_fmin(f, lo, hi, 1e-7)
    theirs = optimize.fminbound(f, lo, hi, xtol=1e-7)
    assert abs(ours - theirs) < 1e-5
    xmax, fmax = optimize_max(lambda z: -f(z), lo, hi, 1e-7)
    assert np.isclose(xmax, ours) and np.isclose(fmax, -f(ours))


def test_brent_fmin_reference_values():
    # values returned by R 4.4.2: optimize(f, c(lower, upper), tol = 1e-7)$minimum
    cases = [
        (lambda z: (z - 1 / 3) ** 2, 0.0, 1.0, 0.33333333333333331),
        (lambda z: np.sin(3 * z) + 0.1 * z, 0.0, 2.5, 1.5596831572592835),
        (lambda z: abs(z - 1.2), 0.0, 4.0, 1.1999999802709653),
        (lambda z: np.exp(z) - 2 * z, -1.0, 3.0, 0.69314718039252232),
    ]
    for f, lo, hi, expected in cases:
        assert abs(brent_fmin(f, lo, hi, 1e-7) - expected) < 1e-13
    # non-finite values are replaced by a very large number, as in R
    assert abs(brent_fmin(lambda z: np.nan if z > 0.9 else (z - 0.5) ** 2, 0.0, 1.0, 1e-7) - 0.5) < 1e-6


def test_zeroin_reference_values():
    # values returned by R 4.4.2: uniroot(f, c(lower, upper), tol = 1e-8)$root
    cases = [
        (lambda z: z**3 - 2, 0.0, 3.0, 1.2599210498948739),
        (lambda z: np.cos(z) - z, 0.0, 1.0, 0.73908513456477543),
        (lambda z: 1 / (z - 1) ** 2 - 4, 1.01, 5.0, 1.5000000005147367),
    ]
    for f, lo, hi, expected in cases:
        assert abs(_zeroin(f, lo, hi, f(lo), f(hi), 1e-8) - expected) < 1e-13


def test_zeroin_agrees_with_brentq():
    for f, lo, hi in [(lambda z: z**3 - 2, 0.0, 3.0), (lambda z: np.cos(z) - z, 0.0, 1.0),
                      (lambda z: 1 / (z - 1) ** 2 - 4, 1.01, 5.0)]:
        root = _zeroin(f, lo, hi, f(lo), f(hi), 1e-8)
        assert abs(root - optimize.brentq(f, lo, hi, xtol=1e-12)) < 1e-7
    assert _zeroin(lambda z: z, 0.0, 1.0, 0.0, 1.0, 1e-8) == 0.0
    assert _zeroin(lambda z: z - 1, 0.0, 1.0, -1.0, 0.0, 1e-8) == 1.0


def _random_unit(rng, p, basis=None, size=4000):
    z = rng.standard_normal((size, p if basis is None else basis.shape[1]))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z if basis is None else z @ basis.T


@pytest.mark.parametrize("p,n,ncons", [(5, 12, 0), (5, 12, 2), (6, 3, 0), (4, 9, 1), (7, 10, 3)])
def test_optim1d_cov_is_optimal(p, n, ncons):
    """max v'AA'v + 2 v'b  subject to |v| = 1, C'v = 0."""
    rng = np.random.default_rng(p * 100 + n + ncons)
    a = rng.standard_normal((p, n))
    b = a @ rng.standard_normal(n)  # b is in the range of A, as in the algorithm
    cc = rng.standard_normal((p, ncons)) if ncons else None
    v = optim1d_cov(a, b, cc)
    f = lambda z: np.sum((z @ a) ** 2, axis=-1) + 2 * z @ b
    assert np.isclose(np.linalg.norm(v), 1.0)
    basis = None
    if cc is not None:
        assert np.allclose(cc.T @ v, 0, atol=1e-10)
        basis = qr_null(cc)[0]
    if p <= n:  # the search space is the whole sphere (or its feasible part)
        assert f(v) >= np.max(f(_random_unit(rng, p, basis))) - 1e-9
    # no quadratic term: the solution is b / |b| (projected on the constraints)
    v0 = optim1d_cov(None, b, cc)
    target = b if basis is None else basis @ (basis.T @ b)
    assert np.allclose(v0, target / np.linalg.norm(target))


def test_optim1d_cov_special_cases():
    assert optim1d_cov(None, np.array([2.0]), None)[0] == 1.0
    assert optim1d_cov(None, np.array([-2.0]), None)[0] == -1.0
    assert optim1d_cov(None, np.array([2.0]), np.array([[1.0]]))[0] == 0.0
    assert np.allclose(optim1d_cov(None, np.zeros(4), None), 0.5)
    assert not optim1d_cov(None, np.ones(2), np.eye(2)).any()  # no feasible direction
    # hard case: b orthogonal to the leading singular vector of A
    a = np.diag([3.0, 1.0, 0.5])
    v = optim1d_cov(a, np.array([0.0, 0.1, 0.0]), None)
    assert np.isclose(np.linalg.norm(v), 1.0) and abs(v[0]) > 0.99


@pytest.mark.parametrize("p,n,ncons", [(4, 30, 0), (4, 30, 2), (3, 20, 1)])
def test_optim1d_cor_is_optimal(p, n, ncons):
    """max a'v subject to (1/n) v'BB'v = 1, C'v = 0."""
    rng = np.random.default_rng(p + n + ncons)
    b = rng.standard_normal((p, n))
    a = b @ rng.standard_normal(n) / n
    cc = rng.standard_normal((p, ncons)) if ncons else None
    v = optim1d_cor(a, b, cc)
    assert np.isclose(np.mean((v @ b) ** 2), 1.0)
    basis = np.eye(p) if cc is None else qr_null(cc)[0]
    if cc is not None:
        assert np.allclose(cc.T @ v, 0, atol=1e-10)
    z = rng.standard_normal((4000, basis.shape[1])) @ basis.T
    z /= np.sqrt(np.mean((z @ b) ** 2, axis=1, keepdims=True))
    assert a @ v >= np.max(z @ a) - 1e-9
    # singular scaling matrix: the pseudo-inverse is used
    bs = np.vstack([b, b[0]])
    vs = optim1d_cor(np.append(a, a[0]), bs, None)
    assert np.isclose(np.mean((vs @ bs) ** 2), 1.0)
