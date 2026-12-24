"""Scaling, scores, objective functions, constraints: comparison with R and
properties."""

import numpy as np
import pytest

import tensormcca as tm
from helpers import (
    _column,
    arr,
    dataset,
    expand,
    load,
    scalar,
    tensor,
    tensor_distance,
    vcol,
    vmat,
)
from tensormcca.constraints import deflate_x, separable, set_ortho_mat, set_ortho_mode
from tensormcca.core import objective_internal

REF = load("core")
U = REF["units"]
XA = dataset(REF, "A")
V1 = vmat(U["v1"])
WMAT = arr(U["wmat"])


def exact(v1, v2, tol=1e-10):
    """Check that two sets of canonical weights are equal entry by entry."""
    a = v1 if isinstance(v1, np.ndarray) else _column(v1)
    b = v2 if isinstance(v2, np.ndarray) else _column(v2)
    assert a.shape == b.shape
    for i in range(a.shape[0]):
        for l in range(a.shape[1]):
            assert len(a[i, l]) == len(b[i, l])
            for p, q in zip(a[i, l], b[i, l]):
                assert np.allclose(p, q, rtol=tol, atol=tol)
    return True


# ------------------------------------------------------------------ scaling


def test_scale_v_matches_r():
    s = U["scale"]
    assert exact(tm.scale_v(V1), vmat(s["norm_block"]))
    assert exact(tm.scale_v(V1, scope="global"), vmat(s["norm_global"]))
    assert exact(tm.scale_v(V1, type="var", x=XA), vmat(s["var"]))
    col = [V1[i, 1] for i in range(3)]
    out = tm.scale_v(col)
    assert isinstance(out, list) and exact(out, vcol(s["norm_block_vec"]))
    single = tm.scale_v(V1[2, 0], scope="global")
    assert all(np.allclose(a, b) for a, b in zip(single, tensor(s["norm_global_tensor"])))


def test_scale_v_properties():
    unit = tm.scale_v(V1)
    assert np.allclose(tm.tnsr_rk1_nrm(unit), 1.0)
    glob = tm.scale_v(V1, scope="global")
    assert np.allclose(tm.tnsr_rk1_nrm(glob, "global"), 1.0)
    for i in range(3):  # balanced vectors
        norms = [np.linalg.norm(vk) for vk in glob[i, 0]]
        assert np.allclose(norms, norms[0])
    var = tm.scale_v(V1, type="var", x=XA)
    assert np.allclose(tm.canon_scores(XA, var).var(axis=0), 1.0)
    # directions are unchanged
    assert tensor_distance(tm.scale_v(var), unit) < 1e-12
    # zero tensors stay zero
    zero = V1.copy()
    zero[1, 0] = [np.zeros(4), np.ones(5)]
    assert not any(vk.any() for vk in tm.scale_v(zero)[1, 0])
    assert not any(vk.any() for vk in tm.scale_v(zero, type="var", x=XA)[1, 0])
    with pytest.raises(ValueError):
        tm.scale_v(V1, type="var")
    with pytest.raises(ValueError):
        tm.scale_v(V1, type="sd")


# ------------------------------------------------------------------- scores


def test_canon_scores_matches_r():
    score = tm.canon_scores(XA, V1)
    assert score.shape == (40, 3, 3)
    assert np.allclose(score, arr(U["scores"]), atol=1e-10)
    assert np.allclose(score.mean(axis=0), 0.0, atol=1e-12)
    # definition: inner products with the expanded tensors, centered
    xc = XA[2] - XA[2].mean(axis=-1, keepdims=True)
    manual = np.tensordot(expand(V1[2, 1]), xc, axes=3)
    assert np.allclose(score[:, 2, 1], manual)
    one = tm.canon_scores(XA, [V1[i, 0] for i in range(3)])
    assert one.shape == (40, 3, 1) and np.allclose(one[:, :, 0], score[:, :, 0])


def test_canon_scores_vector_dataset_and_errors():
    rng = np.random.default_rng(0)
    x = [rng.standard_normal(20), rng.standard_normal((3, 20))]
    v = [[np.array([2.0])], [rng.standard_normal(3)]]
    score = tm.canon_scores(x, v)
    assert np.allclose(score[:, 0, 0], 2 * (x[0] - x[0].mean()))
    with pytest.raises(ValueError):
        tm.canon_scores(x, [v[0]])
    with pytest.raises(ValueError):
        tm.canon_scores([x[0], rng.standard_normal((3, 19))], v)


# --------------------------------------------------------------- objectives


def test_objectives_match_r():
    o = U["obj"]
    assert np.isclose(tm.objective_cov(XA, V1), scalar(o["cov"]), rtol=1e-12)
    assert np.isclose(tm.objective_cov(XA, V1, 1), scalar(o["cov_w1"]), rtol=1e-12)
    assert np.isclose(tm.objective_cov(XA, V1, WMAT), scalar(o["cov_wmat"]), rtol=1e-12)
    assert np.isclose(tm.objective_cor(XA, V1), scalar(o["cor"]), rtol=1e-12)
    assert np.isclose(tm.objective_cor(XA, V1, 1), scalar(o["cor_w1"]), rtol=1e-12)
    assert np.isclose(tm.objective_cor(XA, V1, WMAT), scalar(o["cor_wmat"]), rtol=1e-12)
    col = [V1[i, 1] for i in range(3)]
    assert np.isclose(tm.objective_cov(XA, col), scalar(o["cov_single"]), rtol=1e-12)


def test_objective_definitions():
    score = tm.canon_scores(XA, V1)
    cov = sum(np.cov(score[:, :, l].T, bias=True) for l in range(3))
    cor = sum(np.corrcoef(score[:, :, l].T) for l in range(3))
    off = 1 - np.eye(3)
    assert np.isclose(tm.objective_cov(XA, V1), np.sum(off * cov))
    assert np.isclose(tm.objective_cor(XA, V1), np.sum(off * cor))
    assert np.isclose(objective_internal(XA, V1, off), np.sum(off * cov))
    # the correlation objective does not depend on the scale of the weights
    assert np.isclose(tm.objective_cor(XA, tm.scale_v(V1)), tm.objective_cor(XA, V1))
    # datasets with zero weights are ignored, even if their scores are constant
    w = np.zeros((3, 3))
    w[0, 1] = w[1, 0] = 1.0
    v = V1.copy()
    v[2, 0] = [np.zeros(3), np.zeros(4), np.zeros(5)]
    assert np.isfinite(tm.objective_cor(XA, v, w))


def test_gradient_matches_r():
    g = U["grad"]
    col = [V1[i, 0] for i in range(3)]
    single = tm.objective_gradient(XA, col, 1 - np.eye(3))
    assert isinstance(single, list) and exact(single, vcol(g["single"]))
    multi = tm.objective_gradient(XA, V1, WMAT)
    assert multi.shape == (3, 3) and exact(multi, vmat(g["multi"]))


def test_gradient_finite_differences():
    col = [[vk.copy() for vk in V1[i, 0]] for i in range(3)]
    grad = tm.objective_gradient(XA, col, WMAT)
    h = 1e-6
    for i, k, j in [(0, 0, 2), (1, 1, 3), (2, 0, 1), (2, 2, 4)]:
        up = [[vk.copy() for vk in vi] for vi in col]
        dn = [[vk.copy() for vk in vi] for vi in col]
        up[i][k][j] += h
        dn[i][k][j] -= h
        num = (tm.objective_cov(XA, up, WMAT) - tm.objective_cov(XA, dn, WMAT)) / (2 * h)
        assert np.isclose(grad[i][k][j], num, rtol=1e-6, atol=1e-8)


# ------------------------------------------------------------- constraints


def test_deflate_matches_r():
    d = U["deflate"]
    ortho = np.empty((3, 2), dtype=object)
    for l in range(2):
        for i in range(3):
            ortho[i, l] = arr(d["ortho"][l][i])
    for scope in ("block", "global"):
        out = deflate_x(XA, ortho, scope)
        for a, b in zip(out, d[scope]):
            assert np.allclose(a, arr(b), atol=1e-10)
    out = deflate_x(XA, V1[:, :2], "block")
    for a, b in zip(out, d["block_rk1"]):
        assert np.allclose(a, arr(b), atol=1e-10)
    # block deflation removes the constraint directions
    for i in range(3):
        for l in range(2):
            assert np.allclose(np.tensordot(expand(V1[i, l]), out[i], axes=XA[i].ndim - 1), 0, atol=1e-10)
    # constraints equal to zero leave the data as they are
    zero = np.empty((3, 1), dtype=object)
    for i in range(3):
        zero[i, 0] = np.zeros(XA[i].shape[:-1])
    assert all(np.array_equal(a, b) for a, b in zip(deflate_x(XA, zero), XA))


@pytest.mark.parametrize("case", U["separable"], ids=lambda c: f"{c['x']['dim']}-free{c['freediag']}")
def test_separable_matches_r(case):
    x = arr(case["x"])
    res = separable(x, bool(scalar(case["freediag"])))
    assert res.separable == bool(scalar(case["separable"]))
    if res.separable:
        assert np.allclose(res.a, np.array(case["a"], dtype=float), atol=1e-10)
        if not scalar(case["freediag"]) and x.size > 1:
            assert np.allclose(np.outer(res.a, res.a), x, atol=1e-10)


def test_separable_errors_and_zero_weights():
    with pytest.raises(ValueError):
        separable(np.array([[1.0, 2.0], [3.0, 1.0]]))
    with pytest.raises(ValueError):
        separable(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        separable(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    # zero weights off the diagonal (the R function stops with an error here)
    w = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    assert separable(w, True).separable is False
    w = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=float)
    res = separable(w, True)
    assert res.separable and np.allclose(res.a, [1, 1, 1, 0])


@pytest.mark.parametrize("name", ["cyclical", "alldim", "maxdim", "cnstr"])
def test_set_ortho_mode_matches_r(name):
    expected = U["ortho_mode"][name]
    r = len(expected[0])
    if name == "cnstr":
        om = set_ortho_mode(XA, r, cnstr=[0, 1, 2])
    else:
        om = set_ortho_mode(XA, r, method=name)
    assert om.shape == (3, r, r)
    for i in range(3):
        for k in range(r):
            for l in range(r):
                modes = expected[i][k][l]
                if not modes:
                    assert om[i, k, l] is None
                else:  # modes are numbered from 1 in R
                    assert list(om[i, k, l]) == [int(z) - 1 for z in modes]


def test_set_ortho_mode_options():
    assert all(z is None for z in set_ortho_mode(XA, 1).ravel())
    a = set_ortho_mode(XA, 4, method="random", rng=5)
    b = set_ortho_mode(XA, 4, method="random", rng=5)
    for i in range(3):
        for k in range(4):
            for l in range(4):
                if k == l:
                    assert a[i, k, l] is None
                else:
                    assert a[i, k, l] == b[i, k, l] == a[i, l, k]
                    assert 0 <= a[i, k, l][0] < XA[i].ndim - 1
    with pytest.raises(ValueError):
        set_ortho_mode(XA, 2, cnstr=[0, 2, 0])  # mode 2 does not exist in dataset 2
    with pytest.raises(ValueError):
        set_ortho_mode(XA, 2, cnstr=[0, 0])
    with pytest.raises(ValueError):
        set_ortho_mode(XA, 2, method="other")


def test_set_ortho_mat():
    modes = set_ortho_mode(XA, 3, method="cyclical")
    res = set_ortho_mat(V1[:, :2], modes[:, :2, 2])
    for i in range(3):
        for mat, k in zip(res.mat[i], res.modes[i]):
            assert np.allclose(mat @ mat.T, np.eye(mat.shape[0]), atol=1e-12)
            for l in range(2):
                if k in modes[i, l, 2]:
                    assert np.allclose(mat @ V1[i, l][k], 0, atol=1e-10)
    assert not res.vzero.any()
    # no vector left in a mode of dimension 1
    v = np.empty((1, 1), dtype=object)
    v[0, 0] = [np.array([2.0]), np.ones(3)]
    mode = np.empty((1, 1), dtype=object)
    mode[0, 0] = np.array([0])
    res = set_ortho_mat(v, mode)
    assert res.vzero[0] and not res.mat[0][0].any()


# ------------------------------------------------------------------ checks


def test_check_arguments():
    rng = np.random.default_rng(1)
    x = [rng.standard_normal((3, 10)), rng.standard_normal((2, 4, 10))]
    v = [[np.ones(3)], [np.ones(2), np.ones(4)]]
    assert tm.check_arguments(x) is None
    assert tm.check_arguments(x, v, 1) is None
    assert tm.check_arguments(x, v, np.ones((2, 2))) is None
    bad = [
        dict(x=x[:1]),  # one dataset
        dict(x=[x[0], rng.standard_normal((2, 4, 9))]),  # numbers of individuals
        dict(x=[x[0][:, :1], x[1][:, :, :1]]),  # one individual
        dict(x=[x[0], np.full((2, 4, 10), np.nan)]),
        dict(x=x, v=[v[0]]),
        dict(x=x, v=[v[0], [np.ones(2)]]),
        dict(x=x, v=[v[0], [np.ones(2), np.ones(5)]]),
        dict(x=x, v=[[np.full(3, np.nan)], v[1]]),
        dict(x=x, w=np.ones((3, 3))),
        dict(x=x, w=-1),
        dict(x=x, w=np.zeros((2, 2))),
        dict(x=x, r=0),
        dict(x=x, r=2, objective="cov", optim="grad.scale", ortho="score", scope="block"),
        dict(x=x, r=2, objective="cov", optim="grad.rotate", ortho="weight", scope="global"),
        dict(x=x, r=2, objective="cor", optim="grad.scale", ortho="score"),
    ]
    for kwargs in bad:
        with pytest.raises((ValueError, TypeError)):
            tm.check_arguments(**kwargs)
    with pytest.raises(TypeError):
        tm.check_arguments(x[0])
    # allowed combinations
    tm.check_arguments(x, r=1, objective="cov", optim="grad.scale", ortho="score", scope="block")
    tm.check_arguments(x, r=2, objective="cov", optim="grad.scale", ortho="weight", scope="block")
    # a vector is a dataset with one variable
    tm.check_arguments([rng.standard_normal(10), x[0]], [[np.ones(1)], [np.ones(3)]])
