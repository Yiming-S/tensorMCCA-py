"""The places where the default behavior differs from the R package, each
with its switch (tensormcca._compat). The comparisons with R themselves are
in the other test files (tests named ``*matches_r*``)."""

import numpy as np
import pytest

import tensormcca as tm
from helpers import dataset, expand, load, tensor_distance
from tensormcca import _compat
from tensormcca._optim import optim1d_cov, optim2d_cov
from tensormcca.constraints import deflate_x

REF = load("core")


def test_defaults_and_context():
    assert not any(getattr(_compat, name) for name in _compat._NAMES)
    with _compat.r_behavior():
        assert all(getattr(_compat, name) for name in _compat._NAMES)
        with _compat.r_behavior(False):
            assert not _compat.START
        assert _compat.START
    assert not any(getattr(_compat, name) for name in _compat._NAMES)


def _deflated(name="G"):
    """Datasets deflated by the first component: rank deficient."""
    x = dataset(REF, name)
    fit = tm.mcca_cor(x, r=1)
    xc = [xi - xi.mean(axis=-1, keepdims=True) for xi in x]
    ortho = np.empty((len(x), 1), dtype=object)
    for i in range(len(x)):
        ortho[i, 0] = tm.tnsr_vec_prod(xc[i], fit.block_score[:, i, 0], xc[i].ndim - 1)
    return deflate_x(xc, ortho)


def test_d1_singular_values(monkeypatch):
    xl = _deflated()
    start = lambda scale: tm.mcca_init_cca([scale * xi for xi in xl], w=1, objective="cor")
    value = lambda v: tm.objective_cor(xl, v, 1)
    ref = value(start(1.0))
    # default: the same candidates at all scales of the data
    assert np.isclose(value(start(1e3)), ref, rtol=1e-8)
    # R: with large data the singular values that are zero up to rounding
    # errors exceed 1e-14 and are kept, which changes the starting point
    monkeypatch.setattr(_compat, "SINGULAR_VALUES", True)
    assert np.isclose(value(start(1.0)), ref, rtol=1e-8)  # small data: dropped
    big = start(1e3)
    assert not np.isclose(value(big), ref, rtol=1e-6)
    # the weights then point along a direction in which the data are zero:
    # their size, which should shrink by 1e3 with the data, explodes instead
    size = lambda v: max(np.linalg.norm(vk) for vi in v for vk in vi)
    monkeypatch.setattr(_compat, "SINGULAR_VALUES", False)
    assert size(big) > 1e6 * size(start(1e3))


def test_d2_rank1_start(monkeypatch):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 4))  # a mode of dimension 2
    start = tm.tnsr3d_rk1(x, maxit=0)
    norms = [np.linalg.norm(vk) for vk in start]
    assert np.allclose(norms, norms[0])  # balanced vectors
    final = tm.tnsr3d_rk1(x, maxit=500, tol=1e-14)
    monkeypatch.setattr(_compat, "RANK1_START", True)
    rstart = tm.tnsr3d_rk1(x, maxit=0)
    rnorms = [np.linalg.norm(vk) for vk in rstart]
    assert not np.allclose(rnorms, rnorms[0])  # scaled entry by entry
    # the two starts lead to the same approximation when iterated to the end
    rfinal = tm.tnsr3d_rk1(x, maxit=500, tol=1e-14)
    assert np.allclose(expand(final), expand(rfinal), atol=1e-6)
    # no difference when all dimensions exceed 2, or with unit vectors
    y = rng.standard_normal((3, 4, 5))
    a = tm.tnsr3d_rk1(y, maxit=0)
    monkeypatch.setattr(_compat, "RANK1_START", False)
    b = tm.tnsr3d_rk1(y, maxit=0)
    assert all(np.array_equal(p, q) for p, q in zip(a, b))


def test_d3_zero_constraints(monkeypatch):
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4, 9))
    b = a @ rng.standard_normal(9)
    free = optim1d_cov(a, b, None)
    assert np.allclose(optim1d_cov(a, b, np.zeros((4, 2))), free)
    monkeypatch.setattr(_compat, "ZERO_CONSTRAINTS", True)
    v = optim1d_cov(a, b, np.zeros((4, 2)))
    assert v[0] == 0 and np.isclose(np.linalg.norm(v), 1.0)  # first direction dropped


def test_d4_layout(monkeypatch):
    rng = np.random.default_rng(2)
    a = rng.standard_normal((1, 4, 7))  # first mode of dimension 1
    b = np.einsum("ijt,t->ij", a, rng.standard_normal(7))
    start = [np.ones(1), np.ones(4) / 2]
    f = lambda v: np.sum(np.einsum("ijt,i,j->t", a, v[0], v[1]) ** 2) + 2 * v[0] @ b @ v[1]
    v = optim2d_cov(start, a, b, None)
    monkeypatch.setattr(_compat, "LAYOUT", True)
    vr = optim2d_cov(start, a, b, None)
    assert f(v) > f(vr) + 1e-6  # the R layout does not maximize the objective
    # a first mode of dimension 2 or more is not affected
    a2 = rng.standard_normal((3, 4, 7))
    b2 = np.einsum("ijt,t->ij", a2, rng.standard_normal(7))
    s2 = [np.ones(3) / np.sqrt(3), np.ones(4) / 2]
    w1 = optim2d_cov(s2, a2, b2, None)
    monkeypatch.setattr(_compat, "LAYOUT", False)
    w2 = optim2d_cov(s2, a2, b2, None)
    assert all(np.array_equal(p, q) for p, q in zip(w1, w2))


def test_d6_control(monkeypatch):
    x = dataset(REF, "C")  # 4 datasets: the search is exact by default
    exact = tm.mcca_cor(x, r=1)
    greedy = tm.mcca_cor(x, r=1, control={"init": {"optim": "greedy"}})
    assert greedy.call_args["init_args"]["optim"] == "greedy"
    assert exact.call_args["init_args"]["optim"] is None
    monkeypatch.setattr(_compat, "CONTROL", True)
    # R: the option is read from 'control' itself, and only if control$init is given
    ignored = tm.mcca_cor(x, r=1, control={"init": {"optim": "greedy"}})
    assert ignored.call_args["init_args"]["optim"] is None
    read = tm.mcca_cor(x, r=1, control={"init": {}, "optim": "greedy"})
    assert read.call_args["init_args"]["optim"] == "greedy"


@pytest.mark.parametrize("name", ["A", "B", "G"])
def test_switches_do_not_change_ordinary_fits(name):
    """On data without modes of dimension 2 or less, the switches other than
    the correction of the start leave the fits as they are."""
    x = dataset(REF, name)
    fits = [tm.mcca_cov(x, r=3), tm.mcca_cov(x, r=2, scope="global", ortho="weight"),
            tm.mcca_cor(x, r=2)]
    with _compat.r_behavior():
        rfits = [tm.mcca_cov(x, r=3), tm.mcca_cov(x, r=2, scope="global", ortho="weight"),
                 tm.mcca_cor(x, r=2)]
    for a, b in zip(fits, rfits):
        assert np.array_equal(a.objective, b.objective)
        assert tensor_distance(a.v, b.v) == 0
