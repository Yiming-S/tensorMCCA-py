"""Initialization of the canonical weights: comparison with R and properties."""

from itertools import product

import numpy as np
import pytest

import tensormcca as tm
from helpers import (
    ReplayRNG,
    dataset,
    kwargs_from_r,
    load,
    scalar,
    tensor_distance,
    tensor_distance_free,
    vcol,
)
from tensormcca.init import optim_combn_exact, optim_combn_greedy

REF = load("core")
FN = {"mcca.init.svd": tm.mcca_init_svd, "mcca.init.cca": tm.mcca_init_cca}


def _expectation(cid):
    """How closely a case can agree with R.

    The comparisons run with the behavior of the R code (see conftest.py),
    so every case must agree with R to rounding errors, except where the R
    result itself is not determined.
    """
    if "greedy" in cid and " C" in cid:
        # the greedy search depends on the arbitrary signs of the singular
        # vectors, which differ between RSpectra (R) and LAPACK
        return None
    return 1e-9


@pytest.mark.parametrize("case", REF["inits"], ids=lambda c: scalar(c["id"]))
def test_init_matches_r(case):
    cid = scalar(case["id"])
    x = dataset(REF, scalar(case["data"]))
    kwargs = kwargs_from_r(case["args"], len(x))
    v = FN[scalar(case["fn"])](x, **kwargs)
    assert isinstance(v, list) and len(v) == len(x)
    for vi, xi in zip(v, x):
        shape = xi.shape[:-1] if xi.ndim > 1 else (1,)
        assert [vk.size for vk in vi] == list(shape)
        assert all(np.all(np.isfinite(vk)) for vk in vi)
    if isinstance(case["v"], dict):  # the R function stopped with an error
        return
    tol = _expectation(cid)
    if tol is not None:
        assert tensor_distance(v, vcol(case["v"])) < tol


@pytest.mark.parametrize("fn", [tm.mcca_init_svd, tm.mcca_init_cca])
@pytest.mark.parametrize("name", ["A", "C", "G"])
def test_init_scaling(fn, name):
    x = dataset(REF, name)
    v = fn(x)
    assert np.allclose(tm.tnsr_rk1_nrm(v), 1.0)
    v = fn(x, scope="global")
    if fn is tm.mcca_init_svd:
        assert np.isclose(tm.tnsr_rk1_nrm(v, "global"), 1.0)
    else:
        # as in R, the weights returned for the global scope are rescaled
        # rank-1 approximations whose mean squared norm is close to 1 only;
        # mcca_cov scales its starting point itself
        assert 0.5 < tm.tnsr_rk1_nrm(v, "global") <= 1.0 + 1e-12
    v = fn(x, objective="cor")
    assert np.allclose(tm.canon_scores(x, v).var(axis=0), 1.0)


def test_init_starts_above_random_weights():
    x = dataset(REF, "A")
    rng = np.random.default_rng(0)
    rand = [tm.objective_cov(x, tm.mcca_init_random(x, rng=rng)) for _ in range(50)]
    for fn in (tm.mcca_init_svd, tm.mcca_init_cca):
        assert tm.objective_cov(x, fn(x)) > np.max(rand)


def test_init_cca_does_not_depend_on_the_scale_of_the_data():
    # The R function compares singular values to 1e-14 whatever the scale of
    # the data; here the candidates for correlations are the same at all scales
    x = dataset(REF, "G")
    fit = tm.mcca_cor(x, r=1)
    ortho = np.empty((3, 1), dtype=object)
    xc = [xi - xi.mean(axis=-1, keepdims=True) for xi in x]
    for i in range(3):
        ortho[i, 0] = tm.tnsr_vec_prod(xc[i], fit.block_score[:, i, 0], xc[i].ndim - 1)
    from tensormcca.constraints import deflate_x

    xl = deflate_x(xc, ortho)  # rank-deficient datasets
    ref = tm.objective_cor(xl, tm.mcca_init_cca(xl, w=1, objective="cor"), 1)
    for scale in (1e-3, 10.0, 1e4):
        v = tm.mcca_init_cca([scale * xi for xi in xl], w=1, objective="cor")
        assert np.isclose(tm.objective_cor(xl, v, 1), ref, rtol=1e-8)


def test_init_errors():
    x = dataset(REF, "A")
    with pytest.raises(ValueError):
        tm.mcca_init_cca(x, objective="cor", scope="global")
    with pytest.raises(ValueError):
        tm.mcca_init_cca(x, k=0)
    with pytest.raises(ValueError):
        tm.mcca_init_svd(x, k=-1)
    with pytest.raises(ValueError):
        tm.mcca_init_cca(x, optim="best")
    with pytest.raises(ValueError):
        tm.mcca_init_svd(x[:1])


# ------------------------------------------------------------ random start


@pytest.mark.parametrize("case", REF["random_inits"], ids=lambda c: scalar(c["data"]) + str(c["args"]))
def test_init_random_matches_r_on_the_same_draws(case):
    if isinstance(case["v"], dict):
        pytest.skip("the R function stops with an error for a vector dataset")
    x = dataset(REF, scalar(case["data"]))
    rng = ReplayRNG(case["draws"])
    v = tm.mcca_init_random(x, rng=rng, **kwargs_from_r(case["args"], len(x)))
    assert rng.exhausted()
    assert tensor_distance_free(v, vcol(case["v"])) < 1e-12


def test_init_random_properties():
    x = dataset(REF, "E")  # with a vector dataset
    a = tm.mcca_init_random(x, rng=3)
    b = tm.mcca_init_random(x, rng=3)
    c = tm.mcca_init_random(x, rng=4)
    assert tensor_distance_free(a, b) == 0 and tensor_distance_free(a, c) > 0
    assert np.allclose(tm.tnsr_rk1_nrm(a), 1.0)
    assert np.isclose(tm.tnsr_rk1_nrm(tm.mcca_init_random(x, scope="global", rng=1), "global"), 1.0)
    v = tm.mcca_init_random(x, objective="cor", rng=1)
    assert np.allclose(tm.canon_scores(x, v).var(axis=0), 1.0)
    gen = np.random.default_rng(5)
    d1 = tm.mcca_init_random(x, rng=gen)
    d2 = tm.mcca_init_random(x, rng=gen)  # the generator moves on
    assert tensor_distance_free(d1, d2) > 0


# ---------------------------------------------- combinatorial optimization


def _brute_force(score, w):
    n, m = score.shape[0], score.shape[1]
    best = -np.inf
    for idx in product(range(m), repeat=m):
        for sign in product((1, -1), repeat=m - 1):
            s = np.column_stack(
                [score[:, 0, idx[0]]]
                + [sg * score[:, i, idx[i]] for i, sg in zip(range(1, m), sign)]
            )
            best = max(best, float(np.sum(w * (s.T @ s)) / n))
    return best


def _value(score, w, res):
    n, m = score.shape[0], score.shape[1]
    s = np.column_stack([res["sign"][i] * score[:, i, res["idx"][i]] for i in range(m)])
    return float(np.sum(w * (s.T @ s)) / n)


@pytest.mark.parametrize("m", [2, 3, 4])
@pytest.mark.parametrize("diag", [0.0, 1.0])
def test_exact_search_is_optimal(m, diag):
    rng = np.random.default_rng(m)
    score = rng.standard_normal((15, m, m))
    w = rng.uniform(0.5, 2, (m, m))
    w = (w + w.T) / 2
    np.fill_diagonal(w, diag)
    res = optim_combn_exact(score, w)
    assert res["sign"][0] == 1
    assert np.isclose(_value(score, w, res), _brute_force(score, w))


@pytest.mark.parametrize("m", [3, 4, 6])
def test_greedy_search(m):
    rng = np.random.default_rng(10 + m)
    score = rng.standard_normal((15, m, m))
    w = 1 - np.eye(m)
    res = optim_combn_greedy(score, w)
    assert sorted(set(res["idx"])) == sorted(set(int(i) for i in res["idx"]))
    assert all(0 <= i < m for i in res["idx"]) and res["sign"][0] == 1
    # the reported objective is the value of the selected combination (times n)
    assert np.isclose(res["objective"] / 15, _value(score, w, res))
    if m <= 4:
        assert _value(score, w, res) <= _brute_force(score, w) + 1e-10


def test_greedy_search_two_datasets():
    rng = np.random.default_rng(1)
    score = rng.standard_normal((12, 2, 2))
    res = optim_combn_greedy(score, 1 - np.eye(2))
    vals = [[2 * np.sum(score[:, 0, i] * score[:, 1, j]) for j in range(2)] for i in range(2)]
    assert tuple(res["idx"]) == np.unravel_index(np.argmax(vals), (2, 2))
