"""Tensor utilities: comparison with R and properties."""

import numpy as np
import pytest

import tensormcca as tm
from helpers import arr, expand, load, scalar, tensor, vmat

REF = load("core")
U = REF["units"]


def close(a, b, tol=1e-10):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.allclose(a, b, rtol=tol, atol=tol)


# ---------------------------------------------------------------- products


@pytest.mark.parametrize("case", U["tvp"], ids=lambda c: "modes" + str(c["modes"]))
def test_tnsr_vec_prod_matches_r(case):
    x = arr(U["x4"])
    vv = [np.array(v) for v in U["vv"]]
    modes = [int(k) - 1 for k in case["modes"]]
    out = tm.tnsr_vec_prod(x, [vv[k] for k in modes], modes)
    expected = arr(case["value"])
    # R returns a one-column matrix when a single mode is left
    assert np.allclose(np.ravel(out, order="F"), expected.ravel(order="F"), atol=1e-12)
    if np.ndim(out) > 1:
        assert np.shape(out) == expected.shape


def test_tnsr_vec_prod_against_einsum():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 4, 2, 5))
    v = [rng.standard_normal(k) for k in x.shape]
    assert np.allclose(tm.tnsr_vec_prod(x, v), np.einsum("ijkl,i,j,k,l", x, *v))
    assert np.allclose(
        tm.tnsr_vec_prod(x, [v[3], v[1]], [3, 1]), np.einsum("ijkl,l,j->ik", x, v[3], v[1])
    )
    assert np.allclose(tm.tnsr_vec_prod(x, v[2], 2), np.einsum("ijkl,k->ijl", x, v[2]))
    assert isinstance(tm.tnsr_vec_prod(x, v), float)
    assert tm.tnsr_vec_prod(x, []) is not None and tm.tnsr_vec_prod(x, []).shape == x.shape


def test_tnsr_vec_prod_errors():
    x = np.zeros((3, 4))
    with pytest.raises(ValueError):
        tm.tnsr_vec_prod(x, [np.zeros(3)])  # modes missing
    with pytest.raises(ValueError):
        tm.tnsr_vec_prod(x, [np.zeros(5)], [0])  # wrong length
    with pytest.raises(ValueError):
        tm.tnsr_vec_prod(x, [np.zeros(3), np.zeros(3)], [0, 0])  # repeated mode


@pytest.mark.parametrize("case", U["tmp"], ids=lambda c: "modes" + str(c["modes"]))
def test_tnsr_mat_prod_matches_r(case):
    x = arr(U["x3"])
    mats = [arr(a) for a in U["mats"]]
    modes = [int(k) - 1 for k in case["modes"]]
    out = tm.tnsr_mat_prod(x, [mats[k] for k in modes], modes)
    assert close(out, arr(case["value"]), 1e-12)


def test_tnsr_mat_prod_against_einsum():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 4, 5))
    a, b = rng.standard_normal((2, 3)), rng.standard_normal((6, 5))
    assert np.allclose(tm.tnsr_mat_prod(x, a, 0), np.einsum("ai,ijk->ajk", a, x))
    assert np.allclose(
        tm.tnsr_mat_prod(x, [a, b], [0, 2]), np.einsum("ai,bk,ijk->ajb", a, b, x)
    )


# ---------------------------------------------------------- rank-1 tensors


def test_outer_prod_and_expand_match_r():
    vv = [np.array(v) for v in U["vv"]]
    assert close(tm.outer_prod(vv), arr(U["outer"]), 1e-12)
    v1 = vmat(U["v1"])
    assert close(tm.tnsr_rk1_expand(v1)[2, 1], arr(U["expand"]), 1e-12)
    single = tm.tnsr_rk1_expand(v1[2, 1])
    assert close(single, arr(U["expand"]), 1e-12)
    aslist = tm.tnsr_rk1_expand([v1[i, 0] for i in range(3)])
    assert isinstance(aslist, list) and aslist[1].shape == (4, 5)


def test_norms_and_inner_products_match_r():
    v1, v2 = vmat(U["v1"]), vmat(U["v2"])
    col = [v1[i, 0] for i in range(3)]
    assert close(tm.tnsr_rk1_nrm(v1, "block"), arr(U["nrm_block"]))
    assert close(tm.tnsr_rk1_nrm(v1, "global"), np.array(U["nrm_global"]))
    assert close(tm.tnsr_rk1_nrm(col, "block"), np.array(U["nrm_block_vec"]))
    assert np.isclose(tm.tnsr_rk1_nrm(col, "global"), scalar(U["nrm_global_vec"]))
    assert close(tm.tnsr_rk1_cp(v1), arr(U["cp1"]))
    assert close(tm.tnsr_rk1_cp(v1, v2), arr(U["cp2"]))
    # norm of the expanded tensor
    assert np.isclose(tm.tnsr_rk1_nrm(v1)[2, 1], np.linalg.norm(expand(v1[2, 1])))
    assert np.isclose(tm.tnsr_rk1_cp(v1, v2)[1, 2], np.sum(expand(v1[1, 2]) * expand(v2[1, 2])))


# ------------------------------------------------------ rank-1 approximation


@pytest.mark.parametrize("case", U["rk1"], ids=lambda c: f"{c['x']['dim']}-scale{c['scale']}")
def test_tnsr_rk1_matches_r(case):
    x = arr(case["x"])
    scale = bool(scalar(case["scale"]))
    v = tm.tnsr_rk1(x, scale=scale, maxit=200, tol=1e-10)
    vr = tensor(case["v"])
    assert [vk.size for vk in v] == list(x.shape)
    # the rank-1 tensor is unique; its vectors are defined up to signs
    assert np.allclose(expand(v), expand(vr), atol=1e-7)
    norms = np.array([np.linalg.norm(vk) for vk in v])
    if scale:
        assert np.allclose(norms, 1.0)
    else:
        assert np.allclose(norms, norms[0])  # balanced vectors


def test_tnsr_rk1_with_starting_values_matches_r():
    case = U["rk1_3d_init"]
    v = tm.tnsr3d_rk1(arr(case["x"]), init=tensor(case["init"]), maxit=300, tol=1e-12)
    assert np.allclose(expand(v), expand(tensor(case["v"])), atol=1e-8)
    case = U["rk1_4d_init"]
    v = tm.tnsr_rk1(arr(case["x"]), init=tensor(case["init"]), maxit=300, tol=1e-12)
    assert np.allclose(expand(v), expand(tensor(case["v"])), atol=1e-8)


def test_tnsr_rk1_special_cases():
    assert all(not vk.any() for vk in tm.tnsr_rk1(np.zeros((2, 3, 4, 2))))
    assert all(not vk.any() for vk in tm.tnsr_rk1(np.zeros((3, 4))))
    unit = tm.tnsr3d_rk1(np.zeros((2, 3, 4)), scale=True)
    assert np.allclose([np.linalg.norm(vk) for vk in unit], 1.0)
    # an exact rank-1 tensor is recovered
    rng = np.random.default_rng(2)
    for shape in [(4,), (3, 5), (2, 3, 4), (3, 2, 2, 4), (2, 3, 2, 2, 3)]:
        vecs = [rng.standard_normal(k) for k in shape]
        x = expand(vecs)
        assert np.allclose(expand(tm.tnsr_rk1(x)), x, atol=1e-8)
    with pytest.raises(ValueError):
        tm.tnsr3d_rk1(np.zeros((2, 3)))


def test_tnsr_rk1_improves_on_its_start():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((3, 4, 5, 2))
    start = tm.tnsr_rk1(x, maxit=0)
    final = tm.tnsr_rk1(x, maxit=100, tol=1e-12)
    err = lambda v: np.linalg.norm(x - expand(v))
    assert err(final) <= err(start) + 1e-12


# ------------------------------------------------------------------- HOSVD


def _reconstruct(core, factors):
    out = core
    for k, f in enumerate(factors):
        out = np.moveaxis(np.tensordot(f, out, axes=([1], [k])), 0, k)
    return out


@pytest.mark.parametrize("case", U["hosvd"], ids=lambda c: "r" + str(c["r"]))
def test_hosvd_matches_r(case):
    x = arr(case["x"])
    r = None if not case["r"] else [int(k) for k in case["r"]]
    res = tm.hosvd(x, r)
    rf = [arr(f) for f in case["factors"]]
    rcore = arr(case["core"])
    assert res.core.shape == rcore.shape
    for f, g in zip(res.factors, rf):
        assert f.shape == g.shape
        assert np.allclose(f.T @ f, np.eye(f.shape[1]), atol=1e-12)
        assert np.allclose(f @ f.T, g @ g.T, atol=1e-8)  # same spaces
    # same approximation of x (factors are defined up to signs)
    assert np.allclose(_reconstruct(res.core, res.factors), _reconstruct(rcore, rf), atol=1e-8)
    if r is None:
        assert np.allclose(_reconstruct(res.core, res.factors), x, atol=1e-12)


def test_hosvd_vector_and_zero():
    case = U["hosvd_vec"]
    x = arr(case["x"])
    res = tm.hosvd(x)
    assert np.allclose(res.factors[0], arr(case["factors"][0]), atol=1e-12)
    assert np.allclose(res.core, arr(case["core"]), atol=1e-12)
    assert np.isclose(res.core[0], np.linalg.norm(x))
    zero = tm.hosvd(np.zeros(4))
    assert zero.core[0] == 0 and np.isclose(np.linalg.norm(zero.factors[0]), 1.0)
    res = tm.hosvd(np.zeros((2, 3, 4)), 2)
    assert all(np.allclose(f.T @ f, np.eye(f.shape[1])) for f in res.factors)
    # more vectors requested than the other dimensions allow
    rng = np.random.default_rng(4)
    x = rng.standard_normal((5, 2))
    res = tm.hosvd(x)
    assert res.factors[0].shape == (5, 5) and np.allclose(_reconstruct(res.core, res.factors), x)
    with pytest.raises(ValueError):
        tm.hosvd(x, 0)
