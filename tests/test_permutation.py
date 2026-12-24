"""Permutation test: comparison with R on the same permutations, port of the
tests of the R package (tests/permutation.R) and properties."""

import copy
import sys

import numpy as np
import pytest

import tensormcca.permutation as perm_module
from helpers import (
    ReplayRNG,
    arr,
    dataset,
    fit_from_r,
    load,
    scalar,
    tensor_distance,
    vmat,
)
from tensormcca import mcca_cor, mcca_cov
from tensormcca._utils import as_data_list, column, set_column
from tensormcca.constraints import deflate_x, set_ortho_mat
from tensormcca.permutation import permutation_test
from tensormcca.tensor import tnsr_rk1_mat_prod

REF = load("permutation")
CASES = REF["cases"]
STARTS = [case for case in CASES if case.get("init_val")]

# Tolerances of the comparison with R: relative (and absolute, for the
# statistics that are zero) on the objective values of the permutations,
# relative on the starting weights. Largest relative differences observed:
# 2e-10 with block coordinate ascent, 7e-10 with gradient ascent and scaling,
# 2.4e-8 with gradient ascent and rotation; 2.4e-12 for the starting weights.
RTOL_STAT = 1e-6
ATOL_STAT = 1e-10
TOL_START = 1e-8

z = np.array([-1.0, 1.0, -1.0, 1.0])
u = np.array([-1.0, -1.0, 1.0, 1.0])


def case_id(case):
    return scalar(case["id"])


BY_ID = {case_id(case): case for case in CASES}


def replay(perms):
    """Generator that returns the given permutations (indices from 0) in turn."""
    return ReplayRNG(
        [{"fn": "sample", "values": np.asarray(p) + 1} for p in perms]
    )


def draw_perms(n, count, seed=0):
    """``count`` permutations of ``range(n)``."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(count)]


def start_matrix(columns):
    """Starting weights: object array from a list of columns (lists of tensors)."""
    out = np.empty((len(columns[0]), len(columns)), dtype=object)
    for l, col in enumerate(columns):
        for i, tensor in enumerate(col):
            out[i, l] = [np.asarray(vk, dtype=float) for vk in tensor]
    return out


def equal(a, b, tol=1e-8):
    np.testing.assert_allclose(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=tol, atol=tol
    )


# ------------------------------------------------------- comparison with R


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_matches_r(case):
    x = dataset(REF, scalar(case["data"]))
    fit = fit_from_r(case["fit"])
    nperm = int(scalar(case["nperm"]))
    rng = ReplayRNG(case["draws"])
    out = permutation_test(x, fit, nperm=nperm, rng=rng)
    # all the permutations of R were used, in the same order
    assert rng.exhausted()
    expected = arr(case["objective_perm"])
    assert out.objective_perm.shape == expected.shape == (nperm, fit.call_args["r"])
    np.testing.assert_allclose(
        out.objective_perm, expected, rtol=RTOL_STAT, atol=ATOL_STAT
    )
    np.testing.assert_allclose(
        out.pval_uncorrected, np.array(case["pval_uncorrected"], dtype=float), atol=1e-12
    )
    np.testing.assert_allclose(
        out.pval_corrected, np.array(case["pval_corrected"], dtype=float), atol=1e-12
    )
    np.testing.assert_array_equal(out.objective, np.array(case["objective"], dtype=float))
    np.testing.assert_array_equal(out.objective, fit.objective)


def prepared_start(x, fit):
    """Starting weights prepared for the refits, in the original space."""
    _, _, args, v = perm_module._prepare(as_data_list(x), fit)
    v0 = args["init_val"].copy()
    ca = fit.call_args
    if ca["ortho_type"] == "weight" and ca["scope"] == "block":
        # the weights of the components after the first are expressed in
        # bases of the spaces orthogonal to the previous canonical vectors
        for l in range(1, ca["r"]):
            cnstr = set_ortho_mat(v[:, :l], ca["ortho_cnstr"][:, :l, l])
            back = tnsr_rk1_mat_prod(
                column(v0, l), cnstr.mat, cnstr.modes, transpose_mat=True
            )
            set_column(v0, l, back)
    return v0


@pytest.mark.parametrize("case", STARTS, ids=case_id)
def test_starting_weights_match_r(case):
    x = dataset(REF, scalar(case["data"]))
    fit = fit_from_r(case["fit"])
    expected = vmat(case["init_val"])
    v0 = prepared_start(x, fit)
    assert v0.shape == expected.shape == (len(x), fit.call_args["r"])
    assert tensor_distance(v0, expected) < TOL_START


def test_reference_covers_the_required_cases():
    seen = set()
    for case in CASES:
        ca = fit_from_r(case["fit"]).call_args
        start = "start" if ca["init_val"] is not None else ca["init_method"]
        seen.add((ca["objective_type"], ca["scope"], ca["ortho_type"], start))
    for scope in ("block", "global"):
        for ortho in ("score", "weight"):
            for start in ("cca", "svd", "start"):
                assert ("cov", scope, ortho, start) in seen
    for ortho in ("score", "weight"):
        for start in ("cca", "svd", "start"):
            assert ("cor", "block", ortho, start) in seen
    # components returned in another order than they were calculated
    orders = [fit_from_r(case["fit"]).call_args["comp_order"] for case in CASES]
    assert any(not np.array_equal(o, np.arange(o.size)) for o in orders)
    # a dataset given as a vector
    assert any(d.ndim == 1 for d in dataset(REF, "E"))


# ------------------------------------------------------------- p-values


def test_pvalues_formula(monkeypatch):
    x = dataset(REF, "A")
    fit = mcca_cov(x, r=3, init="svd")
    fit.objective = np.array([3.0, 2.0, 1.0])
    rows = np.array(
        [
            [2.9, 2.0, 0.5],  # tie in the second component
            [-3.5, 1.0, 0.9],  # absolute values are compared
            [1.0, 2.0 * (1 - 1e-12), 0.2],  # tie up to rounding errors
            [0.0, -2.5, 1.0 * (1 - 1e-9)],  # below the objective value
        ]
    )
    todo = iter(rows)
    monkeypatch.setattr(perm_module, "_perm_objective", lambda *args: next(todo))
    out = permutation_test(x, fit, nperm=4, rng=0)
    np.testing.assert_array_equal(out.objective_perm, rows)
    np.testing.assert_allclose(out.pval_uncorrected, [2 / 5, 4 / 5, 1 / 5])
    np.testing.assert_allclose(out.pval_corrected, [2 / 5, 4 / 5, 4 / 5])

    # a missing statistic gives missing p-values from this component on
    rows[1, 1] = np.nan
    todo = iter(rows)
    out = permutation_test(x, fit, nperm=4, rng=0)
    np.testing.assert_allclose(out.pval_uncorrected, [2 / 5, np.nan, 1 / 5])
    np.testing.assert_allclose(out.pval_corrected, [2 / 5, np.nan, np.nan])


@pytest.mark.parametrize("fn, name", [(mcca_cov, "A"), (mcca_cor, "G")])
def test_pvalues_from_statistics(fn, name):
    x = dataset(REF, name)
    fit = fn(x, r=2, init="svd")
    nperm = 7
    out = permutation_test(x, fit, nperm=nperm, rng=11)
    assert out.objective_perm.shape == (nperm, 2)
    assert np.all(np.isfinite(out.objective_perm))
    count = np.sum(
        np.abs(out.objective_perm) >= np.abs(fit.objective) * (1 - 1e-10), axis=0
    )
    np.testing.assert_allclose(out.pval_uncorrected, (1 + count) / (1 + nperm))
    np.testing.assert_allclose(
        out.pval_corrected, np.maximum.accumulate(out.pval_uncorrected)
    )
    assert np.all(out.pval_uncorrected >= 1 / (1 + nperm))
    assert np.all(out.pval_uncorrected <= 1)
    np.testing.assert_array_equal(out.objective, fit.objective)
    assert out.objective is not fit.objective


def test_pvalues_count_the_observed_arrangement_and_its_ties():
    # (R) p-values count the observed arrangement and its ties
    def run(values, rng):
        x = [np.array(values, dtype=float).reshape(1, -1)] * 2
        return permutation_test(x, mcca_cov(x), nperm=10, rng=rng)

    # Two observations: every arrangement ties the observed one
    ties = run([-1, 1], 0)
    equal(ties.pval_uncorrected, 1)
    equal(ties.pval_corrected, 1)

    # Six observations: only the observed arrangement reaches its statistic,
    # unless the two datasets get the same or the reverse permutation
    perms = []
    for p1, p2 in zip(draw_perms(6, 40, seed=1), draw_perms(6, 40, seed=2)):
        if not (np.array_equal(p1, p2) or np.array_equal(p1, 5 - p2)):
            perms += [p1, p2]
    perms = perms[:20]
    below = run(np.arange(1, 7), replay(perms))
    assert np.all(np.abs(below.objective_perm) < np.abs(below.objective))
    equal(below.pval_uncorrected, 1 / 11)
    equal(below.pval_corrected, 1 / 11)
    # the statistic is twice the absolute covariance of the permuted variables
    xc = np.arange(1, 7) - 3.5
    expected = [
        2 * abs(np.mean(xc[perms[2 * j]] * xc[perms[2 * j + 1]])) for j in range(10)
    ]
    equal(below.objective_perm[:, 0], expected)

    # The same permutation in both datasets: one more tie
    perms[6] = perms[7]
    tie = run(np.arange(1, 7), replay(perms))
    equal(tie.pval_uncorrected, 2 / 11)


# ------------------------------------------------------------ arguments


@pytest.mark.parametrize(
    "bad", [0, -1, 2.5, np.nan, np.inf, -np.inf, "a", [1, 2], None, True, 1 + 0j]
)
def test_nperm_must_be_a_positive_integer(bad):
    # (R) the number of permutations must be a positive integer
    x = [np.vstack([3 * z, u]), np.vstack([3 * z, u])]
    fit = mcca_cov(x, init="svd")
    with pytest.raises((ValueError, TypeError), match="nperm"):
        permutation_test(x, fit, nperm=bad)


def test_nperm_accepted_values():
    x = [np.vstack([3 * z, u]), np.vstack([3 * z, u])]
    fit = mcca_cov(x, init="svd")
    assert permutation_test(x, fit, nperm=1, rng=0).pval_uncorrected.shape == (1,)
    assert permutation_test(x, fit, nperm=3.0, rng=0).objective_perm.shape == (3, 1)
    assert permutation_test(x, fit, nperm=np.int64(2), rng=0).objective_perm.shape == (2, 1)


def test_invalid_data_and_fit():
    x = [np.vstack([3 * z, u]), np.vstack([3 * z, u])]
    fit = mcca_cov(x)
    with pytest.raises(TypeError, match="object"):
        permutation_test(x, fit.v, nperm=2)
    with pytest.raises(TypeError):
        permutation_test(x[0], fit, nperm=2)  # not a list of datasets
    with pytest.raises(ValueError):
        permutation_test([x[0], x[1][:, :3]], fit, nperm=2)  # numbers of individuals
    with pytest.raises(ValueError):
        permutation_test(x[:1], fit, nperm=2)  # a single dataset


def test_vectors_are_datasets_with_a_single_variable():
    # (R) numeric vectors are datasets with a single feature
    for vec in (
        [z + 2 * u, np.vstack([2 * z + u, u])],
        [np.vstack([2 * z + u, u]), z + 2 * u],
    ):
        mat = [a.reshape(1, -1) if a.ndim == 1 else a for a in vec]
        pv = permutation_test(vec, mcca_cov(vec), nperm=5, rng=4)
        pm = permutation_test(mat, mcca_cov(mat), nperm=5, rng=4)
        equal(pv.objective_perm, pm.objective_perm)
        equal(pv.pval_uncorrected, pm.pval_uncorrected)

    # larger data, all constraints (the R package stops with an error for
    # block constraints on the weights of a dataset with a single variable)
    vec = dataset(REF, "E")
    mat = dataset(REF, "E1")
    assert vec[0].ndim == 1 and mat[0].shape == (1, vec[0].size)
    # starting weights given by the user (the R package does not accept them
    # for a dataset given as a vector)
    start = fit_from_r(BY_ID["cov E1 init matrix block score"]["fit"]).call_args["init_val"]
    for scope in ("block", "global"):
        for ortho in ("score", "weight"):
            for init in ("cca", start):
                fv = mcca_cov(vec, r=2, scope=scope, ortho=ortho, init=init)
                fm = mcca_cov(mat, r=2, scope=scope, ortho=ortho, init=init)
                pv = permutation_test(vec, fv, nperm=3, rng=4)
                pm = permutation_test(mat, fm, nperm=3, rng=4)
                assert np.all(np.isfinite(pv.objective_perm))
                equal(pv.objective_perm, pm.objective_perm)


def test_fit_is_not_modified():
    for cid in (
        "cov A reordered block score",
        "cov A reordered block weight",
        "cov A global weight svd",
    ):
        case = BY_ID[cid]
        x = dataset(REF, scalar(case["data"]))
        fit = fit_from_r(case["fit"])
        before = copy.deepcopy(fit)
        xbefore = [xi.copy() for xi in x]
        permutation_test(x, fit, nperm=2, rng=0)
        for xi, xb in zip(x, xbefore):
            np.testing.assert_array_equal(xi, xb)
        assert set(fit) == set(before)
        assert set(fit.call_args) == set(before.call_args)
        for key in ("block_score", "global_score", "objective"):
            np.testing.assert_array_equal(fit[key], before[key])
        np.testing.assert_array_equal(
            fit.call_args["comp_order"], before.call_args["comp_order"]
        )
        assert tensor_distance(fit.v, before.v) == 0
        for key in ("init_val", "ortho_cnstr"):
            a, b = fit.call_args[key], before.call_args[key]
            assert (a is None) == (b is None)
            if a is None:
                continue
            assert a.shape == b.shape
            for ai, bi in zip(a.ravel(), b.ravel()):
                if ai is None:
                    assert bi is None
                elif key == "init_val":
                    for ak, bk in zip(ai, bi):
                        np.testing.assert_array_equal(ak, bk)
                else:
                    np.testing.assert_array_equal(ai, bi)


# ----------------------------------------- random numbers, parallel runs


def test_same_seed_same_result():
    x = dataset(REF, "A")
    fit = mcca_cov(x, r=2, init="svd")
    first = permutation_test(x, fit, nperm=4, rng=123)
    again = permutation_test(x, fit, nperm=4, rng=123)
    np.testing.assert_array_equal(first.objective_perm, again.objective_perm)
    np.testing.assert_array_equal(first.pval_uncorrected, again.pval_uncorrected)
    np.testing.assert_array_equal(first.pval_corrected, again.pval_corrected)
    other = permutation_test(x, fit, nperm=4, rng=124)
    assert not np.allclose(first.objective_perm, other.objective_perm)
    # a generator is accepted; equal generators give equal results
    gen = permutation_test(x, fit, nperm=4, rng=np.random.default_rng(123))
    np.testing.assert_array_equal(first.objective_perm, gen.objective_perm)
    # the first permutations do not depend on the number of permutations
    fewer = permutation_test(x, fit, nperm=2, rng=123)
    np.testing.assert_array_equal(first.objective_perm[:2], fewer.objective_perm)
    # without a seed the result changes from one call to the next
    assert not np.allclose(
        permutation_test(x, fit, nperm=4).objective_perm,
        permutation_test(x, fit, nperm=4).objective_perm,
    )


@pytest.mark.parametrize("args", [dict(init="random"), dict(sweep="random", init="svd")])
def test_random_initialization_and_sweep_use_the_generator(args):
    x = dataset(REF, "A")
    for scope in ("block", "global"):
        fit = mcca_cov(x, r=2, scope=scope, rng=5, **args)
        first = permutation_test(x, fit, nperm=3, rng=8)
        again = permutation_test(x, fit, nperm=3, rng=8)
        assert np.all(np.isfinite(first.objective_perm))
        np.testing.assert_array_equal(first.objective_perm, again.objective_perm)
    y = dataset(REF, "G")
    fit = mcca_cor(y, r=2, rng=5, **args)
    first = permutation_test(y, fit, nperm=2, rng=8)
    again = permutation_test(y, fit, nperm=2, rng=8)
    np.testing.assert_array_equal(first.objective_perm, again.objective_perm)


def test_serial_and_parallel_runs_give_the_same_results():
    # (R) serial and foreach runs give the same statistics and p-values
    pytest.importorskip("joblib")
    x = [np.vstack([3 * z, u]), np.vstack([3 * z, u])]
    fit = mcca_cov(x, r=2, init="svd")
    for nperm in (1, 6):
        serial = permutation_test(x, fit, nperm, rng=3)
        one = permutation_test(x, fit, nperm, n_jobs=1, rng=3)
        looped = permutation_test(x, fit, nperm, n_jobs=2, rng=3)
        assert looped.objective_perm.shape == (nperm, 2)
        np.testing.assert_array_equal(one.objective_perm, serial.objective_perm)
        equal(looped.objective_perm, serial.objective_perm)
        equal(looped.pval_uncorrected, serial.pval_uncorrected)
        equal(looped.pval_corrected, serial.pval_corrected)

    # tensor data, starting weights and constraints of each kind
    for cid in ("cov A reordered block weight", "cor G score svd"):
        case = BY_ID[cid]
        x = dataset(REF, scalar(case["data"]))
        fit = fit_from_r(case["fit"])
        serial = permutation_test(x, fit, nperm=4, rng=9)
        looped = permutation_test(x, fit, nperm=4, n_jobs=2, rng=9)
        equal(looped.objective_perm, serial.objective_perm)
        equal(looped.pval_corrected, serial.pval_corrected)


def test_child_generators():
    children = perm_module._spawn(np.random.default_rng(1), 3)
    assert len(children) == 3
    draws = [child.permutation(20) for child in children]
    assert not np.array_equal(draws[0], draws[1])
    again = perm_module._spawn(np.random.default_rng(1), 3)
    for child, draw in zip(again, draws):
        np.testing.assert_array_equal(child.permutation(20), draw)

    class OldGenerator:
        """Generator without the method spawn (NumPy < 1.25)."""

        def __init__(self, seed):
            self.rng = np.random.default_rng(seed)

        def integers(self, *args, **kwargs):
            return self.rng.integers(*args, **kwargs)

    children = perm_module._spawn(OldGenerator(1), 3)
    assert len(children) == 3
    draws = [child.permutation(20) for child in children]
    assert not np.array_equal(draws[0], draws[1])
    again = perm_module._spawn(OldGenerator(1), 3)
    for child, draw in zip(again, draws):
        np.testing.assert_array_equal(child.permutation(20), draw)


def test_parallel_run_without_joblib(monkeypatch):
    x = [np.vstack([3 * z, u]), np.vstack([3 * z, u])]
    fit = mcca_cov(x)
    monkeypatch.setitem(sys.modules, "joblib", None)
    with pytest.raises(ImportError, match="joblib"):
        permutation_test(x, fit, nperm=2, n_jobs=2, rng=0)
    # sequential runs do not need the package
    assert permutation_test(x, fit, nperm=2, rng=0).objective_perm.shape == (2, 1)


# ------------------------------- starting weights and order of components


def test_starting_values_removed_by_the_constraints_are_replaced():
    # (R) starting values removed by the constraints are replaced
    e1 = [1.0, 0.0]
    e2 = [0.0, 1.0]
    d = np.zeros((2, 2, 4))
    d[0, 0, :] = 3 * z
    d[1, 1, :] = u
    x = [d, d]
    first = [[e1, e1], [e1, e1]]
    second = [[e2, e2], [e2, e2]]
    removed = [[e1, e1], [e2, e2]]  # direction of the first component
    for w in (1 - np.eye(2), 1):
        f = mcca_cov(x, w=w, r=2, init=start_matrix([first, removed]))
        g = mcca_cov(x, w=w, r=2, init=start_matrix([first, second]))
        equal(f.objective, g.objective)
        pf = permutation_test(x, f, nperm=5, rng=6).objective_perm
        pg = permutation_test(x, g, nperm=5, rng=6).objective_perm
        assert np.all(np.isfinite(pf)) and pf.shape == (5, 2)
        equal(pf, pg)

    # Same starting value for two components, random data
    rng = np.random.default_rng(3)
    x = [rng.standard_normal((3, 3, 10)) for _ in range(2)]
    fit = mcca_cov(x, r=2, init="svd")
    for ortho in ("score", "weight"):
        start = start_matrix([column(fit.v, 0), column(fit.v, 0)])
        again = mcca_cov(x, r=2, ortho=ortho, init=start)
        stat = permutation_test(x, again, nperm=3, rng=6).objective_perm
        assert np.all(np.isfinite(stat))


def test_feasible_start():
    # weights (2, 3) orthogonal to a tensor that removes the first candidates
    ortho = np.empty((1, 1), dtype=object)
    ortho[0, 0] = np.ones((2, 3))
    v = perm_module._feasible_start([2, 3], ortho)
    assert any(np.any(vk != 0) for vk in v)
    assert abs(np.sum(np.multiply.outer(v[0], v[1]) * ortho[0, 0])) < 1e-12
    # the vector of ones is not orthogonal to the tensor: its projection is kept
    w = perm_module._project_start([np.ones(2), np.ones(3)], ortho)
    assert abs(np.sum(np.multiply.outer(w[0], w[1]) * ortho[0, 0])) < 1e-12
    # no nonzero tensor is orthogonal to a nonzero number
    ortho[0, 0] = np.array([2.0])
    assert all(not np.any(vk) for vk in perm_module._feasible_start([1], ortho))
    assert all(not np.any(vk) for vk in perm_module._project_start([np.ones(1)], ortho))


def test_constraints_follow_the_returned_order_of_the_components():
    # (R) constraints follow the returned order of the components
    strong = 3 * z
    weak = u
    x = [np.vstack([strong, weak])] * 2
    c1 = [[[1.0, 0.0]], [[1.0, 0.0]]]
    c2 = [[[0.0, 1.0]], [[0.0, 1.0]]]
    fits = [
        mcca_cov(x, r=2, init=start_matrix([c1, c2])),
        mcca_cov(x, r=2, init=start_matrix([c2, c1])),
    ]
    np.testing.assert_array_equal(fits[0].call_args["comp_order"], [0, 1])
    np.testing.assert_array_equal(fits[1].call_args["comp_order"], [1, 0])
    perms = draw_perms(4, 20 * 4, seed=5)
    # Replay the permutations of the second component
    expected = [
        2 * abs(np.mean(weak[perms[4 * j + 2]] * weak[perms[4 * j + 3]]))
        for j in range(20)
    ]
    for fit in fits:
        equal(fit.objective, [18, 2])
        rng = replay(perms)
        stat = permutation_test(x, fit, nperm=20, rng=rng).objective_perm[:, 1]
        assert rng.exhausted()
        equal(stat, expected)


def test_global_constraints_are_enforced_jointly():
    # (R) global orthogonality constraints are enforced jointly
    x = [z.reshape(1, -1), (z + u / 2).reshape(1, -1)]
    w = np.array([[2.0, 1.0], [1.0, 2.0]])
    fit = mcca_cov(x, w=w, r=2, scope="global", ortho="weight")
    perms = draw_perms(4, 10 * 4, seed=7)
    stat = permutation_test(x, fit, nperm=10, rng=replay(perms)).objective_perm[:, 1]
    assert np.all(np.isfinite(stat)) and np.all(stat > 0)
    # Replay the first permutation. With two scalar blocks, the direction
    # orthogonal to the first component is unique up to sign.
    v1 = np.array([fit.v[0, 0][0][0], fit.v[1, 0][0][0]])
    residual = deflate_x(x, fit.v[:, :1], "global")
    shuffled = [residual[i][:, perms[2 + i]] for i in range(2)]
    v2 = np.sqrt(2 / np.sum(v1**2)) * np.array([-v1[1], v1[0]])
    scores = np.column_stack([v2[0] * shuffled[0][0], v2[1] * shuffled[1][0]])
    equal(stat[0], np.sum(w * (scores.T @ scores)) / 4)

    # User-specified starting point
    start = start_matrix([[[[1.0]], [[1.0]]], [[[1.0]], [[-1.0]]]])
    fit = mcca_cov(x, w=w, r=2, scope="global", ortho="weight", init=start)
    stat = permutation_test(x, fit, nperm=5, rng=replay(perms)).objective_perm[:, 1]
    assert np.all(np.isfinite(stat)) and np.all(stat > 0.5)

    # Tensor blocks
    rng = np.random.default_rng(3)
    x = [rng.standard_normal((2, 2, 12)) for _ in range(2)]
    for ortho in ("weight", "score"):
        fit = mcca_cov(x, r=3, scope="global", ortho=ortho, init="svd")
        stat = permutation_test(x, fit, nperm=3, rng=1).objective_perm
        assert np.all(np.isfinite(stat)) and np.all(stat > 0)


def test_refits_use_the_objective_weights_of_the_fit():
    # (R) refits use the objective weights of the original fit
    rng = np.random.default_rng(6)
    x = [rng.standard_normal((2, 2, 12)) for _ in range(3)]
    w = np.array([[1, 0.1, 1], [0.1, 1, 2], [1, 2, 1]])
    perms = draw_perms(12, 3, seed=1)
    for init in ("svd", "cca"):
        fit = mcca_cov(x, w=w, init=init)
        reported = permutation_test(x, fit, nperm=1, rng=replay(perms)).objective_perm[0, 0]
        permuted = [xi[:, :, p] for xi, p in zip(x, perms)]
        equal(reported, mcca_cov(permuted, w=w, init=init).objective)
        # the objective weights matter
        assert abs(reported - mcca_cov(permuted, init=init).objective[0]) > 1e-3
