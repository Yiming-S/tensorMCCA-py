"""mcca_cov and mcca_cor: comparison with R and properties of the solutions."""

import numpy as np
import pytest

import tensormcca as tm
from helpers import dataset, kwargs_from_r, load, scalar, tensor_distance, vmat

REF = load("core")
FN = {"mcca.cov": tm.mcca_cov, "mcca.cor": tm.mcca_cor}


def _run(case):
    x = dataset(REF, scalar(case["data"]))
    kwargs = kwargs_from_r(case["args"], len(x))
    if case.get("init"):
        init = vmat(case["init"])
        kwargs["init"] = init if init.shape[1] > 1 else [init[i, 0] for i in range(init.shape[0])]
    return x, kwargs, FN[scalar(case["fn"])](x, **kwargs)


def _expectation(cid):
    """How closely a case can agree with R.

    The comparisons run with the behavior of the R code (see conftest.py),
    so every case must agree with R to rounding errors, except where the R
    result itself is not determined. Returns the tolerances on the objective
    values (relative) and on the canonical tensors, and the number of
    components to compare (None: all).
    """
    if "greedy" in cid:
        # the greedy search of the start depends on the arbitrary signs of
        # the singular vectors, which differ between RSpectra and LAPACK
        return 1e-3, 5e-2, 1
    if cid.startswith(("cov E block", "cor E")):
        # datasets with modes of dimension 1: after the first component the
        # R result depends on rounding errors (a quantity that is zero in
        # exact arithmetic is compared to 1e-14)
        return 1e-7, 1e-6, 1
    return 1e-7, 1e-6, None


@pytest.mark.parametrize("case", REF["fits"], ids=lambda c: scalar(c["id"]))
def test_fit_matches_r(case):
    cid = scalar(case["id"])
    x, kwargs, fit = _run(case)
    m, n = len(x), x[0].shape[-1]
    r = fit.objective.size

    # structure of the result
    assert fit.v.shape == (m, r)
    assert fit.block_score.shape == (n, m, r) and fit.global_score.shape == (n, r)
    assert fit.iters.shape == (r,) and np.all(fit.iters >= 1)
    assert np.all(np.isfinite(fit.objective))
    assert np.all(np.diff(fit.objective) <= 1e-12)  # sorted
    assert sorted(fit.call_args["comp_order"]) == list(range(r))
    if scalar(case["fn"]) == "mcca.cov":
        assert np.allclose(fit.block_score, tm.canon_scores(x, fit.v), atol=1e-8)
    else:
        # with the behavior of the R function (used in this comparison) the
        # scores returned by mcca_cor are those of the deflated data; they
        # are the scores of the returned weights only if these weights
        # satisfy the orthogonality constraints (see
        # test_correction_of_the_start)
        var = np.mean(fit.block_score**2, axis=0)
        assert np.all(np.isclose(var, 1.0) | np.isclose(var, 0.0))
    assert np.allclose(fit.global_score, fit.block_score.mean(axis=1))

    rf = case["fit"]
    if "error" in rf:  # the R function stopped with an error
        return
    tol_obj, tol_v, ncomp = _expectation(cid)
    robj = np.array(rf["objective"], dtype=float)
    assert robj.size == r
    ncomp = r if ncomp is None else min(ncomp, r)
    assert np.allclose(fit.objective[:ncomp], robj[:ncomp], rtol=tol_obj, atol=1e-8)
    # canonical weights are compared for the components that have a positive
    # objective value (the others are not determined)
    keep = [l for l in range(ncomp) if robj[l] > 1e-8 * max(robj[0], 1e-300)]
    if keep:
        assert tensor_distance(fit.v[:, keep], vmat(rf["v"])[:, keep]) < tol_v
    if ncomp == r:
        # same order of the components and same numbers of iterations
        assert list(fit.call_args["comp_order"]) == [int(k) - 1 for k in rf["comp_order"]]
        assert list(fit.iters) == [int(k) for k in rf["iters"]]


# ------------------------------------------------------------- constraints

XA = dataset(REF, "A")
XG = dataset(REF, "G")
WMAT = np.array([[1, 2, 0.5], [2, 0, 1], [0.5, 1, 2]])


def _score_cov(fit):
    n = fit.block_score.shape[0]
    return np.einsum("tik,til->ikl", fit.block_score, fit.block_score) / n


@pytest.mark.parametrize("scope", ["block", "global"])
@pytest.mark.parametrize("ortho", ["score", "weight"])
@pytest.mark.parametrize("w", [None, WMAT])
def test_cov_constraints(scope, ortho, w):
    fit = tm.mcca_cov(XA, r=3, w=w, scope=scope, ortho=ortho)
    r = 3
    wm = 1 - np.eye(3) if w is None else (w + w.T) / 2
    # objective values
    for l in range(r):
        s = fit.block_score[:, :, l]
        assert np.isclose(fit.objective[l], np.sum(wm * (s.T @ s)) / 40)
    assert np.isclose(tm.objective_cov(XA, fit.v, w), fit.objective.sum())
    # scaling
    if scope == "block":
        assert np.allclose(tm.tnsr_rk1_nrm(fit.v), 1.0)
    else:
        assert np.allclose(tm.tnsr_rk1_nrm(fit.v, "global"), 1.0)
    # orthogonality
    if ortho == "score" and scope == "block":
        cov = _score_cov(fit)
        off = cov - np.einsum("ikk->ik", cov)[:, :, None] * np.eye(r)
        assert np.max(np.abs(off)) < 1e-8
    elif ortho == "score":
        g = fit.global_score
        gram = g.T @ g / 40
        assert np.max(np.abs(gram - np.diag(np.diag(gram)))) < 1e-8
    elif scope == "block":
        modes = fit.call_args["ortho_cnstr"]
        for i in range(3):
            for k in range(r):
                for l in range(k + 1, r):
                    for mode in modes[i, k, l]:
                        assert abs(fit.v[i, k][mode] @ fit.v[i, l][mode]) < 1e-8
    else:
        cp = tm.tnsr_rk1_cp(fit.v).sum(axis=2)
        assert np.max(np.abs(cp - np.diag(np.diag(cp)))) < 1e-8


@pytest.mark.parametrize("ortho", ["score", "weight"])
def test_cor_constraints(ortho):
    fit = tm.mcca_cor(XG, r=3, ortho=ortho)
    cov = _score_cov(fit)
    assert np.allclose(np.einsum("ikk->ik", cov), 1.0)  # unit variances
    for l in range(3):
        s = fit.block_score[:, :, l]
        assert np.isclose(fit.objective[l], np.sum(s.T @ s) / 200)
        # with w = 1 the objective is m plus the sum of correlations
        assert np.isclose(fit.objective[l], 3 + tm.objective_cor(XG, fit.v[:, l]))
    if ortho == "score":
        off = cov - np.eye(3)
        assert np.max(np.abs(off)) < 1e-8
    else:
        modes = fit.call_args["ortho_cnstr"]
        for i in range(3):
            for k in range(3):
                for l in range(k + 1, 3):
                    for mode in modes[i, k, l]:
                        assert abs(fit.v[i, k][mode] @ fit.v[i, l][mode]) < 1e-8


@pytest.mark.parametrize("method,cnstr", [("alldim", None), ("maxdim", None), (None, [0, 1, 2])])
def test_weight_constraint_options(method, cnstr):
    opts = {"method": method} if cnstr is None else {"cnstr": cnstr}
    fit = tm.mcca_cov(XA, r=3, ortho="weight", control={"ortho": opts})
    modes = fit.call_args["ortho_cnstr"]
    expected = {"alldim": [[0], [0, 1], [0, 1, 2]], "maxdim": [[0], [1], [2]]}.get(method, [[0], [1], [2]])
    for i in range(3):
        for k in range(3):
            for l in range(3):
                if k == l:
                    assert modes[i, k, l] is None
                    continue
                assert list(modes[i, k, l]) == expected[i]
                for mode in modes[i, k, l]:
                    assert abs(fit.v[i, k][mode] @ fit.v[i, l][mode]) < 1e-8


def test_solution_improves_on_the_start_and_on_fewer_iterations():
    v0 = tm.mcca_init_cca(XA)
    fit = tm.mcca_cov(XA, r=1)
    assert fit.objective[0] >= tm.objective_cov(XA, v0) - 1e-10
    short = tm.mcca_cov(XA, r=1, maxit=1)
    assert short.iters[0] == 1 and fit.objective[0] >= short.objective[0] - 1e-10
    v0 = tm.mcca_init_cca(XG, w=1, objective="cor")
    fit = tm.mcca_cor(XG, r=1)
    assert fit.objective[0] >= 3 + tm.objective_cor(XG, v0) - 1e-10


@pytest.mark.parametrize("optim", ["grad.scale", "grad.rotate"])
def test_gradient_methods_reach_the_bca_solution(optim):
    ref = tm.mcca_cov(XA, r=1)
    fit = tm.mcca_cov(XA, r=1, optim=optim)
    assert np.isclose(fit.objective[0], ref.objective[0], rtol=1e-4)
    assert tensor_distance(fit.v, ref.v) < 5e-3
    assert np.allclose(tm.tnsr_rk1_nrm(fit.v), 1.0)


# ---------------------------------------------------------- invariance


def test_cov_scaling_and_centering_of_the_data():
    ref = tm.mcca_cov(XA, r=2)
    fit = tm.mcca_cov([3.0 * xi + 5.0 for xi in XA], r=2)
    assert np.allclose(fit.objective, 9 * ref.objective, rtol=1e-8)
    assert tensor_distance(fit.v, ref.v) < 1e-6


def test_cor_does_not_depend_on_the_scale_of_the_data():
    ref = tm.mcca_cor(XG, r=3)
    for scale in (1e-2, 30.0, 1e3):
        fit = tm.mcca_cor([scale * xi - 1.0 for xi in XG], r=3)
        assert np.allclose(fit.objective, ref.objective, rtol=1e-6)
        # weights scale inversely to the data
        scaled = fit.v.copy()
        for i in range(3):
            for l in range(3):
                scaled[i, l] = [vk * scale ** (1 / len(fit.v[i, l])) for vk in fit.v[i, l]]
        assert tensor_distance(scaled, ref.v) < 1e-4


def test_order_of_the_datasets():
    ref = tm.mcca_cov(XA, r=1, init="svd")
    fit = tm.mcca_cov(XA[::-1], r=1, init="svd")
    assert np.isclose(fit.objective[0], ref.objective[0], rtol=1e-6)
    assert tensor_distance(fit.v[::-1], ref.v) < 1e-3


# ------------------------------------------------------------ other inputs


def test_vector_dataset_and_single_variable():
    x = dataset(REF, "E")
    assert x[0].ndim == 1
    fit = tm.mcca_cov(x, r=2)
    assert fit.v.shape == (4, 2) and fit.v[0, 0][0].shape == (1,)
    same = tm.mcca_cov([x[0].reshape(1, -1)] + x[1:], r=2)
    assert np.allclose(fit.objective, same.objective)
    fit = tm.mcca_cor(x, r=1)
    assert np.isfinite(fit.objective[0])


def test_number_of_components_is_capped():
    rng = np.random.default_rng(0)
    x = [rng.standard_normal((2, 30)), rng.standard_normal((3, 30))]
    assert tm.mcca_cov(x, r=10, ortho="weight").objective.size == 3
    assert tm.mcca_cov(x, r=10).objective.size == 3
    assert tm.mcca_cov(x, r=10, scope="global", ortho="weight").objective.size == 5
    assert tm.mcca_cor(x, r=10, ortho="weight").objective.size == 3
    small = [xi[:, :3] for xi in x]
    assert tm.mcca_cov(small, r=10).objective.size == 2  # n - 1


def test_starting_weights():
    rng = np.random.default_rng(1)
    start = np.empty((3, 2), dtype=object)
    for i in range(3):
        for l in range(2):
            start[i, l] = [rng.standard_normal(k) for k in XA[i].shape[:-1]]
    fit = tm.mcca_cov(XA, r=3, init=start)
    assert fit.call_args["init_method"] is None and fit.call_args["init_val"].shape == (3, 2)
    assert fit.objective.size == 3
    one = tm.mcca_cov(XA, r=2, init=[start[i, 0] for i in range(3)])
    assert one.call_args["init_val"].shape == (3, 1)
    # the solution of a first run is a fixed point
    ref = tm.mcca_cov(XA, r=1)
    again = tm.mcca_cov(XA, r=1, init=[ref.v[i, 0] for i in range(3)])
    assert np.isclose(again.objective[0], ref.objective[0], rtol=1e-8)
    with pytest.raises(ValueError):
        tm.mcca_cov(XA, init=[start[0, 0], start[1, 0]])
    with pytest.raises(ValueError):
        tm.mcca_cov(XA, init=[start[0, 0], start[1, 0], start[1, 0]])


def test_random_options_are_reproducible():
    for kwargs in (dict(init="random"), dict(sweep="random"),
                   dict(ortho="weight", control={"ortho": {"method": "random"}})):
        a = tm.mcca_cov(XA, r=3, rng=11, **kwargs)
        b = tm.mcca_cov(XA, r=3, rng=11, **kwargs)
        assert np.array_equal(a.objective, b.objective)
        assert tensor_distance(a.v, b.v) == 0
    a = tm.mcca_cor(XG, r=2, init="random", sweep="random", rng=5)
    b = tm.mcca_cor(XG, r=2, init="random", sweep="random", rng=5)
    assert np.array_equal(a.objective, b.objective)
    c = tm.mcca_cov(XA, r=1, init="random", rng=1)
    d = tm.mcca_cov(XA, r=1, init="random", rng=2)
    assert tensor_distance(c.v, d.v) > 0 or c.iters[0] != d.iters[0]
    for sweep_fit in (tm.mcca_cov(XA, r=1, scope="global", sweep="random", rng=3),):
        assert np.isclose(sweep_fit.objective[0], tm.mcca_cov(XA, r=1, scope="global").objective[0], rtol=1e-3)


def test_call_args_and_result_access():
    fit = tm.mcca_cov(XA, r=2, w=WMAT, tol=1e-7, maxit=50, control={"init": {"k": 3}})
    ca = fit.call_args
    assert ca["objective_type"] == "cov" and ca["scope"] == "block" and ca["ortho_type"] == "score"
    assert ca["r"] == 2 and ca["maxit"] == 50 and ca["tol"] == 1e-7 and ca["init_method"] == "cca"
    assert ca["init_args"]["k"] == 3 and ca["optim"] == "bca" and ca["sweep"] == "cyclical"
    assert np.allclose(ca["w"], (WMAT + WMAT.T) / 2)
    assert ca["ortho_cnstr"].shape == (3, 1)
    assert fit["objective"] is fit.objective and "v" in fit
    fit = tm.mcca_cor(XG, r=2, w=2)
    assert fit.call_args["objective_type"] == "cor" and np.all(fit.call_args["w"] == 2)
    assert np.allclose(fit.objective, 2 * tm.mcca_cor(XG, r=2).objective)


def test_errors():
    with pytest.raises(ValueError):
        tm.mcca_cov(XA, r=2, optim="grad.scale")  # score constraints
    with pytest.raises(ValueError):
        tm.mcca_cov(XA, r=2, optim="grad.rotate", ortho="weight", scope="global")
    with pytest.raises(ValueError):
        tm.mcca_cor(XG, r=2, optim="grad.scale")
    with pytest.raises(ValueError):
        tm.mcca_cov(XA, scope="local")
    with pytest.raises(ValueError):
        tm.mcca_cor(XG, optim="grad.rotate")
    with pytest.raises(ValueError):
        tm.mcca_cov(XA, r=0)
    with pytest.raises(ValueError):
        tm.mcca_cov(XA[:1])
    with pytest.raises(ValueError):
        tm.mcca_cov(XA, w=-np.ones((3, 3)))
    with pytest.raises((ValueError, TypeError)):
        tm.mcca_cov(XA[0])


def test_verbose(capsys):
    tm.mcca_cov(XA, r=1, verbose=True)
    out = capsys.readouterr().out
    assert "Component 1" in out and "Iteration 0" in out and "Objective" in out


# ------------------------------------------------- correction of mcca_cor

COR_FITS = [c for c in REF["fits"] if scalar(c["fn"]) == "mcca.cor"]


def _score_correlations(x, v):
    """Largest absolute correlation between the scores of two components of
    the same dataset, for each pair of components (r x r array)."""
    score = tm.canon_scores(x, v)
    n, m, r = score.shape
    out = np.zeros((r, r))
    for i in range(m):
        s = score[:, i, :]
        sd = np.sqrt(np.sum(s * s, axis=0))
        ok = sd > 1e-10 * max(sd.max(), 1e-300)
        cor = np.zeros((r, r))
        cor[np.ix_(ok, ok)] = (s[:, ok].T @ s[:, ok]) / np.outer(sd[ok], sd[ok])
        out = np.maximum(out, np.abs(cor - np.diag(np.diag(cor))))
    return out


@pytest.mark.parametrize("case", COR_FITS, ids=lambda c: scalar(c["id"]))
def test_cor_solutions_satisfy_their_constraints(case):
    """Default behavior (the correction is on)."""
    x, kwargs, fit = _run(case)
    r = fit.objective.size
    # the scores returned are the scores of the weights returned
    assert np.allclose(fit.block_score, tm.canon_scores(x, fit.v), atol=1e-8)
    if kwargs.get("ortho", "score") == "score":
        assert np.max(_score_correlations(x, fit.v), initial=0.0) < 1e-8
    elif r > 1:
        modes = fit.call_args["ortho_cnstr"]
        for i in range(len(x)):
            for k in range(r):
                for l in range(k + 1, r):
                    for mode in modes[i, k, l]:
                        a, b = fit.v[i, k][mode], fit.v[i, l][mode]
                        assert abs(a @ b) <= 1e-8 * np.linalg.norm(a) * np.linalg.norm(b)


@pytest.mark.parametrize("case", COR_FITS, ids=lambda c: scalar(c["id"]))
def test_correction_changes_only_the_infeasible_solutions(case, monkeypatch):
    """The correction leaves a fit as it is up to the first component whose
    R solution violates the constraints."""
    from tensormcca import _compat

    x, kwargs, fit = _run(case)
    monkeypatch.setattr(_compat, "START", True)
    _, _, rfit = _run(case)
    r = rfit.objective.size
    violation = _score_correlations(x, rfit.v)
    order = list(rfit.call_args["comp_order"])  # order of calculation
    by_calc = [order.index(c) for c in sorted(order)]
    # first component, in the order of calculation, that is correlated with
    # an earlier one
    bad = next((j for j in range(r) if kwargs.get("ortho", "score") == "score"
                and any(violation[by_calc[j], by_calc[k]] > 1e-6 for k in range(j))), r)
    if bad == r:
        # nothing to correct: the two fits are the same
        assert np.array_equal(fit.objective, rfit.objective)
        assert tensor_distance(fit.v, rfit.v) == 0
        return
    # the components calculated before are the same
    porder = list(fit.call_args["comp_order"])
    for c in sorted(order)[:bad]:
        a, b = porder.index(c), order.index(c)
        assert fit.objective[a] == rfit.objective[b]
        assert tensor_distance(fit.v[:, [a]], rfit.v[:, [b]]) == 0
    # the corrected component has a smaller objective value than the
    # infeasible point that the R algorithm returns
    c = sorted(order)[bad]
    assert fit.objective[porder.index(c)] < rfit.objective[order.index(c)]


def test_correction_of_the_start(monkeypatch):
    """The case described in docs/porting-notes.md."""
    from tensormcca import _compat

    x = dataset(REF, "C")
    fit = tm.mcca_cor(x, r=3)
    assert np.max(_score_correlations(x, fit.v)) < 1e-8
    assert np.allclose(fit.objective, [13.4007, 12.2159, 4.9342], atol=1e-3)
    # behavior of the R function: the starting point of the third component
    # is returned although its scores are correlated with the previous ones
    monkeypatch.setattr(_compat, "START", True)
    rfit = tm.mcca_cor(x, r=3)
    assert np.allclose(rfit.objective, [13.4007, 12.2159, 8.5509], atol=1e-3)
    assert np.max(_score_correlations(x, rfit.v)) > 0.5  # correlation 0.55
    assert not np.allclose(rfit.block_score, tm.canon_scores(x, rfit.v), atol=1e-3)


def test_high_order_data():
    # sum of correlations with data of order 5: the R function stops with an
    # error in this case (see docs/porting-notes.md)
    x = dataset(REF, "D")
    fit = tm.mcca_cor(x, r=2)
    cov = _score_cov(fit)
    assert np.allclose(np.einsum("ikk->ik", cov), 1.0)
    assert np.max(np.abs(cov - np.eye(2))) < 1e-8
    assert fit.objective[0] >= 3 + tm.objective_cor(x, tm.mcca_init_cca(x, w=1, objective="cor")) - 1e-8
