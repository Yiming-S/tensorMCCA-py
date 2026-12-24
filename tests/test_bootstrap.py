"""Bootstrap (mcca_boot, mcca_boot_ci): comparison with R and properties.

The first part compares the two functions with the R package on the
reference file ``reference/bootstrap.json``: the resampling indices drawn by
R are replayed, so that each bootstrap replicate is the refit of the same
sample in R and in Python. The second and third parts are the tests of the
R package (``tests/bootstrap.R`` and ``tests/bootstrap-ci.R``). The last part
covers what is specific to the Python functions (generators, parallel
execution, names of the options).

Tolerances: ``TOL`` for the bootstrap replicates and the intervals
calculated from them (refits by R and by Python), ``TOL_LOOSE`` for the case
where the R result depends on rounding errors, ``TOL_CI`` for the intervals
calculated by the two packages from the same bootstrap object.
"""

import re
import sys
import warnings
from functools import lru_cache

import numpy as np
import pytest
from scipy.stats import norm

import tensormcca as tm
from helpers import ReplayRNG, arr, dataset, expand, fit_from_r, load, scalar, vmat
from tensormcca import bootstrap as bt
from tensormcca._utils import Bunch

REF = load("bootstrap")
FITS = {scalar(f["name"]): f for f in REF["fits"]}
CASES = REF["cases"]
TOL = 1e-6
TOL_LOOSE = 1e-4
TOL_CI = 1e-10
TYPES = ["basic", "normal", "normal-debiased", "percentile"]
KEYS = ["basic", "normal", "normal_debiased", "percentile"]
COR_ITEMS = ("block_score_cor", "global_score_cor", "noise_cor")


def _tolerance(cid):
    """Agreement that can be expected from the refits of a case."""
    if cid == "A w1":
        # Objective weights with a nonzero diagonal (variances in the
        # objective): the result of R's block update of a dataset of order 3
        # (optim.gen.cov) jumps between two values under perturbations of
        # the size of rounding errors, so the iterations of R and Python
        # part and the solutions only agree up to the tolerance of
        # convergence of the fit.
        return TOL_LOOSE
    return TOL


# ---------------------------------------------------------------------------
# Reading the reference file
# ---------------------------------------------------------------------------


def _stats(d):
    """Estimates written by R (one replicate or the original sample) in the
    form returned by mcca_boot."""
    out = Bunch()
    for name, val in d.items():
        if name == "v":
            out[name] = vmat(val)
        elif name in ("noise_cov", "noise_cor"):
            out[name] = [arr(z) for z in val]
        else:
            out[name] = arr(val)
    return out


def _boot_from_r(case):
    """Bootstrap object calculated by R, in the form returned by mcca_boot."""
    return Bunch(original=_stats(case["original"]),
                 bootstrap=[_stats(b) for b in case["bootstrap"]])


def _control(case):
    ctl = case["control"]  # an empty R list is written as []
    return {key: scalar(val) for key, val in ctl.items()} if isinstance(ctl, dict) else {}


def _fit(name):
    f = FITS[name]
    return dataset(REF, scalar(f["data"])), fit_from_r(f["fit"])


@lru_cache(maxsize=None)
def _run(k):
    """mcca_boot for case ``k`` on the resampling indices drawn by R."""
    case = CASES[k]
    x, fit = _fit(scalar(case["fit"]))
    rng = ReplayRNG(case["draws"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        boot = bt.mcca_boot(x, fit, target=case["target"],
                            resample=scalar(case["resample"]),
                            nboot=int(scalar(case["nboot"])),
                            control=_control(case), rng=rng)
    assert rng.exhausted()
    return boot, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def _close(a, b, tol, scale=None):
    """Same shape, same missing values and largest difference at most ``tol``
    times ``scale`` (default: the largest absolute value of ``b``)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    if a.size == 0 or np.all(np.isnan(b)):
        return True
    if scale is None:
        scale = np.nanmax(np.abs(b))
    return bool(np.nanmax(np.abs(a - b)) <= tol * max(scale, 1e-300))


def _assert_weights_close(pv, rv, tol):
    """Canonical tensors, relative to the largest norm of the tensors of the
    component (signs included: the replicates are aligned with the fit)."""
    assert pv.shape == rv.shape
    for l in range(rv.shape[1]):
        tr = [expand(rv[i, l]) for i in range(rv.shape[0])]
        scale = max(max(np.linalg.norm(t) for t in tr), 1e-300)
        for i in range(rv.shape[0]):
            tp = expand(pv[i, l])
            assert tp.shape == tr[i].shape
            assert np.max(np.abs(tp - tr[i])) <= tol * scale, (i, l)


def _assert_stats_close(py, r, tol):
    """Estimates of one replicate or of the original sample. Covariances are
    compared relative to the largest one of the matrix, correlations in
    absolute value."""
    assert list(py.keys()) == list(r.keys())
    for name, val in r.items():
        if name == "v":
            _assert_weights_close(py[name], val, tol)
            continue
        scale = 1.0 if name in COR_ITEMS else None
        if isinstance(val, list):
            assert len(py[name]) == len(val)
            for a, b in zip(py[name], val):
                assert _close(a, b, tol, scale), name
        else:
            assert _close(py[name], val, tol, scale), name


def _ci_keys(original):
    """Items of the result of mcca_boot_ci in the order of the R function,
    where the intervals of the global scores come before those of the block
    scores."""
    order = ["v", "global_score_cov", "block_score_cov", "global_score_cor",
             "block_score_cor", "noise_cov", "noise_cor"]
    return [name for name in order if name in original]


def _assert_result_close(py, r, tol, vector=False):
    """One result of mcca_boot_ci (bias, se, intervals, nvalid) against R.
    For canonical weights R returns the bias and the standard error as
    vectors (column-major order)."""
    assert set(py.keys()) == set(r.keys())
    for name, val in r.items():
        a, b = py[name], arr(val)
        if vector and name in ("bias", "se"):
            # vectors, as in R (the vectorized tensor in column-major order)
            shape = py[[k for k in py if k not in ("bias", "se")][0]].shape[:-1]
            assert a.shape == (int(np.prod(shape)),)
        if name == "nvalid":
            assert np.array_equal(a, b)
        else:
            assert _close(a, b, tol, max(1.0, np.nanmax(np.abs(b), initial=0.0))), name


def _assert_ci_close(py, r, tol):
    """Result of mcca_boot_ci against the result written by R."""
    for name, val in r.items():
        if name == "v":
            assert py.v.shape == (len(val[0]), len(val))
            for l in range(len(val)):
                for i in range(len(val[l])):
                    _assert_result_close(py.v[i, l], val[l][i], tol, vector=True)
        elif name.startswith("global"):
            _assert_result_close(py[name], val, tol)
        else:
            assert len(py[name]) == len(val)
            for a, b in zip(py[name], val):
                _assert_result_close(a, b, tol)


def _replicate_numbers(message):
    """Replicates named by the warning on the corrected covariance matrix."""
    found = re.search(r"bootstrap replicates \(([^)]*)\)", message)
    if not found:
        return []
    return [int(z) for z in found.group(1).replace(", ...", "").split(",")]


# ---------------------------------------------------------------------------
# Comparison with R
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", range(len(CASES)), ids=lambda k: scalar(CASES[k]["id"]))
def test_boot_matches_r(k):
    case = CASES[k]
    cid = scalar(case["id"])
    tol = _tolerance(cid)
    boot, caught = _run(k)
    nboot = int(scalar(case["nboot"]))

    # structure of the result
    assert list(boot.keys()) == ["bootstrap", "original"]
    assert len(boot.bootstrap) == nboot == len(case["bootstrap"])

    # estimates for the original sample and for each replicate
    _assert_stats_close(boot.original, _stats(case["original"]), 1e-10)
    for b in range(nboot):
        _assert_stats_close(boot.bootstrap[b], _stats(case["bootstrap"][b]), tol)

    # warnings: same samples with an indefinite corrected covariance matrix
    # (numbered from 1 in R), same number of matrices with a variance that
    # is not positive
    def split(messages):
        psd = [msg for msg in messages if "positive semidefinite" in msg]
        var = [msg for msg in messages if "non-positive" in msg]
        assert len(psd) + len(var) == len(messages)
        return psd, var

    py_psd, py_var = split(caught)
    r_psd, r_var = split(case["warned"])
    assert len(py_psd) == len(r_psd) <= 1 and len(py_var) == len(r_var)
    if r_psd:
        assert ("the original sample" in py_psd[0]) == ("the original sample" in r_psd[0])
        assert _replicate_numbers(py_psd[0]) == [b - 1 for b in _replicate_numbers(r_psd[0])]
        nan = [b for b in range(nboot)
               if np.any(np.isnan(boot.bootstrap[b].global_score_cor))]
        assert _replicate_numbers(py_psd[0]) == nan[:10]


CI_CASES = [k for k in range(len(CASES)) if CASES[k]["ci"]]


@pytest.mark.parametrize("k", CI_CASES, ids=lambda k: scalar(CASES[k]["id"]))
def test_boot_ci_matches_r(k):
    case = CASES[k]
    boot, _ = _run(k)
    rboot = _boot_from_r(case)
    for call in case["ci"]:
        level = float(scalar(call["level"]))
        for obj, tol in ((boot, _tolerance(scalar(case["id"]))), (rboot, TOL_CI)):
            # intervals from the replicates calculated by Python on the
            # indices of R, then from the bootstrap object of R itself
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                ci = bt.mcca_boot_ci(obj, level=level, type=call["type"])
            assert list(ci.keys()) == _ci_keys(obj.original)
            _assert_ci_close(ci, call["value"], tol)
            assert len(caught) == len(call["warned"])
            for py_msg, r_msg in zip(caught, call["warned"]):
                # same items with undefined correlations
                names = re.search(r"replicates \(([^)]*)\)", r_msg).group(1)
                assert f"({names.replace('.', '_')})" in str(py_msg.message)


@pytest.mark.parametrize("case", REF["synthetic"], ids=lambda c: scalar(c["id"]))
def test_boot_ci_of_given_objects_matches_r(case):
    obj = _boot_from_r(case)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ci = bt.mcca_boot_ci(obj, level=float(scalar(case["level"])), type=case["type"])
    assert list(ci.keys()) == _ci_keys(obj.original)
    _assert_ci_close(ci, case["value"], TOL_CI)
    assert len(caught) == len(case["warned"])


def test_quantiles_match_r():
    q = REF["quantile"]
    x = np.array(q["x"], dtype=float)
    probs = np.array(q["probs"], dtype=float)
    ours = bt._quantile(x.reshape(1, -1), probs)[0]
    assert np.allclose(ours, np.array(q["value"], dtype=float), rtol=0, atol=1e-14)
    assert np.allclose(ours, np.quantile(x, probs), rtol=0, atol=1e-14)
    assert np.allclose(norm.ppf(probs), np.array(q["qnorm"], dtype=float), rtol=1e-13)
    # every sample size, constant samples and a single value
    rng = np.random.default_rng(0)
    for size in range(1, 12):
        y = rng.standard_normal((3, size))
        assert np.allclose(bt._quantile(y, probs), np.quantile(y, probs, axis=1).T,
                           rtol=0, atol=1e-14)
    assert np.array_equal(bt._quantile(np.full((2, 5), 0.1), probs), np.full((2, 13), 0.1))


# ---------------------------------------------------------------------------
# Tests of the R package: tests/bootstrap.R
# ---------------------------------------------------------------------------


def fixture(r=1, m=3, n=40):
    """Datasets sharing a signal and a fit whose weights are unit vectors."""
    rng = np.random.default_rng(2101)
    signal = rng.standard_normal((3, n))
    x = []
    for _ in range(m):
        a = signal + 0.3 * rng.standard_normal((3, n))
        x.append(a - a.mean(axis=1, keepdims=True))
    v = np.empty((m, r), dtype=object)
    score = np.zeros((n, m, r))
    for i in range(m):
        for j in range(r):
            v[i, j] = [np.eye(3)[:, j].copy()]
            score[:, i, j] = v[i, j][0] @ x[i]
    fit = Bunch(
        v=v, block_score=score, global_score=score.mean(axis=1),
        call_args=dict(objective_type="cov", r=r, w=1 - np.eye(m), scope="block",
                       ortho_type="weight", optim="bca", init_method="svd",
                       init_val=None, sweep="cyclical", maxit=40, tol=1e-6,
                       control={}),
    )
    return Bunch(x=x, fit=fit)


def cov(x, y=None):
    """Covariance between the columns of x and y, as R's cov."""
    full = np.cov(x, x if y is None else y, rowvar=False)
    k = np.atleast_2d(x).shape[1] if np.ndim(x) > 1 else 1
    return np.atleast_2d(full)[:k, k:] if y is not None else np.atleast_2d(np.cov(x, rowvar=False))


def cov2cor(s):
    d = 1 / np.sqrt(np.diag(s))
    return s * np.outer(d, d)


def lower(s, diag=True):
    """Lower triangle of a matrix, column by column."""
    k = s.shape[0]
    return np.array([s[i, j] for j in range(k) for i in range(k)
                     if i > j or (diag and i == j)])


def equal(a, b, tol=1e-11):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.allclose(a, b, rtol=tol, atol=tol)


def same_weights(v1, v2):
    assert v1.shape == v2.shape
    for a, b in zip(v1.reshape(-1), v2.reshape(-1)):
        assert len(a) == len(b)
        for ak, bk in zip(a, b):
            equal(ak, bk)


def copy_fit(fit):
    """Copy of a fit whose weights, scores and options can be changed."""
    out = Bunch(fit)
    out.v = np.empty(fit.v.shape, dtype=object)
    for idx in np.ndindex(*fit.v.shape):
        out.v[idx] = [vk.copy() for vk in fit.v[idx]]
    out.block_score = fit.block_score.copy()
    out.global_score = fit.global_score.copy()
    out.call_args = dict(fit.call_args)
    return out


def test_single_component_score_covariance_and_correlation():
    z = fixture()
    both = bt.calculate_score_cov(z.fit, ["cov", "cor"], unbiased=True)
    expected = np.zeros((1, 1))
    for i in range(3):
        for j in range(3):
            if i != j:
                expected += cov(z.fit.block_score[:, i, :], z.fit.block_score[:, j, :]) / 6
    equal(both.global_score_cov, expected)
    equal(both.global_score_cor, np.ones((1, 1)))
    only_cor = bt.calculate_score_cov(z.fit, "cor", unbiased=True)
    equal(only_cor.global_score_cor, np.ones((1, 1)))
    assert list(only_cor.keys()) == ["block_score_cor", "global_score_cor"]
    assert bt.calculate_score_cov(z.fit, "cov", True, False).block_score_cov.shape == (6, 1)
    assert bt.calculate_score_cov(z.fit, "cor", True, False).global_score_cor.shape == (0,)
    with pytest.raises(ValueError, match="'cov', 'cor'"):
        bt.calculate_score_cov(z.fit, "var")


def test_multiple_component_score_covariance_preserves_cross_terms():
    z = fixture(2)
    expected = np.zeros((2, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                expected += cov(z.fit.block_score[:, i, :], z.fit.block_score[:, j, :]) / 6
    both = bt.calculate_score_cov(z.fit, ["cov", "cor"], True)
    equal(both.global_score_cov, expected)
    equal(both.block_score_cov[:, :, 1], np.cov(z.fit.block_score[:, :, 1], rowvar=False))
    equal(bt.calculate_score_cov(z.fit, "cov", False).global_score_cov,
          np.cov(z.fit.global_score, rowvar=False))
    equal(bt.calculate_score_cov(z.fit, "cor", False).global_score_cor,
          np.corrcoef(z.fit.global_score, rowvar=False))
    equal(bt.calculate_score_cov(z.fit, "cor", False).block_score_cor[:, :, 0],
          np.corrcoef(z.fit.block_score[:, :, 0], rowvar=False))
    # packed form: lower triangle, column by column
    packed = bt.calculate_score_cov(z.fit, ["cov", "cor"], True, False)
    equal(packed.global_score_cov, lower(both.global_score_cov))
    equal(packed.global_score_cor, lower(both.global_score_cor, False))
    for l in range(2):
        equal(packed.block_score_cov[:, l], lower(both.block_score_cov[:, :, l]))
        equal(packed.block_score_cor[:, l], lower(both.block_score_cor[:, :, l], False))


def test_noise_covariance_lower_triangle_serialization():
    z = fixture(2)
    # Add noise to keep the estimates away from zero: differences of
    # covariances can otherwise be negative in small samples.
    rng = np.random.default_rng(7)
    z.x = [a + rng.standard_normal(a.shape) for a in z.x]
    full = bt.calculate_noise_cov(z.x, z.fit, ["cov", "cor"], True, True)
    saved = bt.calculate_noise_cov(z.x, z.fit, ["cov", "cor"], True, False)
    # The loadings are the first two unit vectors, so the factors of a
    # dataset are its first two features. Their covariance is averaged
    # over the pairs of distinct datasets.
    signal = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            if i != j:
                signal[:2, :2] += cov(z.x[i][:2, :].T, z.x[j][:2, :].T) / 6
    for i in range(3):
        expected = np.cov(z.x[i]) - signal
        assert np.all(np.linalg.eigvalsh(expected) > 0)
        equal(full.noise_cov[i], expected)
        equal(saved.noise_cov[i], lower(expected))
        equal(saved.noise_cor[i], lower(cov2cor(expected), False))


def test_residual_bootstrap_uses_scope_and_retains_one_component_matrices():
    for r in (1, 2):
        z = fixture(r)
        got = bt.calculate_residuals(z.x, z.fit, True)
        for i in range(3):
            expected = z.x[i].copy()
            expected[:r, :] = 0
            equal(got[i], expected)
            equal(bt.calculate_residuals(z.x, z.fit, False)[i], expected)


def test_residual_projection_removes_the_loading_span_only():
    z = fixture(2)
    z.fit.call_args["scope"] = "global"
    for i in range(3):
        z.fit.v[i, 1] = z.fit.v[i, 0]
    got = bt.calculate_residuals(z.x, z.fit, True)
    for i in range(3):
        expected = z.x[i].copy()
        expected[0, :] = 0
        equal(got[i], expected)


def test_residuals_of_tensor_datasets():
    # matrix form (variables in column-major order) and array form
    x, fit = _fit("B.global.weight")
    mat = bt.calculate_residuals(x, fit, True)
    full = bt.calculate_residuals(x, fit, False)
    for i in range(3):
        assert full[i].shape == x[i].shape
        assert np.array_equal(mat[i], full[i].reshape((-1, x[i].shape[-1]), order="F"))
        # the residuals are orthogonal to the canonical tensors
        for l in range(2):
            t = expand(fit.v[i, l])
            assert np.max(np.abs(np.tensordot(t, full[i], axes=t.ndim))) < 1e-10


@pytest.mark.parametrize("kind", ["cov", "cor"])
@pytest.mark.parametrize("r", [1, 2])
def test_one_shared_resampling_index_and_explicit_initial_values(monkeypatch, kind, r):
    z = fixture(r)
    z.fit.call_args.update(objective_type=kind, init_method=None, init_val=z.fit.v)
    captured = {}

    def capture(x, init=None, **kwargs):
        captured.update(x=x, init=init, kwargs=kwargs)
        return z.fit

    monkeypatch.setattr(bt, "mcca_cov", capture)
    monkeypatch.setattr(bt, "mcca_cor", capture)
    indices = np.random.default_rng(411).integers(0, 40, size=40)
    bt.mcca_boot_single(z.x, "data", ["v"], z.fit.call_args, True, True,
                        rng=np.random.default_rng(411))
    assert captured["init"] is z.fit.v
    for i in range(3):
        equal(captured["x"][i], z.x[i][:, indices])
    # the options of the fit are passed on
    assert captured["kwargs"]["r"] == r and captured["kwargs"]["maxit"] == 40
    assert captured["kwargs"]["ortho"] == "weight"
    assert ("scope" in captured["kwargs"]) == (kind == "cov")


@pytest.mark.parametrize("method", ["svd", "random", "cca"])
def test_named_initializer_and_residual_index_schedule_stay_unchanged(monkeypatch, method):
    z = fixture(2)
    z.fit.call_args["init_method"] = method
    residual = []
    for a in z.x:
        a = a.copy()
        a[:2, :] = 0
        residual.append(a)
    fitted = [a - res for a, res in zip(z.x, residual)]
    captured = {}

    def capture(x, init=None, **kwargs):
        captured.update(x=x, init=init)
        return z.fit

    monkeypatch.setattr(bt, "mcca_cov", capture)
    indices = np.random.default_rng(915).integers(0, 40, size=40)
    xx = Bunch(fitted=fitted, resid=residual, dimx=[a.shape for a in z.x])
    bt.mcca_boot_single(xx, "residuals", ["v"], z.fit.call_args, True, True,
                        rng=np.random.default_rng(915))
    assert captured["init"] == method
    for i in range(3):
        equal(captured["x"][i], fitted[i] + residual[i][:, indices])


def test_common_tensor_sign_uses_amplitudes_across_datasets():
    z = fixture(2)
    for i in range(3):
        z.fit.v[i, 0] = [np.array([[10.0, 1.0, 1.0][i], 0.0, 0.0])]
    candidate = copy_fit(z.fit)
    for i in (1, 2):
        candidate.v[i, 0][0] = -candidate.v[i, 0][0]
    # The unweighted cosine signs average to -1/3, but the true inner
    # product in stacked weight space is 100 - 1 - 1 = 98 > 0.
    got = bt.align_signs(candidate, z.fit.v)
    same_weights(got.v, candidate.v)
    equal(got.block_score, candidate.block_score)
    equal(got.global_score, candidate.global_score)


def test_sign_alignment_also_applies_to_the_canonical_scores(monkeypatch):
    z = fixture(2)
    flipped = copy_fit(z.fit)
    for i in range(3):
        flipped.v[i, 0][0] = -flipped.v[i, 0][0]
    flipped.block_score[:, :, 0] = -flipped.block_score[:, :, 0]
    flipped.global_score[:, 0] = -flipped.global_score[:, 0]
    before = copy_fit(flipped)
    got = bt.align_signs(flipped, z.fit.v)
    same_weights(got.v, z.fit.v)
    equal(got.block_score, z.fit.block_score)
    equal(got.global_score, z.fit.global_score)
    # the fit given to the function is not modified
    same_weights(flipped.v, before.v)
    assert np.array_equal(flipped.block_score, before.block_score)
    assert np.array_equal(flipped.global_score, before.global_score)
    # The score statistics of a replicate are calculated after alignment.
    monkeypatch.setattr(bt, "mcca_cov", lambda *args, **kwargs: flipped)
    for unbiased in (True, False):
        expected = bt.calculate_score_cov(z.fit, ["cov", "cor"], unbiased, False)
        raw = bt.calculate_score_cov(flipped, ["cov", "cor"], unbiased, False)
        assert abs(raw.global_score_cov[1] + expected.global_score_cov[1]) < 1e-12
        assert abs(expected.global_score_cov[1]) > 1e-6
        for target in (["v", "score.cov", "score.cor"], ["score.cov", "score.cor"]):
            got = bt.mcca_boot_single(z.x, "data", target, z.fit.call_args,
                                      unbiased, True, z.fit.v,
                                      rng=np.random.default_rng(1))
            for name in expected:
                equal(got[name], expected[name])
            if "v" in target:
                same_weights(got.v, z.fit.v)
            else:
                assert "v" not in got


def test_datasets_not_linked_by_objective_weights_are_aligned_separately():
    # Two pairs of datasets: the sign of each pair is arbitrary.
    z = fixture(2, m=4)
    w = np.zeros((4, 4))
    w[0, 1] = w[1, 0] = w[2, 3] = w[3, 2] = 1
    z.fit.call_args["w"] = w
    flipped = copy_fit(z.fit)
    for i in (2, 3):
        flipped.v[i, 1][0] = -flipped.v[i, 1][0]
    flipped.block_score[:, 2:, 1] = -flipped.block_score[:, 2:, 1]
    flipped.global_score = flipped.block_score.mean(axis=1)
    got = bt.align_signs(flipped, z.fit.v)
    same_weights(got.v, z.fit.v)
    equal(got.block_score, z.fit.block_score)
    equal(got.global_score, z.fit.global_score)
    # Relative signs within a group of linked datasets are preserved.
    mixed = copy_fit(z.fit)
    mixed.v[2, 1][0] = -mixed.v[2, 1][0]
    mixed.v[3, 1][0] = 3 * mixed.v[3, 1][0]
    same_weights(bt.align_signs(mixed, z.fit.v).v, mixed.v)
    # With global constraints, all datasets change sign together.
    most = copy_fit(z.fit)
    for i in (1, 2, 3):
        most.v[i, 1][0] = -most.v[i, 1][0]
    aligned = bt.align_signs(most, z.fit.v)
    assert [aligned.v[i, 1][0][1] for i in range(4)] == [1, -1, 1, 1]
    most.call_args["scope"] = "global"
    aligned = bt.align_signs(most, z.fit.v)
    assert [aligned.v[i, 1][0][1] for i in range(4)] == [-1, 1, 1, 1]

    signal = np.arange(1.0, 13.0)
    other = np.array([2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11], dtype=float)
    x = [y.reshape(1, -1) for y in (signal, 2 * signal, other, 2 * other)]
    fit = tm.mcca_cov(x, w=w, scope="block", init="random", rng=14)
    reference = np.array([fit.v[i, 0][0][0] for i in range(4)])
    assert np.all(np.abs(reference) == 1)
    boot = bt.mcca_boot(x, fit, target=["v", "score.cov"], nboot=16, rng=55)
    draws = np.array([[draw.v[i, 0][0][0] for draw in boot.bootstrap] for i in range(4)])
    equal(draws, np.tile(reference[:, None], (1, 16)))
    intervals = bt.mcca_boot_ci(boot, type="percentile").v
    for i in range(4):
        equal(intervals[i, 0].percentile, np.full((1, 2), reference[i]))
    # Covariances between scores of linked datasets (entries [1, 0] and
    # [3, 2] of the lower triangle) keep the sign of the original fit.
    for draw in boot.bootstrap:
        assert np.all(draw.block_score_cov[[1, 8], 0] > 0)
    # Reordering the datasets does not change the result.
    perm = [2, 0, 3, 1]
    moved = copy_fit(fit)
    moved.v = fit.v[perm, :]
    moved.block_score = fit.block_score[:, perm, :]
    moved.call_args["w"] = w[np.ix_(perm, perm)]
    boot = bt.mcca_boot([x[i] for i in perm], moved, target="v", nboot=16, rng=55)
    draws = np.array([[draw.v[i, 0][0][0] for draw in boot.bootstrap] for i in range(4)])
    equal(draws, np.tile(reference[perm][:, None], (1, 16)))


def test_noise_covariance_removes_the_signal_shared_by_the_datasets():
    def noise(x, fit):
        return bt.calculate_noise_cov(x, fit, "cov", True, True).noise_cov

    def flat(mats):
        return np.concatenate([np.ravel(a) for a in mats])

    a4 = np.array([-1.0, 1.0, -1.0, 1.0])
    b4 = np.array([-1.0, -1.0, 1.0, 1.0])
    # Correlation-based fit: no noise for any scale of noiseless data.
    for s in (0.5, 1, 2, 4):
        x = [(s * a4).reshape(1, -1)] * 2
        assert np.max(np.abs(flat(noise(x, tm.mcca_cor(x, init="svd"))))) < 1e-12
    # Rescaling the data by s multiplies the noise covariance by s^2.
    rng = np.random.default_rng(1)
    x = [rng.standard_normal((3, 30)) for _ in range(2)]
    x[1] = x[1] + x[0]
    scaled = [3 * xi for xi in x]
    equal(flat(noise(scaled, tm.mcca_cor(scaled, init="svd"))),
          9 * flat(noise(x, tm.mcca_cor(x, init="svd"))), 1e-8)
    # Noise added to one dataset only.
    for s in (1, 2, 5):
        x = [b4.reshape(1, -1), (b4 + s * a4).reshape(1, -1)]
        equal(flat(noise(x, tm.mcca_cov(x, init="svd"))), [0, s**2 * 4 / 3])
    # Noiseless data whose scores are correlated across components.
    for s in (-0.5, 0, 0.5, 1):
        a = np.zeros((2, 2, 4))
        a[0, 0, :] = 3 * a4
        a[1, 1, :] = b4 + s * a4
        x = [a, a]
        fit = tm.mcca_cov(x, r=2, ortho="weight",
                          control={"ortho": {"method": "alldim"}})
        assert np.max(np.abs(flat(noise(x, fit)))) < 1e-10
    # A dataset with zero canonical weights has no signal and does not
    # enter the estimation of the factor covariance.
    z = fixture(1)
    two = copy_fit(z.fit)
    two.v = z.fit.v[:2, :]
    two.block_score = z.fit.block_score[:, :2, :]
    expected = noise(z.x[:2], two)
    z.fit.v[2, 0] = [np.zeros(3)]
    got = noise(z.x, z.fit)
    for i in range(2):
        equal(got[i], expected[i])
    equal(got[2], np.cov(z.x[2]))


def test_corrected_correlations_of_global_scores_can_be_unavailable():
    x = [np.array([[-2, -3, 1, 2, 1, 2], [-2, -3, 0, 0, 2, 2]], dtype=float),
         np.array([[3, 1, 1, 3, -2, 3], [2, -1, -1, 1, -3, 3]], dtype=float)]
    fit = tm.mcca_cov(x, r=2, ortho="weight", w=1 + np.eye(2))
    f = bt.calculate_score_cov
    # The corrected covariance matrix is indefinite for these data.
    assert np.linalg.det(f(fit, "cov", True).global_score_cov) < 0
    assert np.all(np.isnan(f(fit, "cor", True).global_score_cor))
    assert np.all(np.isnan(f(fit, ["cov", "cor"], True).global_score_cor))
    equal(f(fit, "cor", False, False).global_score_cor, [0.1733604], 1e-6)
    equal(f(fit, ["cov", "cor"], False, False).global_score_cor, [0.1733604], 1e-6)
    # one replicate on the indices drawn by R (set.seed(3))
    k = [scalar(c["id"]) for c in CASES].index("N nonpsd one replicate")
    boot, caught = _run(k)
    assert np.all(np.isnan(boot.original.global_score_cor))
    assert np.all(np.isnan(boot.bootstrap[0].global_score_cor))
    assert len(caught) == 1
    assert "original sample" in caught[0] and "1 of 1 bootstrap" in caught[0]
    # the same with the fit and the generator of Python
    with pytest.warns(UserWarning, match="not positive semidefinite for the original"):
        boot = bt.mcca_boot(x, fit, target="score.cor", nboot=3, rng=0)
    assert np.all(np.isnan(boot.original.global_score_cor))
    # no warning without the correction
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        boot = bt.mcca_boot(x, fit, target="score.cor", nboot=3, rng=0,
                            control={"unbiased_score_cov": False})
    equal(boot.original.global_score_cor, [0.1733604], 1e-6)
    # Admissible corrected covariance: direct normalization, and the same
    # result whether or not the covariance is requested.
    z = fixture(2)
    both = f(z.fit, ["cov", "cor"], True)
    equal(both.global_score_cor, cov2cor(both.global_score_cov))
    equal(f(z.fit, "cor", True).global_score_cor, both.global_score_cor)


def test_warning_on_corrected_correlations_only():
    # A constant global score: its correlations are undefined with or
    # without the correction. The warning on the corrected covariance matrix
    # is given only when the correction is applied.
    z = fixture(2)
    for i in range(3):
        z.fit.v[i, 1] = [np.zeros(3)]
    z.fit.block_score[:, :, 1] = 0
    z.fit.global_score[:, 1] = 0
    for unbiased in (True, False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            boot = bt.mcca_boot(z.x, z.fit, target="score.cor", nboot=2, rng=1,
                                control={"unbiased_score_cov": unbiased})
        messages = [str(w.message) for w in caught]
        assert np.all(np.isnan(boot.original.global_score_cor))
        assert np.all(np.isnan(boot.original.block_score_cor[:, 1]))
        assert np.all(np.isfinite(boot.original.block_score_cor[:, 0]))
        assert all(np.all(np.isfinite(rep.global_score_cor)) for rep in boot.bootstrap)
        psd = [msg for msg in messages if "positive semidefinite" in msg]
        zero = [msg for msg in messages if "standard deviation is zero" in msg]
        assert len(psd) + len(zero) == len(messages)
        if unbiased:
            assert len(psd) == 1 and "for the original sample." in psd[0]
            assert len(zero) == 1  # block scores of the second component
        else:
            assert len(psd) == 0
            assert len(zero) == 2  # block scores and global scores
        # the intervals of the undefined correlations are not available
        ci, warned = _capture(boot)
        assert len(warned) == 1
        assert "block_score_cor, global_score_cor" in warned[0]
        assert np.all(np.isnan(ci.global_score_cor.basic[0, 1, :]))
        assert np.array_equal(ci.global_score_cor.nvalid, [[2, 0], [0, 2]])
        assert "nvalid" not in ci.block_score_cor[0]
        assert np.array_equal(ci.block_score_cor[1].nvalid, 2 * np.eye(3, dtype=int))


def test_cov2cor_psd():
    s = np.array([[2.0, 0.6], [0.6, 1.0]])
    equal(bt.cov2cor_psd(s), cov2cor(s))
    assert np.all(np.isnan(bt.cov2cor_psd(np.array([[1.0, 2.0], [2.0, 1.0]]))))  # indefinite
    assert np.all(np.isnan(bt.cov2cor_psd(np.array([[1.0, 0.0], [0.0, 0.0]]))))  # zero variance
    assert np.all(np.isnan(bt.cov2cor_psd(np.array([[1.0, 0.0], [0.0, -1.0]]))))
    equal(bt.cov2cor_psd(np.array([[3.0]])), [[1.0]])
    # a negative eigenvalue within the tolerance is accepted
    s = np.array([[1.0, 1.0 + 1e-10], [1.0 + 1e-10, 1.0]])
    assert np.all(np.isfinite(bt.cov2cor_psd(s)))


def test_numeric_vectors_are_datasets_with_a_single_feature():
    a = np.array([-1.0, 1.0, -1.0, 1.0, 2.0, -2.0])
    b = np.array([-1.0, -1.0, 1.0, 1.0, 0.0, 0.0])
    for vec in ([a + 2 * b, np.vstack([2 * a + b, b])],
                [np.vstack([2 * a + b, b]), a + 2 * b]):
        mat = [y.reshape(1, -1) if y.ndim == 1 else y for y in vec]
        fv = tm.mcca_cov(vec, init="svd")
        fm = tm.mcca_cov(mat, init="svd")
        for resample in ("data", "residuals"):
            target = ["v", "score.cov", "noise.cov"]
            bv = bt.mcca_boot(vec, fv, target, resample=resample, nboot=3, rng=4)
            bm = bt.mcca_boot(mat, fm, target, resample=resample, nboot=3, rng=4)
            _assert_stats_close(bv.original, bm.original, 1e-12)
            for one, two in zip(bv.bootstrap, bm.bootstrap):
                _assert_stats_close(one, two, 1e-12)


def test_corrected_score_covariance_is_accurate_for_datasets_of_different_scales():
    a = np.array([-1.0, 1.0, -1.0, 1.0])
    b = np.array([-1.0, -1.0, 1.0, 1.0])
    for copies in (1, 2):
        y = np.vstack([3 * np.tile(a, copies), np.tile(b, copies)])
        n = y.shape[1]
        truth = np.diag([9.0, 1.0]) * n / (n - 1)
        for s in (1.0, 2.0**30, 2.0**54, 2.0**60):
            x = [s * y, y]
            fit = tm.mcca_cov(x, r=2, w=1 - np.eye(2), ortho="weight")
            got = bt.calculate_score_cov(fit, "cov", True).global_score_cov
            assert np.max(np.abs(got / s - truth)) < 1e-6
    # Three datasets: average over pairs of distinct datasets
    x = [s * np.vstack([3 * a, b]) for s in (2.0**62, 1.0, 1.0)]
    fit = tm.mcca_cov(x, r=2, ortho="weight")
    expected = np.zeros((2, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                expected += cov(fit.block_score[:, i, :], fit.block_score[:, j, :]) / 6
    equal(bt.calculate_score_cov(fit, "cov", True).global_score_cov, expected)


def test_pass_and_remove_preserve_their_error_handling_contracts(monkeypatch):
    z = fixture()
    for policy in ("pass", "remove"):
        count = [0]

        def fail_on_odd(*args, **kwargs):
            count[0] += 1
            if count[0] % 2 == 1:
                raise RuntimeError("deterministic bootstrap failure")
            return Bunch(v=z.fit.v)

        monkeypatch.setattr(bt, "mcca_boot_single", fail_on_odd)
        got = bt.mcca_boot(z.x, z.fit, "v", nboot=3,
                           control={".errorhandling": policy})
        assert count[0] == 3
        if policy == "pass":
            assert len(got.bootstrap) == 3
            assert isinstance(got.bootstrap[0], RuntimeError)
            assert isinstance(got.bootstrap[2], RuntimeError)
            same_weights(got.bootstrap[1].v, z.fit.v)
            # failed replicates are reported by the confidence intervals
            with pytest.raises(ValueError, match="replicate 0 failed: deterministic"):
                bt.mcca_boot_ci(got)
        else:
            assert len(got.bootstrap) == 1
            same_weights(got.bootstrap[0].v, z.fit.v)

    def fail(*args, **kwargs):
        raise RuntimeError("all fail")

    monkeypatch.setattr(bt, "mcca_boot_single", fail)
    got = bt.mcca_boot(z.x, z.fit, "v", nboot=2, control={"errorhandling": "remove"})
    assert len(got.bootstrap) == 0
    with pytest.raises(ValueError, match="At least one bootstrap replicate"):
        bt.mcca_boot_ci(got)
    # default: the first failure stops the bootstrap
    for control in (None, {}, {"errorhandling": "stop"}):
        with pytest.raises(RuntimeError, match="all fail"):
            bt.mcca_boot(z.x, z.fit, "v", nboot=2, control=control)


def test_invalid_counts_and_targets_are_rejected_before_resampling(monkeypatch):
    z = fixture()
    draws = [0]

    def count(*args, **kwargs):
        draws[0] += 1
        return Bunch(v=z.fit.v)

    monkeypatch.setattr(bt, "mcca_boot_single", count)
    for bad in (0, -1, 1.5, np.nan, np.inf, [], [1, 2], 1j, None, "3", True):
        with pytest.raises((TypeError, ValueError), match="'nboot' must be a positive integer"):
            bt.mcca_boot(z.x, z.fit, "v", nboot=bad)
    for bad in ("not-a-target", [], "", "score", ["v", "score.co"], ["v", 3], 3):
        with pytest.raises(ValueError, match="at least one valid bootstrap target"):
            bt.mcca_boot(z.x, z.fit, bad, nboot=1)
    with pytest.raises(ValueError, match="resample"):
        bt.mcca_boot(z.x, z.fit, "v", resample="rows", nboot=1)
    assert draws[0] == 0
    # a whole number is accepted whatever its type
    for good in (2, 2.0, np.int64(2), np.float64(2.0)):
        assert len(bt.mcca_boot(z.x, z.fit, "v", nboot=good).bootstrap) == 2
    assert draws[0] == 8


@pytest.mark.parametrize("r", [1, 2])
@pytest.mark.parametrize("initial", ["named", "explicit"])
def test_public_covariance_bootstrap_supports_both_resampling_modes(r, initial):
    z = fixture()
    fit = tm.mcca_cov(z.x, r=r, ortho="weight", init="svd", maxit=40)
    if initial == "explicit":
        fit = tm.mcca_cov(z.x, r=r, ortho="weight", init=fit.v, maxit=40)
        assert fit.call_args["init_val"] is not None
    for resample in ("data", "residuals"):
        boot = bt.mcca_boot(z.x, fit, resample=resample, nboot=2, rng=722,
                            control={"unbiased_score_cov": False,
                                     "unbiased_noise_cov": False})
        assert len(boot.bootstrap) == 2
        assert boot.bootstrap[0].v.shape == (3, r)
        assert list(boot.original.keys()) == list(boot.bootstrap[0].keys())
        assert list(boot.original.keys()) == [
            "v", "block_score_cov", "global_score_cov", "block_score_cor",
            "global_score_cor", "noise_cov", "noise_cor"]


# ---------------------------------------------------------------------------
# Tests of the R package: tests/bootstrap-ci.R
# ---------------------------------------------------------------------------

# The expected values below use interval definitions, explicit triangle
# loops, and ordinary outer products, independently of the package helpers.


def expected_ci(stat, draws, level=0.95):
    stat = np.asarray(stat, dtype=float).reshape(-1)
    draws = np.asarray(draws, dtype=float).reshape(stat.size, -1)
    nboot = draws.shape[1]
    average = draws.mean(axis=1)
    error = draws.std(axis=1, ddof=1) * np.sqrt((nboot - 1) / nboot)
    quantiles = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=1).T
    halfwidth = norm.ppf((1 + level) / 2) * error
    return dict(
        bias=average - stat, se=error,
        basic=np.column_stack([2 * stat - quantiles[:, 1], 2 * stat - quantiles[:, 0]]),
        normal=np.column_stack([stat - halfwidth, stat + halfwidth]),
        normal_debiased=np.column_stack([2 * stat - average - halfwidth,
                                         2 * stat - average + halfwidth]),
        percentile=quantiles,
    )


def triangle(values, size, diagonal=True, fixed_diagonal=1.0):
    answer = np.eye(size) * fixed_diagonal
    position = 0
    for column in range(size):
        for row in range(size):
            if row > column or (diagonal and row == column):
                answer[row, column] = answer[column, row] = values[position]
                position += 1
    return answer


def equal12(a, b, tol=1e-12):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.size == b.size
    assert np.allclose(a.reshape(-1), b.reshape(-1), rtol=tol, atol=tol)


def test_four_interval_definitions_and_separate_type_requests():
    draws = np.arange(1.0, 5.0).reshape(1, 4)
    expected = expected_ci(10, draws)
    together = bt.build_ci(draws, 10, 0.95, TYPES)
    assert list(together.keys()) == ["bias", "se", "percentile", "basic", "normal",
                                     "normal_debiased"]
    for name in expected:
        equal12(together[name], expected[name])
    for name, key in zip(TYPES, KEYS):
        separate = bt.build_ci(draws, 10, 0.95, [name])
        assert list(separate.keys()) == ["bias", "se", key]
        equal12(separate[key], expected[key])
    equal12(together.basic, [16.075, 18.925])
    equal12(together.bias, -7.5)
    equal12(together.se, np.sqrt(1.25))


def test_confidence_levels_below_one_half():
    draws = np.arange(1.0, 5.0).reshape(1, 4)
    widths = []
    for level in (0.1, 0.2, 0.5, 0.9, 0.95):
        actual = bt.build_ci(draws, 10, level, TYPES)
        expected = expected_ci(10, draws, level)
        for key in KEYS:
            equal12(actual[key], expected[key])
        widths.append(actual.percentile[0, 1] - actual.percentile[0, 0])
    assert np.all(np.diff(widths) > 0)


def test_large_offsets_and_constant_bootstrap_statistics():
    offsets = np.array([-2, -1, 0, 1, 2, -2, -1, 0, 1, 2, -1, 1], dtype=float)
    actual = bt.build_ci((1e8 + offsets).reshape(1, -1), 1e8, 0.95, TYPES)
    equal12(actual.se, np.sqrt(22 / 12))
    equal12(actual.normal[0, :] - 1e8, norm.ppf([0.025, 0.975]) * np.sqrt(22 / 12), 1e-8)
    constant = bt.build_ci(np.full((2, 4), 7.0), [7, 7], 0.95, TYPES)
    equal12(constant.se, [0, 0])
    for key in KEYS:
        assert np.array_equal(constant[key], np.full((2, 2), 7.0))


def test_one_dimensional_array_estimates():
    draws = np.outer(np.arange(1.0, 7.0), [0.7, 0.9, 1.1, 1.3])
    actual = bt.build_ci(draws, np.arange(1.0, 7.0), 0.95, TYPES)
    expected = expected_ci(np.arange(1.0, 7.0), draws)
    for name in expected:
        equal12(actual[name], expected[name])
    # statistics without replicate or with missing values are rejected
    for bad in (np.zeros((6, 0)), np.zeros((5, 4)), np.full((6, 4), np.nan)):
        with pytest.raises(ValueError, match="must be finite, with matching dimensions"):
            bt.build_ci(bad, np.arange(1.0, 7.0), 0.95, TYPES)
    with pytest.raises(ValueError, match="must be finite"):
        bt.build_ci(draws, np.full(6, np.inf), 0.95, TYPES)
    # no statistic
    empty = bt.build_ci(np.zeros((0, 4)), [], 0.95, TYPES)
    assert empty.bias.shape == empty.se.shape == (0,)
    assert all(empty[key].shape == (0, 2) for key in KEYS)


def test_partial_type_names_and_a_single_deterministic_replicate():
    obj = Bunch(original=Bunch(noise_cov=[np.array([10.0])]),
                bootstrap=[Bunch(noise_cov=[np.array([7.0])])])
    actual = bt.mcca_boot_ci(obj, type=["bas", "normal", "normal-deb", "perc"]).noise_cov[0]
    assert all(key in actual for key in KEYS)
    equal12(actual.bias, -3)
    equal12(actual.se, 0)
    equal12(actual.basic, [13, 13])
    equal12(actual.percentile, [7, 7])
    equal12(actual.normal, [10, 10])
    equal12(actual.normal_debiased, [13, 13])
    assert actual.bias.shape == (1, 1) and actual.basic.shape == (1, 1, 2)


@pytest.mark.parametrize("size", range(1, 9))
@pytest.mark.parametrize("columns", [1, 2])
def test_covariance_and_correlation_matrix_reconstruction(size, columns):
    shape = (size, size) if columns == 1 else (size, size, columns)
    draws = np.arange(1.0, size * (size + 1) // 2 * columns + 1).reshape(
        (-1, columns), order="F")
    actual = bt.vec2cov(draws)
    assert actual.shape == shape
    for column in range(columns):
        expected = triangle(draws[:, column], size)
        part = actual if columns == 1 else actual[:, :, column]
        equal12(part, expected)
        equal12(part, part.T)
    draws = (np.arange(1.0, size * (size - 1) // 2 * columns + 1) / 100).reshape(
        (-1, columns), order="F")
    actual = bt.vec2cor(draws)
    assert actual.shape == shape
    for column in range(columns):
        expected = triangle(draws[:, column], size, False)
        part = actual if columns == 1 else actual[:, :, column]
        equal12(part, expected)
        equal12(part, part.T)
    if columns == 1:  # a vector is one packed matrix
        assert np.array_equal(bt.vec2cor(draws[:, 0]), bt.vec2cor(draws))
    with pytest.raises(ValueError, match="packed"):
        bt.vec2cov(np.zeros(size * (size + 1) // 2 + 1))


@pytest.mark.parametrize("components", [1, 2])
def test_vector_and_tensor_weight_intervals(components):
    weights = np.empty((3, components), dtype=object)
    for c in range(components):
        weights[0, c] = [np.array([1.0, 2.0, 3.0]) * (c + 1)]
        weights[1, c] = [np.array([0.5, 1.0]) * (c + 1), np.array([0.2, 0.4, 0.6])]
        weights[2, c] = [np.array([0.1, 0.2]), np.array([0.3, 0.4]) * (c + 1),
                         np.array([0.5, 0.6])]
    replicas = []
    for delta in (-0.3, -0.1, 0.1, 0.3):
        current = np.empty((3, components), dtype=object)
        for c in range(components):
            for block in range(3):
                current[block, c] = [vk.copy() for vk in weights[block, c]]
                current[block, c][0] = current[block, c][0] + delta
        replicas.append(Bunch(v=current))
    actual = bt.mcca_boot_ci(Bunch(original=Bunch(v=weights), bootstrap=replicas))
    assert actual.v.shape == (3, components)
    for c in range(components):
        for block in range(3):
            # ordinary outer products: entry [i, j, k] = v1[i] v2[j] v3[k]
            stat = expand(weights[block, c])
            draws = np.stack([expand(rep.v[block, c]) for rep in replicas], axis=-1)
            expected = expected_ci(stat.reshape(-1), draws.reshape(stat.size, -1))
            result = actual.v[block, c]
            for key in KEYS:
                assert result[key].shape == stat.shape + (2,)
                equal12(result[key], expected[key].reshape(stat.shape + (2,)))
            # as in R, the bias and the standard error are vectors: the
            # vectorized tensor in column-major order
            assert result.bias.shape == result.se.shape == (stat.size,)
            equal12(result.bias.reshape(stat.shape, order="F"),
                    expected["bias"].reshape(stat.shape))
            equal12(result.se.reshape(stat.shape, order="F"),
                    expected["se"].reshape(stat.shape))


@pytest.mark.parametrize("components", [1, 2])
def test_score_and_noise_matrix_intervals(components):
    c = components
    original = Bunch(
        block_score_cov=np.arange(1.0, 10 * c + 1).reshape((10, c), order="F"),
        global_score_cov=np.arange(1.0, c * (c + 1) // 2 + 1),
        block_score_cor=(np.arange(1.0, 6 * c + 1) / 100).reshape((6, c), order="F"),
        global_score_cor=np.arange(1.0, c * (c - 1) // 2 + 1) / 100,
        noise_cov=[np.array([3.0]), np.arange(1.0, 11.0)],
        noise_cor=[np.zeros(0), np.arange(1.0, 7.0) / 100],
    )
    replicas = []
    for delta in (-0.03, -0.01, 0.01, 0.03):
        replicas.append(Bunch({
            name: [x + delta for x in target] if isinstance(target, list) else target + delta
            for name, target in original.items()}))
    actual = bt.mcca_boot_ci(Bunch(original=original, bootstrap=replicas))
    assert set(actual.keys()) == set(original.keys())

    def check_matrix(target, vectors, dimension, correlation):
        if len(target):
            expected = expected_ci(target, np.column_stack(vectors))
        else:
            expected = dict(bias=np.zeros(0), se=np.zeros(0))
            for key in KEYS:
                expected[key] = np.zeros((0, 2))
        answer = {}
        for name, values in expected.items():
            values = values.reshape(len(target), 1 if values.ndim == 1 else 2)
            diagonal = 0.0 if correlation and name in ("bias", "se") else 1.0
            matrices = [triangle(values[:, column], dimension, not correlation, diagonal)
                        for column in range(values.shape[1])]
            answer[name] = matrices[0] if len(matrices) == 1 else np.stack(matrices, axis=2)
        return answer

    def same(result, expected):
        assert "nvalid" not in result
        for name in expected:
            assert result[name].shape == expected[name].shape
            equal12(result[name], expected[name])

    for kind in ("cov", "cor"):
        block_name, global_name = f"block_score_{kind}", f"global_score_{kind}"
        noise_name = f"noise_{kind}"
        for l in range(c):
            same(actual[block_name][l],
                 check_matrix(original[block_name][:, l],
                              [x[block_name][:, l] for x in replicas], 4, kind == "cor"))
        same(actual[global_name],
             check_matrix(original[global_name], [x[global_name] for x in replicas],
                          c, kind == "cor"))
        for block in range(2):
            same(actual[noise_name][block],
                 check_matrix(original[noise_name][block],
                              [x[noise_name][block] for x in replicas],
                              (1, 4)[block], kind == "cor"))


def _capture(obj, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = bt.mcca_boot_ci(obj, **kwargs)
    return value, [str(w.message) for w in caught]


def test_correlations_undefined_in_the_original_sample_or_in_some_replicates():
    original = Bunch(block_score_cor=np.full((1, 3), 0.5),
                     global_score_cor=np.array([0.1, 0.2, 0.3]))
    replicas = [Bunch(block_score_cor=original.block_score_cor,
                      global_score_cor=original.global_score_cor + delta)
                for delta in (-0.03, -0.01, 0.01, 0.03, np.nan)]
    # Intervals use the replicates where the correlations are defined.
    actual, warned = _capture(Bunch(original=original, bootstrap=replicas))
    value = actual.global_score_cor
    expected = expected_ci(original.global_score_cor,
                           np.column_stack([x.global_score_cor for x in replicas[:4]]))
    assert len(warned) == 1
    assert "global_score_cor" in warned[0] and "block_score_cor" not in warned[0]
    assert np.array_equal(value.nvalid, triangle([4, 4, 4], 3, False, 5))
    assert value.nvalid.dtype.kind == "i"
    assert "nvalid" not in actual.block_score_cor[0]
    for key in KEYS:
        for bound in range(2):
            equal12(value[key][:, :, bound], triangle(expected[key][:, bound], 3, False))
    equal12(value.bias, triangle(expected["bias"], 3, False, 0))
    equal12(value.se, triangle(expected["se"], 3, False, 0))
    # No interval without an original estimate or a valid replicate.
    missing = Bunch(original)
    missing.global_score_cor = np.full(3, np.nan)
    for obj in (Bunch(original=missing, bootstrap=replicas),
                Bunch(original=original, bootstrap=replicas[4:])):
        actual, warned = _capture(obj)
        value = actual.global_score_cor
        off = ~np.eye(3, dtype=bool)
        assert len(warned) == 1
        assert np.all(value.nvalid[off] == 0)
        assert np.array_equal(np.diag(value.nvalid), np.full(3, len(obj.bootstrap)))
        for key in KEYS:
            assert value[key].shape == (3, 3, 2)
            assert np.all(np.isnan(value[key][off]))
            assert np.all(value[key][~off] == 1)
        assert np.all(np.isnan(value.bias[off])) and np.all(np.diag(value.bias) == 0)
    # Each correlation has its own number of valid replicates, and the
    # other correlations and targets are not affected.
    v = np.empty((1, 1), dtype=object)
    v[0, 0] = [np.array([1.0, 2.0])]
    noise = Bunch(v=v, noise_cor=[np.array([0.1, 0.2, 0.3]), np.zeros(0)])
    replicas = []
    for b in range(1, 7):
        vb = np.empty((1, 1), dtype=object)
        vb[0, 0] = [v[0, 0][0] + b / 10]
        cor = noise.noise_cor[0] + (b - 3) / 100
        if b <= 2:
            cor[1] = np.nan
        replicas.append(Bunch(v=vb, noise_cor=[cor, np.zeros(0)]))
    actual, warned = _capture(Bunch(original=noise, bootstrap=replicas))
    value = actual.noise_cor[0]
    draws = np.column_stack([x.noise_cor[0] for x in replicas])
    whole = expected_ci([0.1, 0.3], draws[[0, 2], :])
    part = expected_ci([0.2], draws[1:2, 2:])
    assert len(warned) == 1 and "noise_cor" in warned[0]
    assert np.array_equal(value.nvalid, triangle([6, 4, 6], 3, False, 6))
    assert "nvalid" not in actual.noise_cor[1]
    assert all(np.all(np.isfinite(val)) for val in actual.v[0, 0].values())
    for key in KEYS:
        for bound in range(2):
            equal12(value[key][[1, 2], [0, 1], bound], whole[key][:, bound])
            equal12(value[key][2, 0, bound], part[key][:, bound])
    equal12(value.se[[1, 2], [0, 1]], whole["se"])
    equal12(value.se[2, 0], part["se"])
    # Infinite values are still rejected.
    bad = Bunch(original=original, bootstrap=[Bunch(original), Bunch(original)])
    bad.bootstrap[1].global_score_cor = np.array([np.inf, 0.2, 0.3])
    with pytest.raises(ValueError, match="[Rr]eplicate 1"):
        bt.mcca_boot_ci(bad)


def test_failed_and_malformed_bootstrap_replicates_are_identified():
    def valid():
        return Bunch(original=Bunch(noise_cov=[np.array([1.0, 0.0, 1.0])]),
                     bootstrap=[Bunch(noise_cov=[np.array([1.0, 0.0, 1.0])])
                                for _ in range(2)])

    def expect_error(obj, pattern, **kwargs):
        with pytest.raises(ValueError, match=pattern):
            bt.mcca_boot_ci(obj, **kwargs)

    bt.mcca_boot_ci(valid())
    # replicates are numbered from 0
    bad = valid()
    bad.bootstrap[1] = RuntimeError("refit failed")
    expect_error(bad, "[Rr]eplicate 1 failed: refit failed")
    bad = valid()
    bad.bootstrap[1] = Bunch()
    expect_error(bad, "[Rr]eplicate 1 has a missing or incompatible 'noise_cov'")
    bad = valid()
    bad.bootstrap[1] = None
    expect_error(bad, "[Rr]eplicate 1")
    bad = valid()
    bad.bootstrap[1].noise_cov[0] = np.array([1.0, 2.0])
    expect_error(bad, "[Rr]eplicate 1 has a missing or incompatible")
    bad = valid()
    bad.bootstrap[1].noise_cov = [np.array([1.0, 0.0, 1.0])] * 2
    expect_error(bad, "[Rr]eplicate 1 has a missing or incompatible")
    bad = valid()
    bad.bootstrap[1].noise_cov[0][0] = np.inf
    expect_error(bad, "[Rr]eplicate 1 has non-finite or non-real")
    bad = valid()
    bad.bootstrap[1].noise_cov[0][0] = np.nan  # only correlations can be undefined
    expect_error(bad, "[Rr]eplicate 1 has non-finite or non-real")
    bad = valid()
    bad.bootstrap[1].noise_cov[0] = np.array([1 + 1j, 0, 1])
    expect_error(bad, "[Rr]eplicate 1")
    bad = valid()
    bad.original.noise_cov[0] = np.array([1 + 1j, 0, 1])
    expect_error(bad, "Original")
    bad = valid()
    bad.original.noise_cov[0][0] = np.inf
    expect_error(bad, "Original 'noise_cov' statistics must be finite")
    bad = valid()
    bad.bootstrap = []
    expect_error(bad, "replicate")
    for level in (np.nan, np.inf, 0, 1, [0.9, 0.95], 1 + 1j, None, "0.9", True, -0.5, 1.5):
        expect_error(valid(), "level", level=level)
    expect_error(valid(), "type", type=["normal", "unknown"])
    for type in ([], None, 3, ["normal", 3], "n", "", "norm"):
        expect_error(valid(), "type", type=type)


# ---------------------------------------------------------------------------
# Options and behaviour specific to the Python functions
# ---------------------------------------------------------------------------

XA, FIT_A = _fit("A.block.score")
# In small samples the corrected noise variance of a variable can be
# negative: its correlations are then NaN, with a warning.
noise_warning = pytest.mark.filterwarnings(
    "ignore:The covariance matrix has non-positive:RuntimeWarning")


def _same_boot(one, two, tol=0.0):
    assert len(one.bootstrap) == len(two.bootstrap)
    _assert_stats_close(one.original, two.original, tol)
    for a, b in zip(one.bootstrap, two.bootstrap):
        _assert_stats_close(a, b, tol)


def test_interval_types_and_names():
    boot = bt.mcca_boot(XA, FIT_A, target=["v", "score.cov"], nboot=5, rng=1)
    default = bt.mcca_boot_ci(boot)
    assert list(default.keys()) == ["v", "global_score_cov", "block_score_cov"]  # order of R
    assert list(default.v[0, 0].keys()) == ["bias", "se", "percentile", "basic", "normal",
                                            "normal_debiased"]
    # underscore, prefixes, repeated names and a single string
    for type, keys in (("normal_debiased", ["normal_debiased"]),
                       ("normal-d", ["normal_debiased"]),
                       ("normal", ["normal"]),
                       (["p", "b", "p"], ["percentile", "basic"]),
                       (("percentile",), ["percentile"])):
        ci = bt.mcca_boot_ci(boot, type=type)
        assert list(ci.global_score_cov.keys()) == ["bias", "se"] + keys
        for key in keys:
            assert np.array_equal(ci.v[2, 1][key], default.v[2, 1][key])
    # shapes: canonical tensors and symmetric matrices, bounds on the last axis
    assert default.v[2, 0].bias.shape == (12,)  # a vector, as in R
    assert default.v[2, 0].basic.shape == (2, 3, 2, 2)
    assert len(default.block_score_cov) == 2
    assert default.block_score_cov[0].se.shape == (3, 3)
    assert default.block_score_cov[0].normal.shape == (3, 3, 2)
    assert default.global_score_cov.percentile.shape == (2, 2, 2)
    for key in KEYS:
        assert np.all(default.v[2, 0][key][..., 0] <= default.v[2, 0][key][..., 1])
        sym = default.global_score_cov[key]
        assert np.array_equal(sym, sym.transpose(1, 0, 2))
    # wider intervals for a higher level
    narrow = bt.mcca_boot_ci(boot, level=0.5)
    for key in KEYS:
        assert np.all(np.diff(default.v[0, 0][key], axis=-1)
                      >= np.diff(narrow.v[0, 0][key], axis=-1))
    # the bias and the standard error follow their definitions
    draws = np.stack([expand(rep.v[2, 1]) for rep in boot.bootstrap], axis=-1)
    shape = draws.shape[:-1]
    assert np.allclose(default.v[2, 1].bias.reshape(shape, order="F"),
                       draws.mean(axis=-1) - expand(FIT_A.v[2, 1]))
    assert np.allclose(default.v[2, 1].se.reshape(shape, order="F"), draws.std(axis=-1))
    assert np.allclose(default.v[2, 1].percentile[..., 1],
                       np.quantile(draws, 0.975, axis=-1))


@noise_warning
def test_target_names():
    full = bt.mcca_boot(XA, FIT_A, nboot=2, rng=3)
    assert list(full.original.keys()) == [
        "v", "block_score_cov", "global_score_cov", "block_score_cor",
        "global_score_cor", "noise_cov", "noise_cor"]
    assert full.original.v is FIT_A.v
    # the order and the spelling of the targets do not matter
    for target, keys in (
            (["noise_cor", "score_cov", "v"],
             ["v", "block_score_cov", "global_score_cov", "noise_cor"]),
            (("score.cor", "score.cor"), ["block_score_cor", "global_score_cor"]),
            ("noise.cov", ["noise_cov"]),
            (None, list(full.original.keys()))):
        boot = bt.mcca_boot(XA, FIT_A, target=target, nboot=2, rng=3)
        assert list(boot.original.keys()) == keys
        for rep, ref in zip(boot.bootstrap, full.bootstrap):
            assert list(rep.keys()) == keys
            _assert_stats_close(rep, Bunch({key: ref[key] for key in keys}), 1e-12)
    # sizes of the packed matrices: 3 datasets with 4, 6 and 12 variables,
    # 2 components
    rep = full.bootstrap[0]
    assert rep.v.shape == (3, 2)
    assert rep.block_score_cov.shape == (6, 2) and rep.block_score_cor.shape == (3, 2)
    assert rep.global_score_cov.shape == (3,) and rep.global_score_cor.shape == (1,)
    assert [z.shape for z in rep.noise_cov] == [(10,), (21,), (78,)]
    assert [z.shape for z in rep.noise_cor] == [(6,), (15,), (66,)]


def test_control_names():
    kwargs = dict(target=["score.cor", "noise.cov"], nboot=2, rng=5)
    dotted = bt.mcca_boot(XA, FIT_A, control={"unbiased.score.cov": False,
                                              "unbiased.noise.cov": False}, **kwargs)
    under = bt.mcca_boot(XA, FIT_A, control={"unbiased_score_cov": False,
                                             "unbiased_noise_cov": False}, **kwargs)
    default = bt.mcca_boot(XA, FIT_A, **kwargs)
    explicit = bt.mcca_boot(XA, FIT_A, control={"unbiased_score_cov": True,
                                                "unbiased_noise_cov": True}, **kwargs)
    _same_boot(dotted, under)
    _same_boot(default, explicit)
    assert not np.allclose(default.original.noise_cov[2], under.original.noise_cov[2])
    assert not np.allclose(default.original.global_score_cor, under.original.global_score_cor)
    # the uncorrected estimates are those of the scores and of the residuals
    equal(under.original.global_score_cor,
          [np.corrcoef(FIT_A.global_score, rowvar=False)[1, 0]])
    resid = bt.calculate_residuals(XA, FIT_A, True)
    equal(under.original.noise_cov[2], lower(np.cov(resid[2])))
    with pytest.raises(ValueError, match="errorhandling"):
        bt.mcca_boot(XA, FIT_A, control={"errorhandling": "ignore"}, **kwargs)
    with pytest.raises(TypeError, match="control"):
        bt.mcca_boot(XA, FIT_A, control="stop", **kwargs)


@noise_warning
def test_same_seed_gives_the_same_result():
    kwargs = dict(target=["v", "score.cov", "noise.cor"], nboot=4)
    one = bt.mcca_boot(XA, FIT_A, rng=7, **kwargs)
    two = bt.mcca_boot(XA, FIT_A, rng=7, **kwargs)
    gen = bt.mcca_boot(XA, FIT_A, rng=np.random.default_rng(7), **kwargs)
    other = bt.mcca_boot(XA, FIT_A, rng=8, **kwargs)
    _same_boot(one, two)
    _same_boot(one, gen)
    assert not np.allclose(one.bootstrap[0].block_score_cov, other.bootstrap[0].block_score_cov)
    # the replicates differ from each other and the fit is not resampled
    assert not np.allclose(one.bootstrap[0].block_score_cov, one.bootstrap[1].block_score_cov)
    equal(one.original.block_score_cov[:, 0],
          lower(np.cov(FIT_A.block_score[:, :, 0], rowvar=False)))
    # without a seed the replicates are drawn afresh
    free = bt.mcca_boot(XA, FIT_A, **kwargs)
    assert not np.allclose(one.bootstrap[0].block_score_cov, free.bootstrap[0].block_score_cov)


def test_replicates_use_the_indices_of_their_own_generator():
    # replicate b resamples the individuals drawn by child b of the generator
    nboot, n = 3, XA[0].shape[-1]
    boot = bt.mcca_boot(XA, FIT_A, target=["v", "score.cov"], nboot=nboot, rng=21)
    children = np.random.default_rng(21).spawn(nboot)
    for b in range(nboot):
        idx = children[b].integers(0, n, size=n)
        refit = tm.mcca_cov([xi[..., idx] for xi in XA], r=2)
        refit = bt.align_signs(refit, FIT_A.v)
        _assert_weights_close(boot.bootstrap[b].v, refit.v, 1e-12)
        equal(boot.bootstrap[b].block_score_cov[:, 1],
              lower(np.cov(refit.block_score[:, :, 1], rowvar=False)))


@noise_warning
@pytest.mark.parametrize("init", ["cca", "random"])
def test_result_does_not_depend_on_n_jobs(init):
    pytest.importorskip("joblib")
    fit = tm.mcca_cov(XA, r=2, init=init, rng=3)
    for resample in ("data", "residuals"):
        kwargs = dict(resample=resample, nboot=5, rng=11)
        one = bt.mcca_boot(XA, fit, **kwargs)
        for n_jobs in (1, 2):
            _same_boot(one, bt.mcca_boot(XA, fit, n_jobs=n_jobs, **kwargs), 1e-12)


def test_error_handling_in_parallel():
    pytest.importorskip("joblib")
    broken = copy_fit(FIT_A)
    broken.call_args["optim"] = "unknown"  # every refit fails
    for n_jobs in (None, 2):
        kwargs = dict(target="v", nboot=3, rng=1, n_jobs=n_jobs)
        with pytest.raises(ValueError, match="optim"):
            bt.mcca_boot(XA, broken, **kwargs)
        passed = bt.mcca_boot(XA, broken, control={"errorhandling": "pass"}, **kwargs)
        assert len(passed.bootstrap) == 3
        assert all(isinstance(obj, ValueError) for obj in passed.bootstrap)
        removed = bt.mcca_boot(XA, broken, control={"errorhandling": "remove"}, **kwargs)
        assert removed.bootstrap == []
        assert removed.original.v is broken.v


def test_joblib_is_required_only_for_parallel_execution(monkeypatch):
    monkeypatch.setitem(sys.modules, "joblib", None)  # as if it were not installed
    with pytest.raises(ImportError, match="joblib"):
        bt.mcca_boot(XA, FIT_A, target="v", nboot=2, n_jobs=2, rng=1)
    for n_jobs in (None, 1):
        assert len(bt.mcca_boot(XA, FIT_A, target="v", nboot=2, n_jobs=n_jobs,
                                rng=1).bootstrap) == 2


def test_incomplete_refit_is_an_error(monkeypatch):
    short = tm.mcca_cov(XA, r=1)
    monkeypatch.setattr(bt, "mcca_cov", lambda *args, **kwargs: short)
    with pytest.raises(ValueError, match="did not return all requested components"):
        bt.mcca_boot(XA, FIT_A, target="v", nboot=1, rng=1)


@noise_warning
@pytest.mark.parametrize("name", ["A.block.weight", "B.global.score", "G2.cor.weight"])
def test_inputs_are_not_modified(name):
    x, fit = _fit(name)
    x0 = [xi.copy() for xi in x]
    before = copy_fit(fit)
    for resample in ("data", "residuals"):
        boot = bt.mcca_boot(x, fit, resample=resample, nboot=3, rng=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bt.mcca_boot_ci(boot)
    for xi, yi in zip(x, x0):
        assert np.array_equal(xi, yi)
    same_weights(fit.v, before.v)
    assert np.array_equal(fit.block_score, before.block_score)
    assert np.array_equal(fit.global_score, before.global_score)
    # the weights of the replicates are aligned with those of the fit
    for rep in boot.bootstrap:
        for l in range(fit.v.shape[1]):
            assert sum(float(np.sum(expand(rep.v[i, l]) * expand(fit.v[i, l])))
                       for i in range(fit.v.shape[0])) >= 0


def test_residual_bootstrap_keeps_the_fitted_values(monkeypatch):
    x, fit = _fit("A.block.weight")
    resid = bt.calculate_residuals(x, fit, True)
    captured = []
    refit = tm.mcca_cov

    def capture(xstar, **kwargs):
        captured.append(xstar)
        return refit(xstar, **kwargs)

    monkeypatch.setattr(bt, "mcca_cov", capture)
    bt.mcca_boot(x, fit, target="v", resample="residuals", nboot=2, rng=4)
    children = np.random.default_rng(4).spawn(2)
    for b in range(2):
        idx = children[b].integers(0, 40, size=40)
        for i in range(3):
            assert captured[b][i].shape == x[i].shape
            unfolded = x[i].reshape((-1, 40), order="F")
            expected = (unfolded - resid[i]) + resid[i][:, idx]
            equal(captured[b][i].reshape((-1, 40), order="F"), expected, 1e-13)
