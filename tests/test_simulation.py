"""Simulation functions: comparison with R on the same random draws, port of
the R tests (tests/simulation.R of the R package) and checks without R.

The comparisons with R replay the random draws recorded by
``tests/reference/make_reference_simulation.R``. The results of the two
packages must agree within the relative tolerance ``TOL`` (1e-10), except for
the cases listed in ``LOOSE``.
"""

import warnings

import numpy as np
import pytest

import tensormcca as tm
from helpers import ReplayRNG, arr, load, scalar, tensor_distance, vmat
from tensormcca import simulation
from tensormcca.constraints import set_ortho_mode
from tensormcca.simulation import (
    simulate_factor_model_cor,
    simulate_factor_model_cov,
    simulate_v,
)

REF = load("simulation")
CASES = REF["cases"]
TOL = 1e-10

# simulate.factor.model.cor calculates the symmetric square root of 'x.cov'
# without setting to zero the eigenvalues that are zero up to rounding
# errors: for a matrix that is not of full rank the square roots of these
# eigenvalues (about 1e-8) are rounding errors, in R as in Python. The case
# agrees within TOL when Python uses the eigenvalues calculated by R.
LOOSE = {"cor: x.cov rank deficient": 1e-6}

# Cases where the R function stops because of a defect and the Python
# function returns a result (see the tests of these cases below).
R_DEFECTS = ("cov: error p vector", "cor: R error one individual r 2")

# Invalid arguments that R does not check: it stops later, after random
# draws, on an error of another kind. Python checks the argument first.
LATE_IN_R = ("cor: error score.var empty",)

FUNCTIONS = {
    "simulate.v": simulate_v,
    "simulate.factor.model.cov": simulate_factor_model_cov,
    "simulate.factor.model.cor": simulate_factor_model_cor,
}


def case_id(case):
    return scalar(case["id"])


def select(fn, error=False, warning=False, eigen=None):
    out = []
    for case in CASES:
        if scalar(case["fn"]) != fn or ("error" in case) != error:
            continue
        if ("warnings" in case) != warning or case_id(case) in R_DEFECTS:
            continue
        if eigen is not None and ("eigen" in case) != eigen:
            continue
        out.append(case)
    return out


CASE = {case_id(case): case for case in CASES}


# ------------------------------------------------- arguments written by R


def num(z):
    """Number written by jsonlite (special values are written as strings)."""
    if z is None or z in ("NA", "NaN"):
        return np.nan
    if z == "Inf":
        return np.inf
    if z == "-Inf":
        return -np.inf
    return float(z)


def integer_or_float(z):
    z = num(z)
    return int(z) if float(z).is_integer() else z


def dims(item):
    vals = [integer_or_float(z) for z in item]
    return vals[0] if len(vals) == 1 else tuple(vals)


def decode(a):
    """Argument of an R call as the corresponding Python argument."""
    kind = scalar(a["kind"])
    if kind == "null":
        return None
    if kind == "string":
        return scalar(a["value"])
    if kind == "logical":
        return bool(scalar(a["value"]))
    if kind == "list":
        return [decode(item) for item in a["items"]]
    if kind == "array":
        data = np.array([num(z) for z in a["data"]], dtype=float)
        return data.reshape([int(k) for k in a["dim"]], order="F")
    if kind == "scalar":
        return num(a["value"][0])
    if kind == "vector":
        return np.array([num(z) for z in a["data"]], dtype=float)
    if kind == "plist":  # list of dimensions
        return [dims(item) for item in a["items"]]
    if kind == "atomic":  # dimensions not in a list: a single dataset
        vals = [integer_or_float(z) for z in a["data"]]
        return vals[0] if len(vals) == 1 else np.array(vals)
    if kind == "modes":  # modes are numbered from 1 in R
        vals = [integer_or_float(z) - 1 for z in a["data"]]
        return vals[0] if len(vals) == 1 else vals
    raise ValueError(kind)


def arguments(case):
    kwargs = {name: decode(a) for name, a in case["args"].items()}
    for name in ("n", "r"):
        val = kwargs.get(name)
        if isinstance(val, float) and val.is_integer():
            kwargs[name] = int(val)
    return kwargs


# ------------------------------------------------------ comparison with R


def rel_diff(a, b):
    """Largest difference, relative to the largest entry of b if above 1."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b))))


def as_vmat(v):
    """Weights returned for r = 0 (list of rank-1 tensors) as an array."""
    if isinstance(v, list):
        out = np.empty((len(v), 1), dtype=object)
        for i in range(len(v)):
            out[i, 0] = v[i]
        return out
    return v


def weights_diff(v, case):
    """Difference between simulated weights and those of R.

    Also checks that the container has the form of the R object: an array of
    shape (m, r) if R returns a matrix of lists, a list otherwise.
    """
    ref = vmat(case["v"])
    if case.get("v_dim"):
        assert isinstance(v, np.ndarray) and v.dtype == object
        assert v.shape == tuple(int(k) for k in case["v_dim"]) == ref.shape
    else:
        assert isinstance(v, list) and len(v) == ref.shape[0] and ref.shape[1] == 1
        v = as_vmat(v)
    worst = 0.0
    for i in range(ref.shape[0]):
        for l in range(ref.shape[1]):
            assert isinstance(v[i, l], list) and len(v[i, l]) == len(ref[i, l])
            for a, b in zip(v[i, l], ref[i, l]):
                assert isinstance(a, np.ndarray) and a.ndim == 1
                worst = max(worst, rel_diff(a, b))
    return worst


def model_diff(out, case):
    """Difference between a simulated factor model and the one of R."""
    assert set(out.keys()) == {"x", "v", "score"}
    worst = 0.0
    if "v" in case:
        worst = weights_diff(out.v, case)
    else:
        assert out.v is None
    if "score" in case:
        worst = max(worst, rel_diff(out.score, arr(case["score"])))
    else:
        assert out.score is None
    assert isinstance(out.x, list) and len(out.x) == len(case["x"])
    for xi, ref in zip(out.x, case["x"]):
        if "nan" in ref:
            assert bool(scalar(ref["nan"])) and np.all(np.isnan(xi))
        else:
            worst = max(worst, rel_diff(xi, arr(ref)))
    return worst


class SignChoices:
    """Replacement of ``simulation._reflection_sign`` with chosen signs.

    The reflections whose pivot entry is zero up to rounding errors take the
    signs given in ``signs``, in the order in which they are calculated, then
    the positive sign of the Python function.
    """

    def __init__(self, signs=()):
        self.signs = tuple(signs)
        self.count = 0

    def __call__(self, pivot, norm):
        if abs(pivot) <= simulation._ZERO_PIVOT * norm:
            j = self.count
            self.count += 1
            return self.signs[j] if j < len(self.signs) else 1.0
        return 1.0 if pivot > 0 else -1.0


def replay(case, monkeypatch, discrepancy, kwargs=None, max_runs=4000):
    """Run a case on the random draws recorded in R and compare with R.

    ``discrepancy(out)`` measures the difference with the results of R. All
    the recorded draws must be consumed.

    Vectors orthogonal to previous vectors are columns of the orthogonal
    factor of a QR decomposition. When the previous vectors were themselves
    obtained in this way, a pivot entry of a Householder reflection can be
    zero up to rounding errors: R gives the reflection the sign of the
    rounding error, Python the positive sign. The vectors then differ (both
    satisfy the constraints). If the results differ from R, the case is run
    again with the other signs of these reflections: one choice of signs
    must reproduce the results of R.

    Returns the output, its discrepancy, the number of reflections with an
    undetermined sign and the signs that reproduce R.
    """
    kwargs = arguments(case) if kwargs is None else kwargs
    fn = FUNCTIONS[scalar(case["fn"])]
    state = {"runs": 0, "best": None}

    def run(signs):
        chooser = SignChoices(signs)
        monkeypatch.setattr(simulation, "_reflection_sign", chooser)
        rng = ReplayRNG(case["draws"])
        state["runs"] += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out = fn(**kwargs, rng=rng)
        except ValueError:
            if len(signs) == 0:
                raise
            return None  # these signs leave no vector for a later constraint
        assert rng.exhausted()
        res = (out, discrepancy(out), chooser.count, signs)
        if state["best"] is None or res[1] < state["best"][1]:
            state["best"] = res
        return res

    def explore(signs):
        res = run(signs)
        if res is None:
            return False
        if res[1] <= TOL:
            return True
        # change the sign of each later undetermined reflection in turn
        for j in range(len(signs), res[2]):
            if state["runs"] >= max_runs:
                return False
            if explore(signs + (1.0,) * (j - len(signs)) + (-1.0,)):
                return True
        return False

    explore(())
    return state["best"]


# QR decomposition


@pytest.mark.parametrize("case", REF["qr"], ids=lambda c: "x".join(map(str, c["x"]["dim"])))
def test_qr_matches_r(case):
    """The port of LINPACK's dqrdc2 gives the rank, the pivoting and the
    orthogonal factor of R's qr(), also for matrices of deficient rank."""
    x = arr(case["x"])
    qr = simulation._qr_linpack(x)
    assert qr.rank == int(scalar(case["rank"]))
    assert np.array_equal(qr.pivot, np.array(case["pivot"], dtype=int) - 1)
    assert rel_diff(simulation._qr_q(qr), arr(case["q"])) <= TOL
    q = simulation._qr_q(qr, complete=True)
    assert rel_diff(q, arr(case["q_complete"])) <= TOL
    assert np.allclose(q.T @ q, np.eye(x.shape[0]), atol=1e-12)


def test_qr_is_a_decomposition():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((6, 4))
    qr = simulation._qr_linpack(x)
    q = simulation._qr_q(qr)
    upper = np.triu(qr.qr[:4, :])
    assert qr.rank == 4 and np.allclose(q @ upper, x[:, qr.pivot], atol=1e-12)
    # complement of the space spanned by dependent columns
    y = np.column_stack([x[:, 0], 2 * x[:, 0], x[:, 1], x[:, 0] - x[:, 1]])
    qr = simulation._qr_linpack(y)
    q = simulation._qr_q(qr, complete=True)
    assert qr.rank == 2 and list(qr.pivot) == [0, 2, 1, 3]
    assert np.allclose(q[:, 2:].T @ y, 0, atol=1e-12)


# simulate_v


@pytest.mark.parametrize("case", select("simulate.v"), ids=case_id)
def test_simulate_v_matches_r(case, monkeypatch):
    out, err, _, _ = replay(case, monkeypatch, lambda v: weights_diff(v, case))
    assert err <= TOL


def test_simulate_v_reflections_with_undetermined_sign(monkeypatch):
    """With the signs of Python, the weights differ from R only in cases
    where a pivot entry is zero up to rounding errors, and one choice of the
    signs of these reflections reproduces R (see ``replay``). The reference
    cases include such cases and cases with pivoting in the decomposition."""
    count_cases, differ, pivoted = 0, 0, 0
    original = simulation._qr_linpack

    def spy(x, tol=1e-7):
        qr = original(x, tol)
        spy.pivoted |= not np.array_equal(qr.pivot, np.arange(qr.pivot.size))
        spy.deficient |= qr.rank < min(qr.qr.shape)
        return qr

    deficient = 0
    sign = simulation._reflection_sign
    assert [sign(0.3, 1.0), sign(-0.3, 1.0), sign(-0.3, -1.0)] == [1.0, -1.0, -1.0]
    assert [sign(0.0, 2.0), sign(1e-15, 2.0), sign(-1e-15, 2.0)] == [1.0, 1.0, 1.0]
    for case in select("simulate.v"):
        own = simulate_v(**arguments(case), rng=ReplayRNG(case["draws"]))
        spy.pivoted = spy.deficient = False
        monkeypatch.setattr(simulation, "_qr_linpack", spy)
        chooser = SignChoices()
        monkeypatch.setattr(simulation, "_reflection_sign", chooser)
        v = simulate_v(**arguments(case), rng=ReplayRNG(case["draws"]))
        monkeypatch.undo()
        # the function gives the positive sign to the undetermined reflections
        assert all(np.array_equal(a, b) for i in range(v.shape[0])
                   for l in range(v.shape[1]) for a, b in zip(v[i, l], own[i, l]))
        err = weights_diff(v, case)
        pivoted += spy.pivoted
        deficient += spy.deficient
        if chooser.count == 0:
            assert err <= TOL, case_id(case)
        else:
            count_cases += 1
            differ += err > TOL
    assert count_cases >= 5 and differ >= 1
    assert deficient >= 5 and pivoted >= 1


def check_error(case, words):
    """The Python function raises an error where the R function stops.

    The error has the key words of the R message, and it is raised after the
    same random draws as in R (errors about the type of an argument are
    raised before any draw).
    """
    message = scalar(case["error"])
    rng = ReplayRNG(case["draws"])
    with pytest.raises((ValueError, TypeError)) as err:
        FUNCTIONS[scalar(case["fn"])](**arguments(case), rng=rng)
    for phrase in words:
        if phrase in message:
            assert phrase in str(err.value)
    if isinstance(err.value, ValueError) and case_id(case) not in LATE_IN_R:
        assert rng.exhausted()


@pytest.mark.parametrize("case", select("simulate.v", error=True), ids=case_id)
def test_simulate_v_errors_match_r(case):
    check_error(case, ("Orthogonality constraints cannot be accommodated", "Invalid mode"))


def test_simulate_v_python_arguments():
    p = [4, (3, 4), (2, 3, 4)]
    v = simulate_v(p, 2, rng=5)
    assert v.shape == (3, 2) and v.dtype == object
    assert [len(vk) for vk in v[2, 1]] == [2, 3, 4]

    def same(a, b):
        return a.shape == b.shape and all(
            np.array_equal(x, y)
            for i in range(a.shape[0]) for l in range(a.shape[1])
            for x, y in zip(a[i, l], b[i, l])
        )

    # forms of p
    assert same(v, simulate_v([[4], [3, 4], np.array([2, 3, 4])], 2, rng=5))
    assert same(v, simulate_v((4, (3, 4), [2, 3, 4]), 2, rng=5))
    assert same(simulate_v(5, 2, rng=5), simulate_v([5], 2, rng=5))
    assert same(simulate_v(np.array([3, 4]), 2, rng=5), simulate_v([(3, 4)], 2, rng=5))
    # forms of scale
    v = simulate_v(p, 2, scale=2, rng=5)
    for scale in ([2, 2, 2], np.array([2.0, 2.0, 2.0]), (2, 2, 2), np.float64(2)):
        assert same(v, simulate_v(p, 2, scale=scale, rng=5))
    # forms of ortho
    v = simulate_v(p[1:], 3, ortho=1, rng=5)
    for ortho in ([1, 1], np.array([1, 1]), 1.0, np.int64(1), (1, 1)):
        assert same(v, simulate_v(p[1:], 3, ortho=ortho, rng=5))
    assert same(simulate_v(p, 2, ortho=None, rng=5), simulate_v(p, 2, rng=5))
    assert same(simulate_v(p, 2, ortho="max", rng=5), simulate_v(p, 2, ortho="maxdim", rng=5))
    # forms of rng
    assert same(simulate_v(p, 2, rng=5), simulate_v(p, 2, rng=np.random.default_rng(5)))
    assert not same(simulate_v(p, 2, rng=5), simulate_v(p, 2, rng=6))
    rng = np.random.default_rng(5)
    assert not same(simulate_v(p, 2, rng=rng), simulate_v(p, 2, rng=rng))
    assert simulate_v(p, 2).shape == (3, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(p=[], r=1),
        dict(p=[()], r=1),
        dict(p=[(3, 0)], r=1),
        dict(p=[(3, np.inf)], r=1),
        dict(p=["a"], r=1),
        dict(p=[3], r=np.nan),
        dict(p=[3], r=np.inf),
        dict(p=[3], r="a"),
        dict(p=[3], r=1, scale=np.nan),
        dict(p=[3], r=1, scale="a"),
        dict(p=[3], r=1, scale=[]),
        dict(p=[3], r=1, ortho=np.nan),
        dict(p=[3], r=1, ortho=[]),
        dict(p=[3], r=1, ortho=1),
        dict(p=[3], r=1, ortho=-1),
        dict(p=[3], r=1, ortho=["cyclical", "random"]),
        dict(p=np.array([3, 4]), r=1, scale=[1, 2]),
    ],
)
def test_simulate_v_invalid_arguments(kwargs):
    with pytest.raises((ValueError, TypeError)):
        simulate_v(**kwargs, rng=1)


OPTIONS = ["cyclical", "random", "alldim", "maxdim", "none", 0, [0, 1, 2]]


@pytest.mark.parametrize("ortho", OPTIONS, ids=str)
def test_weights_have_requested_norms_and_orthogonality(ortho):
    p = [5, (4, 5), (4, 5, 6)]
    r, scale, seed = 4, [1.0, 2.5, 0.5], 11
    v = simulate_v(p, r, scale=scale, ortho=ortho, rng=seed)
    assert v.shape == (3, r)
    # dimensions and norms: the vector of the first mode carries the scale
    for i in range(3):
        pi = (p[i],) if isinstance(p[i], int) else p[i]
        for l in range(r):
            assert [vk.shape for vk in v[i, l]] == [(pk,) for pk in pi]
            norms = [np.linalg.norm(vk) for vk in v[i, l]]
            assert np.allclose(norms, [scale[i]] + [1.0] * (len(pi) - 1), atol=1e-12)
    assert np.allclose(tm.tnsr_rk1_nrm(v), np.outer(scale, np.ones(r)), atol=1e-12)
    cp = tm.tnsr_rk1_cp(v)
    if ortho == "none":
        # without constraints the tensors are not orthogonal
        assert all(np.max(np.abs(cp[:, :, i] - np.diag(np.diag(cp[:, :, i])))) > 1e-3
                   for i in range(3))
        return
    # modes in which the tensors must be orthogonal
    x = [np.zeros(((p[i],) if isinstance(p[i], int) else p[i]) + (1,)) for i in range(3)]
    if isinstance(ortho, str):
        modes = set_ortho_mode(x, r, method=ortho, rng=np.random.default_rng(seed))
    else:
        modes = set_ortho_mode(x, r, cnstr=ortho)
    for i in range(3):
        for l1 in range(r):
            for l2 in range(l1 + 1, r):
                assert len(modes[i, l1, l2]) >= 1
                for k in modes[i, l1, l2]:
                    assert abs(v[i, l1][k] @ v[i, l2][k]) < 1e-12 * scale[i] ** 2
        # the tensors of a dataset are orthogonal
        assert np.allclose(cp[:, :, i], scale[i] ** 2 * np.eye(r), atol=1e-12)
    if ortho == "alldim":
        for i in range(3):
            for k in range(len(x[i].shape) - 1):
                vk = np.column_stack([v[i, l][k] for l in range(r)])
                gram = vk.T @ vk
                assert np.allclose(gram, np.diag(np.diag(gram)), atol=1e-12)


def test_weights_without_tensors_and_with_null_scale():
    p = [4, (3, 4)]
    for ortho in OPTIONS[:5] + [0]:
        v = simulate_v(p, 0, ortho=ortho, rng=1)
        assert v.shape == (2, 1)
        assert all(not np.any(vk) for i in range(2) for vk in v[i, 0])
        assert [vk.size for vk in v[1, 0]] == [3, 4]
    v = simulate_v(p, 3, scale=[0, 2], rng=1)
    assert all(not np.any(vk) for l in range(3) for vk in v[0, l])
    assert np.allclose(tm.tnsr_rk1_nrm(v)[1], 2)
    # a dataset with null scale uses no random draw
    w = simulate_v([(3, 4)], 3, scale=2, rng=1)
    assert all(np.array_equal(a, b) for l in range(3) for a, b in zip(v[1, l], w[0, l]))


def test_too_many_tensors():
    for kwargs in (dict(p=[(2, 3)], r=3, ortho="alldim"), dict(p=[(2, 3)], r=4, ortho="maxdim"),
                   dict(p=[(2, 3)], r=3, ortho=0), dict(p=[3], r=4, ortho="cyclical"),
                   dict(p=[(2, 2)], r=6, ortho="random")):
        with pytest.raises(ValueError, match="Orthogonality constraints cannot"):
            simulate_v(**kwargs, rng=1)
    assert simulate_v([(2, 3)], 7, ortho="none", rng=1).shape == (1, 7)


# simulate_factor_model_cov


def unfold(x):
    return x.reshape((-1, x.shape[-1]), order="F")


def expand(t):
    """Vectorized rank-1 tensor, in the column-major order of R."""
    out = t[0]
    for tk in t[1:]:
        out = np.multiply.outer(out, tk)
    return out.reshape(-1, order="F")


def signal_part(v, score, i):
    v = as_vmat(v)
    return sum(np.outer(expand(v[i, l]), score[:, i, l]) for l in range(v.shape[1]))


def eigenspace_projectors(s):
    """Orthogonal projectors on the eigenspaces of a symmetric matrix."""
    values, vectors = np.linalg.eigh(s)
    scale = max(np.max(np.abs(values)), 1e-300)
    out, start = [], 0
    for j in range(1, values.size + 1):
        if j == values.size or values[j] - values[j - 1] > 1e-8 * scale:
            out.append(vectors[:, start:j] @ vectors[:, start:j].T)
            start = j
    return out


def is_matrix_list(a):
    return isinstance(a, list) and len(a) > 0 and not all(np.isscalar(z) for z in a)


def score_matrices(kwargs, m, r):
    """Covariance matrices of the scores of the components (block model)."""
    sc = kwargs.get("score_cov")
    if is_matrix_list(sc):
        return [np.asarray(sc[l % len(sc)], dtype=float).reshape(m, m) for l in range(r)]
    if isinstance(sc, np.ndarray) and sc.ndim >= 2:
        return [sc.reshape((m, m, -1), order="F")[:, :, l] for l in range(r)]
    return None


def noise_matrices(kwargs, pp):
    nc = kwargs.get("noise_cov")
    if is_matrix_list(nc):
        return [np.asarray(a, dtype=float).reshape(pk, pk) for a, pk in zip(nc, pp)]
    return None


def invariant_diff(out, case, kwargs):
    """Difference with R in what does not depend on the eigenvectors.

    Scores and noise with covariance matrix S are calculated from the
    eigenvectors of S, whose signs (and whose choice, for a repeated
    eigenvalue) are arbitrary. For each eigenspace E of S, with orthogonal
    projector P, the products A P A' do not depend on this choice, where the
    rows of A are the scores of the individuals (or the noise of the
    individuals): they are compared with R. The weights are compared
    exactly.
    """
    worst = weights_diff(out.v, case)
    ref_v, ref_score = vmat(case["v"]), arr(case["score"])
    m, r = len(out.x), 0 if isinstance(out.v, list) else out.v.shape[1]
    pp = [int(np.prod(xi.shape[:-1])) for xi in out.x]
    smats = score_matrices(kwargs, m, r)
    if smats is None:
        worst = max(worst, rel_diff(out.score, ref_score))
    else:
        for l in range(r):
            for proj in eigenspace_projectors(smats[l]):
                a, b = out.score[:, :, l], ref_score[:, :, l]
                worst = max(worst, rel_diff(a @ proj @ a.T, b @ proj @ b.T))
    nmats = noise_matrices(kwargs, pp)
    for i in range(m):
        ref_x = arr(case["x"][i])
        assert out.x[i].shape == ref_x.shape
        noise = unfold(out.x[i]) - signal_part(out.v, out.score, i)
        ref_noise = unfold(ref_x) - signal_part(ref_v, ref_score, i)
        if nmats is None:
            worst = max(worst, rel_diff(noise, ref_noise))
        else:
            for proj in eigenspace_projectors(nmats[i]):
                worst = max(worst, rel_diff(noise.T @ proj @ noise,
                                            ref_noise.T @ proj @ ref_noise))
    return worst


def eigen_of_r(case):
    """Replacement of ``simulation._eigen_sym`` that returns the
    decompositions calculated by R for the matrices of the case."""
    pool = [(arr(e["s"]), np.array(e["values"], dtype=float), arr(e["vectors"]))
            for e in case["eigen"]]
    original = simulation._eigen_sym

    def eigen(s):
        for mat, values, vectors in pool:
            if mat.shape == s.shape and np.array_equal(mat, s):
                scale = max(1.0, np.max(np.abs(values)))
                assert np.allclose(original(s)[0], values, rtol=0, atol=1e-10 * scale)
                assert np.allclose(s @ vectors, vectors * values, rtol=0, atol=1e-10 * scale)
                return values.copy(), vectors.copy()
        raise AssertionError("matrix without decomposition in the reference file")

    return eigen


@pytest.mark.parametrize("case", select("simulate.factor.model.cov", eigen=False), ids=case_id)
def test_cov_matches_r(case, monkeypatch):
    out, err, _, _ = replay(case, monkeypatch, lambda out: model_diff(out, case))
    assert err <= TOL


@pytest.mark.parametrize("case", select("simulate.factor.model.cov", eigen=True), ids=case_id)
def test_cov_with_matrices_matches_r_with_eigenvectors_of_r(case, monkeypatch):
    """Scores or noise calculated from covariance matrices: all results agree
    with R when the eigenvectors calculated by R are used."""
    monkeypatch.setattr(simulation, "_eigen_sym", eigen_of_r(case))
    out, err, _, _ = replay(case, monkeypatch, lambda out: model_diff(out, case))
    assert err <= TOL


@pytest.mark.parametrize("case", select("simulate.factor.model.cov", eigen=True), ids=case_id)
def test_cov_with_matrices_matches_r_up_to_eigenvectors(case, monkeypatch):
    """With the eigenvectors calculated by Python, the results agree with R
    in what does not depend on the choice of the eigenvectors."""
    kwargs = arguments(case)
    out, err, _, _ = replay(case, monkeypatch,
                            lambda out: invariant_diff(out, case, kwargs))
    assert err <= TOL


def test_cov_single_dataset_list_of_numbers(monkeypatch):
    """R takes ``list(2, 3)`` as two 1 x 1 covariance matrices (block
    model). In Python a list of numbers is a vector of variances (global
    model) and 1 x 1 matrices are written as arrays. Both give the scores of
    R: with a single dataset the two models are the same."""
    case = CASE["cov: score.cov m 1 list of numbers"]
    kwargs = arguments(case)
    assert kwargs["score_cov"] == [2.0, 3.0]
    assert all(arr(e["vectors"]).item() == 1.0 for e in case["eigen"])
    out, err, _, _ = replay(case, monkeypatch, lambda out: model_diff(out, case))
    assert err <= TOL
    kwargs["score_cov"] = [np.array([[2.0]]), np.array([[3.0]])]
    monkeypatch.setattr(simulation, "_eigen_sym", eigen_of_r(case))
    out, err, _, _ = replay(case, monkeypatch, lambda out: model_diff(out, case), kwargs)
    assert err <= TOL


@pytest.mark.parametrize("case", select("simulate.factor.model.cov", warning=True), ids=case_id)
def test_cov_negative_noise_variance_warns_as_r(case):
    """Negative variances of the noise: a warning and missing values, as in
    R ("NaNs produced"). The other results agree with R."""
    assert "NaNs produced" in case["warnings"]
    rng = ReplayRNG(case["draws"])
    with pytest.warns(RuntimeWarning, match="NaNs produced"):
        out = simulate_factor_model_cov(**arguments(case), rng=rng)
    assert rng.exhausted()
    assert any("nan" in ref for ref in case["x"])
    assert model_diff(out, case) <= TOL


@pytest.mark.parametrize("case", select("simulate.factor.model.cov", error=True), ids=case_id)
def test_cov_errors_match_r(case):
    check_error(case, ("symmetric", "positive semidefinite", "Invalid mode",
                       "Orthogonality constraints cannot be accommodated"))


def test_cov_p_not_a_list():
    """R stops when 'p' is a vector of several dimensions (not a list). In
    Python an integer array is, as in simulate_v, a single dataset."""
    case = CASE["cov: error p vector"]
    assert "error" in case
    kwargs = arguments(case)
    assert isinstance(kwargs["p"], np.ndarray)
    out = simulate_factor_model_cov(**kwargs, rng=1)
    ref = simulate_factor_model_cov(**dict(kwargs, p=[tuple(kwargs["p"])]), rng=1)
    assert out.x[0].shape == (2, 3, 6) and np.array_equal(out.x[0], ref.x[0])


def same_model(a, b):
    if not all(np.array_equal(x, y) for x, y in zip(a.x, b.x)):
        return False
    if (a.score is None) != (b.score is None):
        return False
    if a.score is not None and not np.array_equal(a.score, b.score):
        return False
    if a.v is None or b.v is None:
        return a.v is None and b.v is None
    va, vb = as_vmat(a.v), as_vmat(b.v)
    return va.shape == vb.shape and all(
        np.array_equal(x, y)
        for i in range(va.shape[0]) for l in range(va.shape[1])
        for x, y in zip(va[i, l], vb[i, l])
    )


def test_cov_python_arguments():
    p = [3, (2, 3)]
    s1 = np.array([[1.0, 0.6], [0.6, 2.0]])
    s2 = np.array([[2.0, -0.5], [-0.5, 1.0]])
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((3, 3)), rng.standard_normal((6, 6))
    n1, n2 = a @ a.T, b @ b.T

    def sim(**kwargs):
        return simulate_factor_model_cov(7, p, 2, rng=3, **kwargs)

    out = sim()
    assert isinstance(out, dict) and out.x is out["x"]
    assert [xi.shape for xi in out.x] == [(3, 7), (2, 3, 7)]
    assert out.v.shape == (2, 2) and out.score.shape == (7, 2, 2)
    # defaults
    assert same_model(out, sim(scale_v=1, score_cov=1, noise_cov=1, ortho_v="cyclical",
                               center=True))
    assert same_model(out, sim(score_cov=None, noise_cov=None))
    assert same_model(out, simulate_factor_model_cov(7, [[3], [2, 3]], 2.0,
                                                     rng=np.random.default_rng(3)))
    # variances: number, list, tuple, array
    ref = sim(score_cov=[4, 2], noise_cov=[0.5, 3])
    for sc, nc in (((4, 2), (0.5, 3)), (np.array([4, 2]), np.array([0.5, 3.0])),
                   ([4.0, 2.0, 9.0], [0.5, 3.0, 7.0])):
        assert same_model(ref, sim(score_cov=sc, noise_cov=nc))
    assert same_model(sim(score_cov=4, noise_cov=2), sim(score_cov=[4, 4], noise_cov=[2, 2]))
    assert same_model(sim(scale_v=2), sim(scale_v=[2, 2]))
    assert same_model(sim(ortho_v=0), sim(ortho_v=[0, 0]))
    assert same_model(sim(ortho_v=0), sim(ortho_v=np.array([0, 0])))
    assert same_model(sim(score_cov=range(2, 4)), sim(score_cov=[2, 3]))
    # covariance matrices: array (m, m, r), list of arrays, nested lists
    ref = sim(score_cov=np.stack([s1, s2], axis=2))
    assert same_model(ref, sim(score_cov=[s1, s2]))
    assert same_model(ref, sim(score_cov=(s1.tolist(), s2.tolist())))
    assert same_model(sim(score_cov=[s1]), sim(score_cov=[s1, s1]))
    assert same_model(sim(noise_cov=[n1, n2]), sim(noise_cov=[n1.tolist(), n2.tolist()]))
    one = simulate_factor_model_cov(7, p, 1, score_cov=s1, rng=3)
    assert same_model(one, simulate_factor_model_cov(7, p, 1, score_cov=[s1], rng=3))
    # layout of the array: one matrix per component along the last axis
    with pytest.raises(ValueError, match="symmetric"):
        sim(score_cov=np.stack([s1, s2], axis=0))
    # the global model is the block model with constant covariance matrices
    block = sim(score_cov=[np.full((2, 2), 4.0), np.full((2, 2), 2.0)], center=False)
    assert np.allclose(block.score[:, 0, :], block.score[:, 1, :], atol=1e-12)
    assert np.allclose(np.abs(block.score), np.abs(sim(score_cov=[4, 2], center=False).score),
                       atol=1e-12)
    # centering
    assert all(np.allclose(xi.mean(axis=-1), 0, atol=1e-12) for xi in out.x)
    assert np.allclose(out.score.mean(axis=0), 0, atol=1e-12)
    raw = sim(center=False)
    assert same_model(out, sim(center=1)) and same_model(raw, sim(center=0))
    assert np.allclose(raw.x[1] - raw.x[1].mean(axis=-1, keepdims=True), out.x[1], atol=1e-12)
    assert np.allclose(raw.score - raw.score.mean(axis=0), out.score, atol=1e-12)
    # model without factors
    out = simulate_factor_model_cov(7, p, 0, rng=3)
    assert isinstance(out.v, list) and [len(t) for t in out.v] == [1, 2]
    assert all(not np.any(vk) for t in out.v for vk in t)
    assert out.score.shape == (7, 2, 1) and not np.any(out.score)
    # reproducibility
    assert same_model(sim(), sim()) and not same_model(
        sim(), simulate_factor_model_cov(7, p, 2, rng=4))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(score_cov=np.nan),
        dict(score_cov=[1, np.nan]),
        dict(score_cov=np.zeros((2, 2, 2, 1))),
        dict(score_cov=[np.eye(2), "a"]),
        dict(score_cov=[np.eye(2), np.array([[np.nan, 0], [0, 1]])]),
        dict(noise_cov=[np.eye(3), np.full((6, 6), np.nan)]),
        dict(noise_cov=[np.eye(3), "a"]),
        dict(noise_cov=[np.eye(3), np.eye(6), np.eye(6)]),
        dict(noise_cov=True),
        dict(ortho_v=True),
        dict(p=[]),
        dict(p=[3, (2, 0)]),
    ],
)
def test_cov_invalid_arguments(kwargs):
    kwargs = dict(dict(n=5, p=[3, (2, 3)], r=2), **kwargs)
    with pytest.raises((ValueError, TypeError)):
        simulate_factor_model_cov(**kwargs, rng=1)


def test_tolerances_of_the_checks_of_covariance_matrices():
    """Matrices are symmetric and positive semidefinite up to 1e-10 times
    their largest entry (symmetry) or eigenvalue (in absolute value)."""
    p = [3, 3]
    base = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.3], [0.0, 0.3, 1.5]])

    def calls(mat):
        return (
            lambda: simulate_factor_model_cov(5, [3, 2, 4], 1, score_cov=[mat], rng=1),
            lambda: simulate_factor_model_cov(5, p, 1, noise_cov=[mat, base], rng=1),
            lambda: simulate_factor_model_cor(5, p, 1, 0.5, x_cov=[base, mat], rng=1),
        )

    for size in (1.0, 1e6, 1e-6):
        # asymmetry
        for delta, valid in ((1e-12, True), (1e-8, False)):
            mat = size * base
            mat[0, 1] += delta * np.max(np.abs(mat))
            for call in calls(mat):
                if valid:
                    call()
                else:
                    with pytest.raises(ValueError, match="symmetric"):
                        call()
        # negative eigenvalue
        q = np.linalg.qr(np.array([[1.0, 2, 0], [0, 1, 1], [1, 0, 3]]))[0]
        for value, valid in ((-1e-12, True), (-1e-8, False)):
            mat = size * (q * np.array([2.0, 1.0, value])) @ q.T
            mat = (mat + mat.T) / 2
            for call in calls(mat):
                if valid:
                    call()
                else:
                    with pytest.raises(ValueError, match="positive semidefinite"):
                        call()
    # only the lower triangle of a matrix is used, as by eigen() in R
    mat = base.copy()
    mat[0, 1] += 1e-12
    for call, ref in zip(calls(mat), calls(base)):
        assert same_model(call(), ref())
    # an eigenvalue that is zero up to rounding errors is set to zero: the
    # scores and the noise have no component along its eigenvector
    mat = (q * np.array([2.0, 1.0, 1e-12])) @ q.T
    mat = (mat + mat.T) / 2
    sim = simulate_factor_model_cov(50, p, 0, noise_cov=[mat, base], center=False, rng=1)
    assert np.max(np.abs(q[:, 2] @ sim.x[0])) < 1e-12
    sim = simulate_factor_model_cov(50, [3, 2, 4], 1, score_cov=[mat], center=False, rng=1)
    assert np.max(np.abs(sim.score[:, :, 0] @ q[:, 2])) < 1e-12


# simulate_factor_model_cor


@pytest.mark.parametrize("case", select("simulate.factor.model.cor"), ids=case_id)
def test_cor_matches_r(case, monkeypatch):
    out, err, _, _ = replay(case, monkeypatch, lambda out: model_diff(out, case))
    assert err <= LOOSE.get(case_id(case), TOL)
    if "eigen" in case:
        # covariance matrices of the data: with the eigenvalues and the
        # eigenvectors calculated by R all cases agree within TOL
        monkeypatch.setattr(simulation, "_eigen_sym", eigen_of_r(case))
        out, err, _, _ = replay(case, monkeypatch, lambda out: model_diff(out, case))
        assert err <= TOL


@pytest.mark.parametrize("case", select("simulate.factor.model.cor", error=True), ids=case_id)
def test_cor_errors_match_r(case):
    check_error(case, ("symmetric", "positive semidefinite", "Invalid mode", "nonnegative",
                       "Orthogonality constraints cannot be accommodated",
                       "square matrices whose dimensions match"))


def test_cor_one_individual_several_components():
    """R stops with one individual and several components (the scores of a
    dataset lose their dimensions). Python returns the model."""
    case = CASE["cor: R error one individual r 2"]
    assert scalar(case["error"]) == "non-conformable arguments"
    kwargs = arguments(case)
    assert kwargs["n"] == 1 and kwargs["r"] == 2 and not kwargs["center"]
    out = simulate_factor_model_cor(**kwargs, rng=1)
    assert [xi.shape for xi in out.x] == [(3, 1), (2, 3, 1)]
    assert out.score.shape == (1, 2, 2)
    for i in range(2):  # the scores are the coefficients of the weights
        vi = np.column_stack([expand(out.v[i, l]) for l in range(2)])
        assert np.allclose(vi.T @ unfold(out.x[i]), out.score[:, i, :].T, atol=1e-12)


def test_cor_python_arguments():
    p = [3, (2, 3)]
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((3, 3)), rng.standard_normal((6, 6))
    c1, c2 = a @ a.T, b @ b.T

    def sim(score_var=(0.9, 0.5), **kwargs):
        return simulate_factor_model_cor(7, p, 2, score_var, rng=3, **kwargs)

    out = sim()
    assert [xi.shape for xi in out.x] == [(3, 7), (2, 3, 7)]
    assert out.v.shape == (2, 2) and out.score.shape == (7, 2, 2)
    assert same_model(out, sim(x_cov=None, ortho_v="cyclical", center=True))
    assert same_model(out, sim(x_cov=1))
    # score_var: recycled and sorted in decreasing order
    for score_var in ([0.9, 0.5], np.array([0.5, 0.9]), [0.9, 0.5, 0.1]):
        assert same_model(out, sim(score_var))
    assert same_model(sim(0.4), sim([0.4, 0.4]))
    # x_cov
    ref = sim(x_cov=[4, 0.25])
    for x_cov in ((4, 0.25), np.array([4, 0.25]), [4, 0.25, 9]):
        assert same_model(ref, sim(x_cov=x_cov))
    assert same_model(sim(x_cov=4), sim(x_cov=[4, 4]))
    assert np.allclose(sim(x_cov=4).x[1], 2 * out.x[1], atol=1e-12)
    assert same_model(sim(x_cov=[c1, c2]), sim(x_cov=(c1.tolist(), c2.tolist())))
    # ortho_v
    assert same_model(sim(ortho_v=0), sim(ortho_v=np.array([0, 0])))
    assert same_model(sim(ortho_v="none"), sim(ortho_v="no"))
    assert not same_model(sim(ortho_v="none"), sim(ortho_v="alldim"))
    ident = sim(x_cov=[np.eye(3), 4 * np.eye(6)])
    assert np.allclose(ident.x[0], out.x[0], atol=1e-12)
    assert np.allclose(ident.x[1], 2 * out.x[1], atol=1e-12)
    # number of components reduced to the smallest number of variables
    big = simulate_factor_model_cor(7, p, 10, 0.5, ortho_v="none", rng=3)
    assert big.v.shape == (2, 3) and big.score.shape == (7, 2, 3)
    assert same_model(big, simulate_factor_model_cor(7, p, 3, 0.5, ortho_v="none", rng=3))
    # model without factors
    none = simulate_factor_model_cor(7, p, 0, 0.5, rng=3)
    assert none.v is None and none.score is None
    assert [xi.shape for xi in none.x] == [(3, 7), (2, 3, 7)]
    # centering
    raw = sim(center=False)
    assert np.allclose(raw.x[1] - raw.x[1].mean(axis=-1, keepdims=True), out.x[1], atol=1e-12)
    assert np.allclose(raw.score - raw.score.mean(axis=0), out.score, atol=1e-12)
    # reproducibility
    assert same_model(sim(), sim())
    assert same_model(sim(), simulate_factor_model_cor(7, p, 2, [0.9, 0.5],
                                                       rng=np.random.default_rng(3)))
    assert not same_model(sim(), simulate_factor_model_cor(7, p, 2, [0.9, 0.5], rng=4))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(score_var=np.nan),
        dict(score_var=[0.5, np.nan]),
        dict(score_var=None),
        dict(score_var=[]),
        dict(score_var=[np.eye(2)]),
        dict(x_cov=np.nan),
        dict(x_cov=[np.eye(3), "a"]),
        dict(x_cov=[np.eye(3), np.full((6, 6), np.nan)]),
        dict(x_cov=[np.eye(3), np.ones((6, 6, 1))]),
        dict(ortho_v=True),
        dict(p=[]),
    ],
)
def test_cor_invalid_arguments(kwargs):
    kwargs = dict(dict(n=5, p=[3, (2, 3)], r=2, score_var=0.5), **kwargs)
    with pytest.raises((ValueError, TypeError)):
        simulate_factor_model_cor(**kwargs, rng=1)


@pytest.mark.parametrize("ortho_v", ["cyclical", "random", "alldim", "maxdim", "none", 0])
def test_cor_scores_are_coefficients_and_noise_is_orthogonal(ortho_v):
    """Before the multiplication by the square root of x_cov, the data are
    the scores times the weight tensors plus noise orthogonal to them."""
    p = [5, (3, 4), (3, 3, 4)]
    out = simulate_factor_model_cor(9, p, 3, [0.9, 0.6, 0.3], x_cov=[1, 4, 0.25],
                                    ortho_v=ortho_v, center=False, rng=8)
    for i, var in enumerate([1, 4, 0.25]):
        vi = np.column_stack([expand(out.v[i, l]) for l in range(3)])
        xx = unfold(out.x[i]) / np.sqrt(var)
        coef = np.linalg.lstsq(vi, xx, rcond=None)[0]
        assert np.allclose(coef, out.score[:, i, :].T, atol=1e-10)
        gram = vi.T @ vi
        assert np.allclose(np.diag(gram), 1, atol=1e-12)
        if ortho_v == "none":
            assert np.max(np.abs(gram - np.eye(3))) > 1e-3
        else:
            assert np.allclose(gram, np.eye(3), atol=1e-12)


# Port of the R tests (tests/simulation.R)


def equal(a, b, tolerance=1e-10):
    a, b = np.ravel(a, order="F"), np.ravel(b, order="F")
    assert a.shape == b.shape
    assert np.mean(np.abs(a - b)) <= tolerance * max(np.mean(np.abs(a)), 1e-300)


def test_r_noise_specified_by_a_covariance_matrix():
    n = 50
    # Covariance matrices of rank 1 and datasets with a single feature
    sim = simulate_factor_model_cov(
        n, [2, 1], 0, noise_cov=[np.diag([1.0, 0.0]), np.array([[2.0]])], center=False, rng=1)
    assert sim.x[0].shape == (2, 50) and sim.x[1].shape == (1, 50)
    assert np.all(sim.x[0][1] == 0)
    assert np.var(sim.x[0][0]) > 0 and np.var(sim.x[1][0]) > 0
    # Tensor data: features in rows and cases in columns after flattening
    a = np.array([2, 0, 1, -1, 0, 1, 1, 3, 1, 0, 2, 0, -1, 1, 0, 1.0]).reshape((4, 4), order="F")
    sigma = a.T @ a
    u = np.array([1, 2, 0, -1.0])
    for covariance in (sigma, np.outer(u, u)):
        x = simulate_factor_model_cov(n, [(2, 2)], 0, noise_cov=[covariance], center=False,
                                      rng=77).x[0]
        rng = np.random.default_rng(77)
        values, vectors = simulation._eigen_sym(covariance)
        k = int(np.sum(values > 1e-10 * np.max(values)))
        z = rng.standard_normal(n * k).reshape((k, n), order="F")
        expected = vectors[:, :k] @ (np.sqrt(values[:k])[:, np.newaxis] * z)
        assert x.shape == (2, 2, 50)
        equal(x.reshape((4, n), order="F"), expected)
    # The simulated noise has the required covariance
    x = simulate_factor_model_cov(100000, [(2, 2)], 0, noise_cov=[sigma], rng=1).x[0]
    assert np.max(np.abs(np.cov(unfold(x)) - sigma)) < 0.02 * np.max(np.abs(sigma))


def test_r_scores_are_the_coefficients_of_the_canonical_weight_tensors():
    for ortho in ("none", "alldim"):
        sim = simulate_factor_model_cor(8, [2, 2], 2, [0.9, 0.4], x_cov=1, ortho_v=ortho,
                                        center=False, rng=17)
        for i in range(2):
            vi = np.column_stack([expand(sim.v[i, l]) for l in range(2)])
            equal(sim.x[i], vi @ sim.score[:, i, :].T)
        sim = simulate_factor_model_cov(8, [(2, 3), 4], 2, score_cov=[2, 1], noise_cov=0,
                                        ortho_v=ortho, center=False, rng=17)
        for i in range(2):
            vi = np.column_stack([expand(sim.v[i, l]) for l in range(2)])
            equal(unfold(sim.x[i]), vi @ sim.score[:, i, :].T)


def test_r_covariance_arguments_are_checked():
    p = [3, 3, 3]
    # Positive semidefinite matrices of rank 1 at all scales
    for s in (1, 1e2, 1e4, 1e8, 1e-6):
        ones = np.full((3, 3), float(s))
        a = simulate_factor_model_cov(12, p, 1, score_cov=[ones], noise_cov=0, rng=1)
        b = simulate_factor_model_cov(12, p, 1, score_cov=0, noise_cov=[ones] * 3, rng=1)
        assert all(np.all(np.isfinite(xi)) for xi in a.x + b.x)
    # Negative eigenvalues and non-symmetric matrices
    negative = np.diag([1, 1, -1e-6])
    skew = np.eye(3)
    skew[0, 1] = 9
    for bad in (negative, 1e6 * negative, skew, skew.T):
        with pytest.raises(ValueError):
            simulate_factor_model_cov(12, p, 1, score_cov=[bad], noise_cov=0, rng=1)
        with pytest.raises(ValueError):
            simulate_factor_model_cov(12, p, 1, noise_cov=[bad] * 3, rng=1)
    # Arrays of score covariances must have dimensions (m,m,r)
    for r in (1, 2):
        with pytest.raises(ValueError):
            simulate_factor_model_cov(12, p, r, score_cov=np.full((1, 1, r), 2.0),
                                      noise_cov=0, rng=1)
        with pytest.raises(ValueError):
            simulate_factor_model_cov(
                12, p, r, score_cov=np.repeat(np.eye(2)[:, :, np.newaxis], r, axis=2),
                noise_cov=0, rng=1)
        sim = simulate_factor_model_cov(
            12, p, r, score_cov=np.repeat(np.eye(3)[:, :, np.newaxis], r, axis=2),
            noise_cov=0, rng=1)
        assert np.max(np.abs(sim.score[:, 0, 0] - sim.score[:, 1, 0])) > 0
    # Model without factors: all empty specifications are equivalent
    p = [2, (2, 2)]

    def draw(score_cov, center):
        return simulate_factor_model_cov(12, p, 0, score_cov=score_cov, noise_cov=1,
                                         center=center, rng=5)

    for center in (False, True):
        base = draw(None, center)
        for empty in ([], np.zeros(0), np.zeros((2, 2, 0))):
            assert same_model(base, draw(empty, center))


def test_r_canonical_weights_are_simulated_for_all_orthogonality_options():
    for p in ([(2, 3), (2, 3)], [4, 5], [(2, 3, 2)]):
        for ortho in ("none", "maxdim", "alldim", "cyclical", "random", 0):
            v = simulate_v(p, 1, ortho=ortho, rng=1)
            assert v.shape == (len(p), 1)
            for i in range(len(p)):
                pi = (p[i],) if isinstance(p[i], int) else p[i]
                assert tuple(vk.size for vk in v[i, 0]) == pi
                equal(np.prod([np.sum(vk**2) for vk in v[i, 0]]), 1)
    # Modes specified by their number must exist (numbered from 0 in Python)
    p = [(4, 3)]
    for mode in (-1, 2, 98, 0.5, -2):
        with pytest.raises(ValueError):
            simulate_v(p, 2, ortho=mode, rng=1)
    for mode in (0, 1):
        v = simulate_v(p, 2, ortho=mode, rng=1)
        assert abs(np.sum(v[0, 0][mode] * v[0, 1][mode])) < 1e-12


def test_r_correlation_model_accepts_all_forms_of_data_covariance():
    p = [2, (2, 3)]

    def draw(**kwargs):
        return simulate_factor_model_cor(8, p, 1, 0.5, rng=3, **kwargs)

    base = draw()
    assert base.x[1].shape == (2, 3, 8) and same_model(base, draw(x_cov=1))
    out = draw(x_cov=[np.eye(2), np.eye(6)])
    equal(np.concatenate([xi.ravel() for xi in out.x]),
          np.concatenate([xi.ravel() for xi in base.x]))
    equal(draw(x_cov=[4 * np.eye(2), np.eye(6)]).x[0], 2 * base.x[0])
    for bad in ([np.eye(2), np.eye(3)],
                [np.array([[1.0, 0.0], [2.0, 1.0]]), np.eye(6)],
                [np.diag([1.0, -1.0]), np.eye(6)]):
        with pytest.raises(ValueError):
            draw(x_cov=bad)
    covariance = np.array([[4.0, 1.0], [1.0, 2.0]])
    y = simulate_factor_model_cor(20000, [2, 2], 0, 0, x_cov=[covariance, np.eye(2)],
                                  rng=1).x[0]
    assert np.max(np.abs(np.cov(y) - covariance)) < 0.1
    # Model without factors
    for center in (True, False):
        sim = simulate_factor_model_cor(8, p, 0, 0.5, center=center, rng=1)
        assert sim.x[1].shape == (2, 3, 8) and sim.score is None


# Distribution of the simulated data (large samples)


def test_cov_global_model_has_requested_covariances():
    n, p = 40000, [4, (3, 4)]
    sim = simulate_factor_model_cov(n, p, 2, scale_v=[1, 2], score_cov=[4, 1],
                                    noise_cov=[0.5, 2], center=False, rng=123)
    # the scores are the same in all datasets
    assert np.array_equal(sim.score[:, 0, :], sim.score[:, 1, :])
    assert np.allclose(np.cov(sim.score[:, 0, :].T), np.diag([4, 1]), atol=0.08)
    assert np.all(np.abs(sim.score.mean(axis=0)) < 0.05)
    for i, (psi, scale) in enumerate([(0.5, 1), (2, 2)]):
        noise = unfold(sim.x[i]) - signal_part(sim.v, sim.score, i)
        pp = noise.shape[0]
        assert np.allclose(np.cov(noise), psi * np.eye(pp), atol=0.05 * psi)
        vi = np.column_stack([expand(sim.v[i, l]) for l in range(2)])
        expected = vi @ np.diag([4, 1]) @ vi.T + psi * np.eye(pp)
        assert np.allclose(np.cov(unfold(sim.x[i])), expected, atol=0.03 * np.max(expected))
        assert np.allclose(np.diag(vi.T @ vi), scale**2)


def test_cov_block_model_has_requested_covariances():
    n, p = 40000, [3, (2, 3)]
    rng = np.random.default_rng(1)
    a = rng.standard_normal((2, 2))
    sigma = [a @ a.T + np.eye(2), np.array([[2.0, 2.0], [2.0, 2.0]])]
    b, c = rng.standard_normal((3, 3)), rng.standard_normal((6, 2))
    psi = [b @ b.T, c @ c.T]  # full rank and rank 2
    sim = simulate_factor_model_cov(n, p, 2, score_cov=sigma, noise_cov=psi,
                                    ortho_v="alldim", rng=321)
    for l in range(2):
        assert np.allclose(np.cov(sim.score[:, :, l].T), sigma[l],
                           atol=0.03 * np.max(sigma[l]))
    # the scores of different components are uncorrelated
    cross = np.cov(sim.score[:, :, 0].T, sim.score[:, :, 1].T)[:2, 2:]
    assert np.max(np.abs(cross)) < 0.05
    for i in range(2):
        noise = unfold(sim.x[i]) - signal_part(sim.v, sim.score, i)
        assert np.allclose(np.cov(noise), psi[i], atol=0.03 * np.max(psi[i]))
        assert np.allclose(sim.x[i].mean(axis=-1), 0, atol=1e-10)


def test_cor_model_has_requested_covariances():
    n, p = 40000, [3, (2, 3)]
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal((3, 3)), rng.standard_normal((6, 6))
    x_cov = [a @ a.T, b @ b.T]
    score_var = [0.8, 0.3]
    sim = simulate_factor_model_cor(n, p, 2, score_var, x_cov=x_cov, rng=7)
    for l in range(2):
        # unit variances, correlation score_var between the datasets
        expected = np.array([[1, score_var[l]], [score_var[l], 1]])
        assert np.allclose(np.cov(sim.score[:, :, l].T), expected, atol=0.03)
    for i in range(2):
        cov = np.cov(unfold(sim.x[i]))
        assert np.allclose(cov, x_cov[i], atol=0.03 * np.max(x_cov[i]))
    # variances given as numbers
    sim = simulate_factor_model_cor(n, p, 2, score_var, x_cov=[4, 0.25], rng=7)
    for i, var in enumerate([4, 0.25]):
        cov = np.cov(unfold(sim.x[i]))
        assert np.allclose(cov, var * np.eye(cov.shape[0]), atol=0.04 * var)
    # the canonical correlations of the simulated datasets are close to
    # score_var: correlation between the scores of the two datasets
    sim = simulate_factor_model_cor(n, p, 2, score_var, rng=7)
    for l in range(2):
        s0 = unfold(sim.x[0]).T @ expand(sim.v[0, l])
        s1 = unfold(sim.x[1]).T @ expand(sim.v[1, l])
        assert abs(np.corrcoef(s0, s1)[0, 1] - score_var[l]) < 0.02
        assert np.allclose(s0, sim.score[:, 0, l], atol=1e-10)


# Recovery of the simulated weights by mcca_cov


def test_mcca_cov_recovers_simulated_weights():
    p = [6, (4, 5), (3, 4, 5)]
    # one component: recovered up to the noise
    sim = simulate_factor_model_cov(100, p, 1, score_cov=9, noise_cov=1e-4, rng=3)
    fit = tm.mcca_cov(sim.x, r=1)
    assert tensor_distance(fit.v, sim.v) < 5e-3
    assert np.allclose(np.abs(np.corrcoef(fit.block_score[:, 0, 0], sim.score[:, 0, 0])[0, 1]),
                       1, atol=1e-4)
    # several components with orthogonal weights: recovered up to the
    # sample correlations between the scores of the components
    sim = simulate_factor_model_cov(2000, p, 3, score_cov=[9, 4, 1], noise_cov=1e-3,
                                    ortho_v="alldim", rng=3)
    fit = tm.mcca_cov(sim.x, r=3, ortho="weight")
    assert tensor_distance(fit.v, sim.v) < 0.05
    # weights with other norms: the directions are recovered
    sim = simulate_factor_model_cov(100, p, 1, scale_v=[2, 1, 0.5], score_cov=9,
                                    noise_cov=1e-4, rng=4)
    fit = tm.mcca_cov(sim.x, r=1)
    unit = tm.scale_v(sim.v)
    assert tensor_distance(fit.v, unit) < 5e-3
