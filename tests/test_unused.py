"""Internal functions of the R package that the package does not call:
comparison with R."""

import numpy as np
import pytest

import tensormcca as tm
from helpers import arr, dataset, expand, load, scalar, tensor, vmat
from tensormcca._unused import (
    check_solution,
    cosine_dist,
    reorient,
    tnsr_rk1_score,
    tnsr_rk1_wrapper,
)

REF = load("core")
U = REF["units"]
UN = REF["unused"]
V1, V2 = vmat(U["v1"]), vmat(U["v2"])
XA = dataset(REF, "A")


def test_cosine_dist_matches_r():
    c = UN["cosine"]
    assert np.allclose(cosine_dist(V1, V2), arr(c["matrix"]), atol=1e-12)
    col1 = [V1[i, 0] for i in range(3)]
    col2 = [V2[i, 0] for i in range(3)]
    assert np.allclose(cosine_dist(col1, col2), np.array(c["vector"], dtype=float), atol=1e-12)
    assert np.allclose(cosine_dist(col1, col1), np.array(c["same"], dtype=float), atol=1e-12)
    zero = [[np.zeros(6)], col1[1], col1[2]]
    assert cosine_dist(zero, col1)[0] == 0  # zero tensors give 0, as in R


@pytest.mark.parametrize("case", UN["reorient"], ids=lambda c: None)
def test_reorient_matches_r(case):
    res = reorient(arr(case["score"]), arr(case["w"]))
    assert list(res["flip"]) == [bool(z) for z in case["flip"]]
    assert np.isclose(res["objective"], scalar(case["objective"]), rtol=1e-12)


@pytest.mark.parametrize("case", UN["wrapper"], ids=lambda c: str(c["x"]["dim"]))
def test_tnsr_rk1_wrapper_matches_r(case):
    v = tnsr_rk1_wrapper(arr(case["x"]))
    vr = tensor(case["v"])
    assert len(v) == len(vr)
    assert np.allclose(np.abs(expand(v)), np.abs(expand(vr)), atol=1e-6)
    assert min(np.linalg.norm(expand(v) - expand(vr)), np.linalg.norm(expand(v) + expand(vr))) < 1e-6


@pytest.mark.parametrize("case", UN["score"], ids=lambda c: str(c["x"]["dim"]))
def test_tnsr_rk1_score_matches_r(case):
    x, cn = arr(case["x"]), arr(case["cnstr"])
    v = tnsr_rk1_score(x, cn, maxit=20)
    vr = tensor(case["v"])
    assert np.allclose(expand(v), expand(vr), atol=1e-8)
    # the scores of the approximation have variance 1
    score = tm.canon_scores([cn], [v])[:, 0, 0]
    assert np.isclose(np.mean(score**2), 1.0)


def test_check_solution_matches_r():
    c = UN["check"]
    vs = tm.scale_v(V1)
    col = lambda l: [vs[i, l] for i in range(3)]
    sc1 = tm.canon_scores(XA, col(0))[:, :, 0]
    sc2 = tm.canon_scores(XA, col(1))[:, :, 0]
    got = {
        "cov_ok": check_solution(col(0), scope="block", objective="cov"),
        "cov_bad": check_solution([V1[i, 0] for i in range(3)], scope="block", objective="cov"),
        "weights_block": check_solution(col(0), ortho=vs[:, 1:3], scope="block", objective="cov"),
        "weights_global": check_solution(col(0), ortho=vs[:, 1:3], scope="global", objective="cov"),
        "cor_bad": check_solution(col(0), score=sc1, scope="block", objective="cor"),
        "scores_block": check_solution(col(0), score=sc1, ortho=sc2, scope="block", objective="cov"),
        "scores_global": check_solution(col(0), score=sc1, ortho=sc2.mean(axis=1)[:, None],
                                        scope="global", objective="cov"),
        "scores_zero": check_solution(col(0), score=sc1, ortho=np.zeros((40, 3)),
                                      scope="block", objective="cov"),
    }
    for name, res in got.items():
        assert [res["scale"], res["ortho"]] == [bool(z) for z in c[name]], name
