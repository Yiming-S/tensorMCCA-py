"""Optimality diagnostics (kkt, hessian): comparison with R, ports of the
tests of the R package and mathematical checks that do not depend on R.

Comparison with R (reference file diagnostics.json): the Python functions
are applied to the fits calculated by R, so both packages work on the same
fits. Everything is deterministic. Tolerances, relative to the largest
absolute value of the quantity in R:

* gradients, Lagrange multipliers, Hessian matrices, eigenvalues of the
  projected Hessian matrices: ``RTOL = 1e-8``;
* KKT residuals: ``RTOL`` times the largest absolute value of the gradient
  of the objective (the residuals are close to zero at a solution).

The projected Hessian matrices depend on the basis chosen for the space
orthogonal to the constraint gradients, so only their dimensions and their
eigenvalues are compared.
"""

import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import tensormcca as tm
from helpers import arr, dataset, fit_from_r, load, scalar
from tensormcca._utils import Bunch, as_data_list
from tensormcca.constraints import set_ortho_mode
from tensormcca.diagnostics import _ols, _qr_pivot, hessian, kkt
from tensormcca.tensor import tnsr_vec_prod

REF = load("diagnostics")
CASES = {scalar(c["id"]): c for c in REF["cases"]}
RTOL = 1e-8

Z = np.array([-1.0, 1.0, -1.0, 1.0])
U = np.array([-1.0, -1.0, 1.0, 1.0])


# ---------------------------------------------------------------- helpers


def case_data(case):
    """Data of a reference case (a vector dataset stays a vector)."""
    return [xi + scalar(case["shift"]) for xi in dataset(REF, scalar(case["data"]))]


def close(a, b, scale=None, tol=RTOL):
    """Check that ``a`` equals the reference ``b`` up to ``tol * scale``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape
    if b.size == 0:
        return 0.0
    if scale is None:
        scale = np.max(np.abs(b))
    err = float(np.max(np.abs(a - b)))
    assert err <= tol * scale, f"difference {err:.3g}, scale {scale:.3g}"
    return err / scale if scale > 0 else 0.0


def eig(a):
    """Eigenvalues of a symmetric matrix in decreasing order."""
    a = np.asarray(a, dtype=float)
    if a.shape[0] == 0:
        return np.zeros(0)
    return np.linalg.eigvalsh((a + a.T) / 2)[::-1]


def lower(a):
    """Lower triangle of a matrix (diagonal included) in the order of R."""
    iu = np.triu_indices(a.shape[0])
    return a[iu[1], iu[0]]


def kkt_from_r(k, scale=1.0):
    """Result of R's kkt() as the Python function returns it."""
    return Bunch(
        grad_objective=arr(k["grad_objective"]),
        grad_constraints=[arr(g) for g in k["grad_constraints"]],
        multipliers=[scale * arr(a) for a in k["multipliers"]],
        residuals=arr(k["residuals"]),
    )


def check_kkt(g, k):
    """Compare the result of kkt with the reference ``k``."""
    gobj = arr(k["grad_objective"])
    r = gobj.shape[1]
    close(g.grad_objective, gobj)
    assert len(g.grad_constraints) == r and len(g.multipliers) == r
    for l in range(r):
        close(g.grad_constraints[l], arr(k["grad_constraints"][l]))
        close(g.multipliers[l], arr(k["multipliers"][l]))
    close(g.residuals, arr(k["residuals"]), scale=np.max(np.abs(gobj)))


def check_hessian(h, hr):
    """Compare the result of hessian with the reference ``hr``."""
    dims = tuple(int(z) for z in hr["H_dim"])
    assert h.H.shape == dims
    scale = max(np.max(np.abs(np.array(hl, dtype=float))) for hl in hr["H_lower"])
    assert len(h.projH) == dims[2]
    for l in range(dims[2]):
        close(lower(h.H[:, :, l]), np.array(hr["H_lower"][l], dtype=float), scale=scale)
        assert np.max(np.abs(h.H[:, :, l] - h.H[:, :, l].T)) <= 1e-12 * scale
        assert h.projH[l].shape == tuple(int(z) for z in hr["projH_dim"][l])
        close(eig(h.projH[l]), np.array(hr["projH_eig"][l], dtype=float), scale=scale)
    # the matrices of R are symmetric too
    assert scalar(hr["H_asym"]) <= 1e-12 * scale


# ----------------------------------------------------- comparison with R


def test_reference_covers_the_required_fits():
    seen = set()
    orders = set()
    for case in CASES.values():
        ca = case["fit"]["call_args"]
        order = [int(z) for z in case["fit"]["comp_order"]]
        key = (scalar(ca["objective_type"]), scalar(ca["scope"]),
               scalar(ca["ortho_type"]), len(order))
        seen.add(key)
        if order != sorted(order):
            orders.add(key[:3])
    for r in (1, 2, 3):
        for scope in ("block", "global"):
            for ortho in ("score", "weight"):
                assert ("cov", scope, ortho, r) in seen
        for ortho in ("score", "weight"):
            assert ("cor", "block", ortho, r) in seen
    # components that are not in the order of calculation, for all types
    assert orders == {("cov", "block", "score"), ("cov", "block", "weight"),
                      ("cov", "global", "score"), ("cov", "global", "weight"),
                      ("cor", "block", "score"), ("cor", "block", "weight")}
    # redundant constraints, vector datasets, orders 1 to 3, weights with
    # nonzero diagonal, five datasets
    assert sum(any(len(a) for a in c["kkt"]["aliased"]) for c in CASES.values()) >= 3
    assert any(xi.ndim == 1 for xi in dataset(REF, "V"))
    assert sorted(xi.ndim - 1 for xi in dataset(REF, "A")) == [1, 2, 3]
    assert sorted(xi.ndim - 1 for xi in dataset(REF, "G")) == [1, 2, 3]
    wmat = arr(CASES["cov A wmat block score"]["fit"]["call_args"]["w"])
    assert np.any(np.diag(wmat) != 0) and np.any(wmat != wmat[0, 0])
    assert len(dataset(REF, "C")) == 5
    assert max(xi.ndim - 1 for xi in dataset(REF, "D")) == 4
    assert any(scalar(c["fit"]["call_args"]["objective_type"]) == "cor"
               for cid, c in CASES.items() if scalar(c["data"]) == "D")


@pytest.mark.parametrize("cid", list(CASES))
def test_kkt_matches_r(cid):
    case = CASES[cid]
    x = case_data(case)
    fit = fit_from_r(case["fit"])
    g = kkt(x, fit)
    k = case["kkt"]
    check_kkt(g, k)
    m, r = fit.v.shape
    pp = sum(sum(xi.shape[:-1]) if xi.ndim > 1 else 1 for xi in x)
    assert g.grad_objective.shape == (pp, r) and g.residuals.shape == (pp, r)
    block_score = (fit.call_args["scope"] == "block"
                   and fit.call_args["ortho_type"] == "score")
    order = fit.call_args["comp_order"]
    for l in range(r):
        nprev = int(np.sum(order < order[l]))
        G = g.grad_constraints[l]
        lam = g.multipliers[l]
        # form of the multipliers
        if block_score:
            assert lam.shape == (m, nprev + 1) and G.shape == (pp, m * (nprev + 1))
        else:
            assert lam.shape == (G.shape[1],)
        if fit.call_args["scope"] == "global":
            assert G.shape == (pp, nprev + 1)
        # redundant constraints: same columns as in R, zero multipliers
        aliased = sorted(int(c) - 1 for c in k["aliased"][l])
        pivot, rank = _qr_pivot(G)
        assert sorted(pivot[rank:]) == aliased
        assert np.all(lam.reshape(-1, order="F")[aliased] == 0)
        # the residuals are the gradient of the Lagrange function
        lam = lam.reshape(-1, order="F")
        scale = np.max(np.abs(g.grad_objective))
        close(g.grad_objective[:, l] - G @ lam, g.residuals[:, l], scale=scale, tol=1e-10)
        # and they are orthogonal to the constraint gradients
        nrm = np.sqrt(np.sum(G * G, axis=0))
        assert np.max(np.abs(G.T @ g.residuals[:, l])) <= 1e-9 * np.max(nrm) * scale


@pytest.mark.parametrize("cid", list(CASES))
def test_hessian_matches_r(cid):
    case = CASES[cid]
    x = case_data(case)
    fit = fit_from_r(case["fit"])
    h = hessian(x, fit)
    check_hessian(h, case["hessian"])
    # same results with the gradients given
    h2 = hessian(x, fit, kkt(x, fit))
    assert np.array_equal(h.H, h2.H)
    assert all(np.array_equal(a, b) for a, b in zip(h.projH, h2.projH))
    # and with the gradients and multipliers calculated by R
    check_hessian(hessian(x, fit, kkt_from_r(case["kkt"])), case["hessian"])


SCALED = [cid for cid, c in CASES.items() if "hessian_scaled" in c]


@pytest.mark.parametrize("cid", SCALED)
def test_hessian_uses_the_argument_grad(cid):
    # Lagrange multipliers that are not those of kkt()
    case = CASES[cid]
    x = case_data(case)
    fit = fit_from_r(case["fit"])
    s = float(scalar(case["scale_lambda"]))
    check_hessian(hessian(x, fit, kkt_from_r(case["kkt"], s)), case["hessian_scaled"])
    g = kkt(x, fit)
    g.multipliers = [s * a for a in g.multipliers]
    h = hessian(x, fit, grad=g)
    check_hessian(h, case["hessian_scaled"])
    assert not np.allclose(h.H, hessian(x, fit).H)


def test_reference_has_cases_for_the_argument_grad():
    types = {(scalar(CASES[c]["fit"]["call_args"]["objective_type"]),
              scalar(CASES[c]["fit"]["call_args"]["scope"]),
              scalar(CASES[c]["fit"]["call_args"]["ortho_type"])) for c in SCALED}
    assert len(types) == 6


REORDERED = [cid for cid, c in CASES.items() if "no_order" in c]


@pytest.mark.parametrize("cid", REORDERED)
def test_components_not_in_the_order_of_calculation(cid):
    case = CASES[cid]
    x = case_data(case)
    fit = fit_from_r(case["fit"])
    order = fit.call_args["comp_order"]
    assert not np.array_equal(order, np.sort(order))
    g = kkt(x, fit)
    # one orthogonality constraint per earlier component, and per dataset if
    # the constraints are blockwise, plus scaling constraints
    per = len(x) if fit.call_args["scope"] == "block" else 1
    nprev = np.array([np.sum(order < order[l]) for l in range(3)])
    assert [G.shape[1] for G in g.grad_constraints] == list(per * (nprev + 1))
    # fits made before the order was saved are handled as before: the
    # components are taken to be in the order of calculation
    for how in ("none", "missing"):
        old = fit_from_r(case["fit"])
        if how == "none":
            old.call_args["comp_order"] = None
        else:
            del old.call_args["comp_order"]
        g0 = kkt(x, old)
        check_kkt(g0, case["no_order"]["kkt"])
        check_hessian(hessian(x, old), case["no_order"]["hessian"])
        assert [G.shape[1] for G in g0.grad_constraints] == [per * (l + 1) for l in range(3)]


def test_reordered_fits_are_in_the_reference():
    assert len(REORDERED) == 6
    assert sorted(scalar(z) for z in REF["reordered"]) == sorted(
        c.replace("reordered ", "") for c in REORDERED)


@pytest.mark.parametrize("cid", REORDERED)
def test_fit_without_a_component(cid):
    # The fit of R without the component calculated first, arranged as the
    # fitting functions do when they drop a component that is not feasible:
    # the order of calculation has a gap. (The fitting functions did not
    # drop any component with the reference data.)
    case = CASES[cid]
    x = case_data(case)
    sub = case["dropped"]
    fit = fit_from_r(sub["fit"])
    full = fit_from_r(case["fit"])
    order = fit.call_args["comp_order"]
    assert fit.v.shape[1] == 2 and fit.call_args["r"] == 2
    assert sorted(order) == [1, 2] and sorted(full.call_args["comp_order"]) == [0, 1, 2]
    g = kkt(x, fit)
    check_kkt(g, sub["kkt"])
    check_hessian(hessian(x, fit), sub["hessian"])
    per = len(x) if fit.call_args["scope"] == "block" else 1
    nprev = [int(np.sum(order < order[l])) for l in range(2)]
    assert sorted(nprev) == [0, 1]
    assert [G.shape[1] for G in g.grad_constraints] == [per * (k + 1) for k in nprev]


def test_dropped_components_cover_both_orders():
    orders = {tuple(int(z) for z in CASES[cid]["dropped"]["fit"]["comp_order"])
              for cid in REORDERED}
    assert orders == {(2, 3), (3, 2)}


@pytest.mark.parametrize("k", range(len(REF["projection"])))
def test_projection_with_dependent_constraint_gradients(k):
    # Constraint gradients given in 'grad' with dependent columns: multiples
    # and combinations of columns, zero column, column that differs from
    # another one by 1e-11 in relative terms (no change of the space
    # spanned) and by 1e-5 (one more dimension)
    proj = REF["projection"][k]
    case = CASES[scalar(proj["id"])]
    x = case_data(case)
    fit = fit_from_r(case["fit"])
    g = kkt(x, fit)
    h = hessian(x, fit, g)
    g.grad_constraints = [arr(G) for G in proj["grad_constraints"]]
    h2 = hessian(x, fit, g)
    assert np.array_equal(h2.H, h.H)
    scale = np.max(np.abs(h.H))
    for l in range(h.H.shape[2]):
        assert g.grad_constraints[l].shape[1] == kkt(x, fit).grad_constraints[l].shape[1] + 5
        assert h2.projH[l].shape == tuple(int(z) for z in proj["projH_dim"][l])
        assert h2.projH[l].shape[0] == max(h.projH[l].shape[0] - 1, 0)
        close(eig(h2.projH[l]), np.array(proj["projH_eig"][l], dtype=float), scale=scale)


@pytest.mark.parametrize("k", range(len(REF["qr"])))
def test_regression_follows_qr_of_r(k):
    q = REF["qr"][k]
    a = arr(q["a"])
    y = np.array(q["y"], dtype=float)
    pivot, rank = _qr_pivot(a)
    assert rank == int(scalar(q["rank"]))
    assert list(pivot + 1) == [int(z) for z in q["pivot"]]
    rcoef = np.array([scalar(c) for c in q["coef"]], dtype=float)
    coef, resid = _ols(a, y)
    # aliased columns: NA in R, zero here
    assert np.array_equal(np.isnan(rcoef), np.isin(np.arange(a.shape[1]), pivot[rank:]))
    assert np.all(coef[np.isnan(rcoef)] == 0)
    # the fourth matrix has nearly dependent columns (condition number 1e6)
    tol = 1e-6 if k == 3 else 1e-10
    keep = ~np.isnan(rcoef)
    if keep.any():
        close(coef[keep], rcoef[keep], tol=tol)
    close(resid, np.array(q["resid"], dtype=float), scale=np.max(np.abs(y)), tol=tol)


def test_qr_cases_cover_dependent_columns():
    ranks = [int(scalar(q["rank"])) for q in REF["qr"]]
    ncols = [int(q["a"]["dim"][1]) for q in REF["qr"]]
    nrows = [int(q["a"]["dim"][0]) for q in REF["qr"]]
    assert 0 in ranks
    assert sum(rk < min(nr, nc) for rk, nr, nc in zip(ranks, nrows, ncols)) >= 4
    assert any(nc > nr for nr, nc in zip(nrows, ncols))
    assert any([int(z) for z in q["pivot"]] != sorted(int(z) for z in q["pivot"])
               for q in REF["qr"])


# ------------------------------------------- tests of the R package (port)
# tests/diagnostics.R, the checks that concern 'kkt' and 'hessian'. The fits
# are calculated by the Python functions.


def test_hessian_uses_centered_data():
    x = [np.vstack([2 * Z, U]), np.vstack([2 * Z, U / 2])]
    shifted = [block + np.array([[0.0], [10.0]]) for block in x]
    for blocks in (x, shifted):
        fit = tm.mcca_cov(blocks)
        assert np.allclose(fit.objective, 8, rtol=1e-8)
        H = hessian(blocks, fit).projH[0]
        assert np.allclose(np.sort(np.linalg.eigvalsh(H)), [-4.5, -3.5], rtol=1e-8)

        # Curvature along the feasible path through the solution
        def curve(t):
            a = np.array([np.cos(t / np.sqrt(2)), np.sin(t / np.sqrt(2))])
            return tm.objective_cov(blocks, [[a], [a]]) / 2

        h = 1e-4
        assert np.isclose((curve(h) - 2 * curve(0) + curve(-h)) / h**2, -3.5, rtol=1e-5)


def test_hessian_includes_the_mixed_terms_of_the_scaling_constraints():
    D = np.zeros((2, 2, 4))
    D[0, 0, :] = Z
    for s in (0.5, 1, 2):
        x = [s * D, s * D]
        fit = tm.mcca_cov(x)
        g = kkt(x, fit)
        H = hessian(x, fit, g).H[:, :, 0]
        v = [fit.v[0, 0], fit.v[1, 0]]
        # Rescaling the two vectors of a canonical tensor in opposite ways
        # does not change the tensor to first order
        flat = np.concatenate([v[0][0], -v[0][1], np.zeros(4)])
        assert abs(flat @ H @ flat) < 1e-8
        if s != 1:
            continue
        # Direction that changes the first vector of the first dataset
        normal = np.concatenate([[-v[0][0][1], v[0][0][0]], np.zeros(6)])
        assert np.isclose(normal @ H @ normal, -1, rtol=1e-8)

        # Finite differences of the Lagrange function
        def lagrange(direction, h):
            flatw = np.concatenate([vk for vi in v for vk in vi]) + h * direction
            w = [[flatw[0:2], flatw[2:4]], [flatw[4:6], flatw[6:8]]]
            nrm2 = np.array([np.prod([np.sum(a**2) for a in wi]) for wi in w])
            return (tm.objective_cov(x, w, fit.call_args["w"]) / 2
                    - np.sum(g.multipliers[0].reshape(-1) * (nrm2 - 1) / 2))

        for direction in (flat, normal):
            h = 1e-3
            fd = (lagrange(direction, h) - 2 * lagrange(direction, 0)
                  + lagrange(direction, -h)) / h**2
            assert abs(fd - direction @ H @ direction) < 1e-5


def test_blockwise_weight_constraints_apply_to_the_selected_modes():
    D = np.zeros((2, 2, 4))
    D[0, 0, :] = 5 * Z
    D[1, 1, :] = U
    D[0, 1, :] = 2 * Z * U
    x = [D, D]
    # Orthogonality in all modes: two constraints per dataset
    fit = tm.mcca_cov(x, r=2, ortho="weight", control={"ortho": {"method": "alldim"}})
    g = kkt(x, fit)
    G = g.grad_constraints[1]
    assert G.shape[1] == 6 and g.multipliers[1].size == 6
    expected = np.zeros((8, 4))
    for i in range(2):
        for k in range(2):
            expected[4 * i + 2 * k:4 * i + 2 * k + 2, 2 * i + k] = fit.v[i, 0][k]
    assert np.allclose(G[:, :4], expected, rtol=1e-8, atol=1e-12)
    assert np.all(np.sum(G[:, :4] ** 2, axis=0) > 0.5)
    assert np.max(np.abs(g.residuals)) < 1e-8
    projected = hessian(x, fit, g).projH[1]
    assert np.max(np.linalg.eigvalsh(projected)) < 1e-8
    # Orthogonality in the first mode only
    fit = tm.mcca_cov(x, r=2, ortho="weight", control={"ortho": {"cnstr": 0}})
    G = kkt(x, fit).grad_constraints[1]
    assert G.shape[1] == 4
    assert np.all(G[[2, 3, 6, 7], :2] == 0)
    assert np.all(np.sum(G[:, :2] ** 2, axis=0) > 0.5)


def test_diagnostics_run_for_all_types_of_constraints():
    rng = np.random.default_rng(2)
    x = [rng.standard_normal((3, 3, 20)) for _ in range(2)]
    fits = [tm.mcca_cov(x, r=2), tm.mcca_cov(x, r=2, ortho="weight"),
            tm.mcca_cov(x, r=2, scope="global"),
            tm.mcca_cov(x, r=2, scope="global", ortho="weight"),
            tm.mcca_cor(x, r=2), tm.mcca_cor(x, r=2, ortho="weight")]
    for fit in fits:
        g = kkt(x, fit)
        H = hessian(x, fit, g)
        assert np.all(np.isfinite(g.residuals)) and np.all(np.isfinite(H.H))
        assert all(np.all(np.isfinite(a)) for a in H.projH)
        assert np.max(np.abs(H.H[:, :, 1] - H.H[:, :, 1].T)) < 1e-8


def test_diagnostics_follow_the_order_of_calculation():
    # Components are returned by decreasing objective value. A component is
    # subject to orthogonality constraints with those calculated before it.
    rng = np.random.default_rng(8)
    reordered = 0
    for _ in range(6):
        x = [rng.standard_normal((3, 3, 15)) for _ in range(2)]
        fits = [
            tm.mcca_cov(x, r=3, ortho="weight", init="random", tol=1e-12, rng=rng),
            tm.mcca_cov(x, r=3, scope="global", ortho="weight", init="random",
                        tol=1e-12, rng=rng),
            tm.mcca_cov(x, r=3, scope="global", ortho="score", init="random",
                        tol=1e-12, rng=rng),
            tm.mcca_cor(x, r=3, ortho="weight", init="random", tol=1e-12, rng=rng),
        ]
        for fit in fits:
            order = fit.call_args["comp_order"]
            reordered += not np.array_equal(order, np.arange(3))
            g = kkt(x, fit)
            assert np.max(np.abs(g.residuals)) < 1e-4 * np.max(np.abs(g.grad_objective))
            assert np.all(np.isfinite(hessian(x, fit, g).H))
            # One orthogonality constraint per earlier component, and per
            # dataset if the constraints are blockwise, plus scaling constraints
            nprev = np.array([np.sum(order < order[l]) for l in range(3)])
            per = 2 if fit.call_args["scope"] == "block" else 1
            assert [G.shape[1] for G in g.grad_constraints] == list(per * (nprev + 1))
    assert reordered >= 3
    # Fits made before the order was saved are handled as before
    fit.call_args["comp_order"] = None
    assert [G.shape[1] for G in kkt(x, fit).grad_constraints] == [2, 4, 6]


def test_numeric_vectors_are_datasets_with_a_single_feature():
    for vec in ([Z + 2 * U, np.vstack([2 * Z + U, U])],
                [np.vstack([2 * Z + U, U]), Z + 2 * U]):
        mat = [a.reshape(1, -1) if a.ndim == 1 else a for a in vec]
        fv = tm.mcca_cov(vec)
        fm = tm.mcca_cov(mat)
        gv = kkt(vec, fv)
        gm = kkt(mat, fm)
        assert np.allclose(gv.grad_objective, gm.grad_objective, rtol=1e-8, atol=1e-12)
        for a, b in zip(gv.multipliers, gm.multipliers):
            assert np.allclose(a, b, rtol=1e-8, atol=1e-12)
        assert np.allclose(gv.residuals, gm.residuals, rtol=1e-8, atol=1e-12)
        hv = hessian(vec, fv)
        hm = hessian(mat, fm)
        assert np.allclose(hv.H, hm.H, rtol=1e-8, atol=1e-12)
        assert hv.projH[0].shape == hm.projH[0].shape


def test_projected_hessian_has_the_dimension_of_the_feasible_directions():
    # No feasible direction: empty matrix
    for m in (2, 3, 4):
        x = [((i + 1) * Z).reshape(1, -1) for i in range(m)]
        assert hessian(x, tm.mcca_cov(x)).projH[0].shape == (0, 0)
    x = [np.vstack([Z, U]), (2 * Z).reshape(1, -1)]
    assert hessian(x, tm.mcca_cov(x)).projH[0].shape == (1, 1)
    # The dimension does not depend on the units of the datasets
    for m in (2, 3):
        for s in (1, 1e-6, 1e-9, 1e-11):
            x = [np.vstack([Z, U / 2]) for _ in range(m)]
            x[0] = s * x[0]
            if m == 3:
                x[1] = s * x[1]
            fit = tm.mcca_cor(x)
            assert hessian(x, fit).projH[0].shape[0] == m


# --------------------------------------- mathematical checks without R
# The functions are checked against the definitions: the gradients and the
# Hessian matrix are compared with finite differences of the objective and
# constraint functions, written here independently of the package.
# Tolerances of the finite differences, relative to the largest absolute
# value of the quantity: 1e-7 for the gradient of the objective, 1e-6 for
# the gradients of the constraints and for the Hessian matrix of the
# Lagrange function.


def flatten(v):
    """Vector of the canonical weights of one component (list of tensors)."""
    return np.concatenate([np.asarray(vk, dtype=float) for vi in v for vk in vi])


def unflatten(flat, p):
    """Inverse of :func:`flatten` for datasets of dimensions ``p``."""
    out, pos = [], 0
    for pi in p:
        vi = []
        for pk in pi:
            vi.append(flat[pos:pos + pk])
            pos += pk
        out.append(vi)
    return out


def centered_scores(x, v):
    """Centered canonical scores, array of shape (n, m)."""
    s = np.column_stack([tnsr_vec_prod(xi, vi, list(range(xi.ndim - 1)))
                         for xi, vi in zip(x, v)])
    return s - s.mean(axis=0)


def problem(x, fit, l):
    """Objective and constraint functions of component ``l`` of a fit.

    Returns the dimensions of the datasets, the objective function (half the
    weighted sum of covariances) and the list of constraint functions, in
    the order of the columns of ``grad_constraints``. All are functions of
    the vector of the canonical weights of the component. The constraint
    functions are: for scaling, half the squared norm of the canonical
    tensor (covariances) or half the variance of the scores (correlations);
    for orthogonality, the inner product of the canonical tensors, of the
    canonical vectors of a mode, or the covariance of the scores.
    """
    x = as_data_list(x)
    ca = fit.call_args
    m = len(x)
    n = x[0].shape[-1]
    p = [xi.shape[:-1] for xi in x]
    w = (ca["w"] + ca["w"].T) / 2
    order = ca.get("comp_order")
    order = np.arange(fit.v.shape[1]) if order is None else np.asarray(order)
    prev = [int(ll) for ll in np.flatnonzero(order < order[l])]
    score = fit.block_score
    gscore = fit.global_score
    objective, scope, ortho = ca["objective_type"], ca["scope"], ca["ortho_type"]

    def scores(flat):
        return centered_scores(x, unflatten(flat, p))

    def fobj(flat):
        s = scores(flat)
        return np.sum(w * (s.T @ s)) / n / 2

    def sqnorm(vi):
        return np.prod([np.sum(vk * vk) for vk in vi])

    def scaling(i):
        if objective == "cor":
            return lambda flat: np.sum(scores(flat)[:, i] ** 2) / n / 2
        return lambda flat: sqnorm(unflatten(flat, p)[i]) / 2

    cons = []
    if scope == "block" and ortho == "score":
        for ll in prev:
            for i in range(m):
                cons.append(lambda flat, i=i, ll=ll:
                            np.sum(scores(flat)[:, i] * score[:, i, ll]) / n)
        cons += [scaling(i) for i in range(m)]
    elif scope == "block":
        for ll in prev:
            for i in range(m):
                for k in ca["ortho_cnstr"][i, ll, l]:
                    cons.append(lambda flat, i=i, ll=ll, k=int(k):
                                np.sum(unflatten(flat, p)[i][k] * fit.v[i, ll][k]))
        cons += [scaling(i) for i in range(m)]
    else:
        for ll in prev:
            if ortho == "score":
                cons.append(lambda flat, ll=ll:
                            np.sum(scores(flat) * gscore[:, [ll]]) / n)
            else:
                cons.append(lambda flat, ll=ll: sum(
                    np.prod([np.sum(a * b) for a, b in zip(vi, fit.v[i, ll])])
                    for i, vi in enumerate(unflatten(flat, p))))
        cons.append(lambda flat: sum(sqnorm(vi) for vi in unflatten(flat, p)) / 2)
    return p, fobj, cons


def fd_gradient(f, z, h=1e-5):
    """Centered finite differences of a function of a vector."""
    out = np.empty(z.size)
    for a in range(z.size):
        e = np.zeros(z.size)
        e[a] = h
        out[a] = (f(z + e) - f(z - e)) / (2 * h)
    return out


def fd_hessian(f, z, h=2e-2):
    """Second-order finite differences with one step of extrapolation."""
    def second(step):
        q = z.size
        out = np.empty((q, q))
        for a in range(q):
            ea = np.zeros(q)
            ea[a] = step
            for b in range(a + 1):
                eb = np.zeros(q)
                eb[b] = step
                out[a, b] = out[b, a] = (
                    f(z + ea + eb) - f(z + ea - eb) - f(z - ea + eb) + f(z - ea - eb)
                ) / (4 * step * step)
        return out
    return (4 * second(h / 2) - second(h)) / 3


def check_definitions(x, fit, components=None, hess=True):
    """Compare kkt and hessian with finite differences of the definitions."""
    g = kkt(x, fit)
    H = hessian(x, fit, g).H
    r = fit.v.shape[1]
    for l in (range(r) if components is None else components):
        p, fobj, cons = problem(x, fit, l)
        z = flatten([fit.v[i, l] for i in range(fit.v.shape[0])])
        G = g.grad_constraints[l]
        lam = g.multipliers[l].reshape(-1, order="F")
        assert len(cons) == G.shape[1] == lam.size
        gscale = np.max(np.abs(g.grad_objective[:, l]))
        assert np.allclose(fd_gradient(fobj, z), g.grad_objective[:, l],
                           rtol=0, atol=1e-7 * gscale)
        for c, fc in enumerate(cons):
            cscale = max(np.max(np.abs(G[:, c])), 1e-300)
            assert np.allclose(fd_gradient(fc, z), G[:, c], rtol=0, atol=1e-6 * cscale)
        if not hess:
            continue

        def lagrange(flat):
            return fobj(flat) - sum(lc * fc(flat) for lc, fc in zip(lam, cons))

        Hl = H[:, :, l]
        assert np.allclose(fd_hessian(lagrange, z), Hl, rtol=0,
                           atol=1e-6 * np.max(np.abs(Hl)))
        assert np.allclose(Hl, Hl.T, rtol=0, atol=1e-12 * np.max(np.abs(Hl)))


def synthetic_fit(x, objective, scope, ortho, r, rng, w=None, comp_order=None,
                  method="cyclical"):
    """Fit made of random canonical weights that satisfy the scaling
    constraints (the orthogonality constraints do not hold: the formulas of
    the gradients and of the Hessian matrix do not depend on them)."""
    xs = as_data_list(x)
    m = len(xs)
    v = np.empty((m, r), dtype=object)
    for i in range(m):
        for l in range(r):
            v[i, l] = [rng.standard_normal(pk) for pk in xs[i].shape[:-1]]
    if objective == "cor":
        v = tm.scale_v(v, type="var", x=xs)
    else:
        v = tm.scale_v(v, scope=scope)
    score = tm.canon_scores(xs, v)
    if w is None:
        w = np.ones((m, m)) - (np.eye(m) if objective == "cov" else 0)
    cnstr = None
    if ortho == "weight" and scope == "block" and r > 1:
        cnstr = set_ortho_mode(xs, r, method=method)
    call_args = dict(objective_type=objective, r=r, w=np.asarray(w, dtype=float),
                     scope=scope, ortho_type=ortho, ortho_cnstr=cnstr,
                     comp_order=np.arange(r) if comp_order is None
                     else np.asarray(comp_order))
    return Bunch(v=v, block_score=score, global_score=score.mean(axis=1),
                 objective=np.zeros(r), iters=np.zeros(r, dtype=int),
                 call_args=call_args)


TYPES = [("cov", "block", "score"), ("cov", "block", "weight"),
         ("cov", "global", "score"), ("cov", "global", "weight"),
         ("cor", "block", "score"), ("cor", "block", "weight")]
WSYM = np.array([[1.0, 2.0, 0.5], [2.0, 0.0, 1.0], [0.5, 1.0, 2.0]])


@pytest.mark.parametrize("objective,scope,ortho", TYPES)
def test_gradients_and_hessian_match_finite_differences(objective, scope, ortho):
    # datasets of orders 1, 2 and 3 that are not centered, weights with
    # nonzero diagonal, components that are not in the order of calculation
    rng = np.random.default_rng(11)
    x = [rng.standard_normal((3, 12)) + 1.0, rng.standard_normal((2, 3, 12)),
         rng.standard_normal((2, 2, 3, 12)) - 2.0]
    fit = synthetic_fit(x, objective, scope, ortho, 3, rng, w=WSYM,
                        comp_order=[1, 2, 0])
    check_definitions(x, fit)


@pytest.mark.parametrize("objective,scope,ortho", TYPES)
def test_finite_differences_with_gaps_in_the_order_of_calculation(objective, scope, ortho):
    # as when the fitting functions drop components that are not feasible
    rng = np.random.default_rng(13)
    x = [rng.standard_normal((2, 2, 2, 2, 9)), rng.standard_normal((3, 9)),
         rng.standard_normal((2, 2, 9)), rng.standard_normal((2, 9))]
    fit = synthetic_fit(x, objective, scope, ortho, 3, rng, comp_order=[6, 1, 4],
                        method="maxdim")
    check_definitions(x, fit)
    ncol = [G.shape[1] for G in kkt(x, fit).grad_constraints]
    per = 4 if scope == "block" else 1
    assert ncol == [per * 3, per * 1, per * 2]


@pytest.mark.parametrize("objective,scope,ortho", TYPES)
def test_finite_differences_with_a_vector_dataset(objective, scope, ortho):
    rng = np.random.default_rng(5)
    x = [rng.standard_normal((2, 3, 10)), rng.standard_normal(10),
         rng.standard_normal((4, 10))]
    fit = synthetic_fit(x, objective, scope, ortho, 2, rng, method="alldim")
    check_definitions(x, fit)


@pytest.mark.parametrize("cid", REORDERED + ["cov V block score r3",
                                             "cov V2 global weight r3", "cor V r1"])
def test_fits_of_r_match_finite_differences(cid):
    case = CASES[cid]
    x = case_data(case)
    fit = fit_from_r(case["fit"])
    r = fit.v.shape[1]
    check_definitions(x, fit, hess=False)
    # Hessian matrix of the component calculated last
    last = int(np.argmax(fit.call_args["comp_order"]))
    check_definitions(x, fit, components=[last])
    assert 0 <= last < r


def test_gradient_of_objective_is_half_the_gradient_of_the_reported_value():
    rng = np.random.default_rng(3)
    x = [rng.standard_normal((4, 15)), rng.standard_normal((3, 2, 15)),
         rng.standard_normal((2, 3, 2, 15))]
    for objective, scope, ortho in TYPES:
        fit = synthetic_fit(x, objective, scope, ortho, 2, rng, w=WSYM)
        g = kkt(x, fit)
        full = tm.objective_gradient(x, fit.v, WSYM)
        for l in range(2):
            expected = flatten([full[i, l] for i in range(3)]) / 2
            assert np.allclose(g.grad_objective[:, l], expected, rtol=1e-10, atol=1e-12)


def converged_fits(rng):
    """Fits with a tight tolerance, for which the KKT equations hold: all
    types of constraints except orthogonality of the scores in each dataset
    (as in the tests of the R package)."""
    a = rng.standard_normal(30)
    b = rng.standard_normal(30)

    def block(*p):
        load1 = rng.standard_normal(p)
        load2 = rng.standard_normal(p)
        return (np.multiply.outer(load1, 2.0 * a) + np.multiply.outer(load2, b)
                + 0.5 * rng.standard_normal(p + (30,)))

    xcov = [block(4), block(3, 4), block(3, 3, 4)]
    common = rng.standard_normal(80)
    xcor = [0.1 * (rng.standard_normal(p + (80,)) + common)
            for p in ((4,), (3, 3), (5,))]
    opts = dict(r=3, tol=1e-13, maxit=5000)
    return [
        (xcov, tm.mcca_cov(xcov, ortho="weight", **opts)),
        (xcov, tm.mcca_cov(xcov, ortho="weight", w=WSYM, **opts)),
        (xcov, tm.mcca_cov(xcov, scope="global", ortho="weight", **opts)),
        (xcov, tm.mcca_cov(xcov, scope="global", ortho="score", **opts)),
        (xcor, tm.mcca_cor(xcor, ortho="weight", **opts)),
    ]


def test_gradient_of_lagrangian_vanishes_at_converged_solutions():
    for x, fit in converged_fits(np.random.default_rng(17)):
        g = kkt(x, fit)
        scale = np.max(np.abs(g.grad_objective))
        assert np.max(np.abs(g.residuals)) < 1e-5 * scale
        # first component: all the multipliers are those of scaling
        # constraints; at a solution the gradient of the objective is the
        # combination of the constraint gradients given by the multipliers
        lam = g.multipliers[0].reshape(-1, order="F")
        assert np.allclose(g.grad_constraints[0] @ lam, g.grad_objective[:, 0],
                           rtol=0, atol=1e-5 * scale)
        # second-order necessary condition for a maximizer
        h = hessian(x, fit, g)
        for l in range(fit.v.shape[1]):
            top = np.max(np.abs(h.H[:, :, l]))
            assert h.projH[l].shape[0] > 0
            assert np.max(eig(h.projH[l])) < 1e-6 * top


def test_multipliers_of_scaling_constraints_at_a_solution():
    # Sum of covariances, one component: the canonical weights of each
    # dataset are scaled to norm 1 and the objective is homogeneous of
    # degree 1 in each canonical vector, so that the multiplier of dataset i
    # is the part of the objective that involves dataset i:
    # sum_j w_ij cov(score_i, score_j)
    for x, fit in converged_fits(np.random.default_rng(23))[:2]:
        g = kkt(x, fit)
        n = x[0].shape[-1]
        w = fit.call_args["w"]
        s = fit.block_score[:, :, 0]
        lam = g.multipliers[0].reshape(-1, order="F")[-3:]
        assert np.allclose(lam, np.sum(w * (s.T @ s), axis=1) / n, rtol=1e-6)
        # the multipliers add up to the reported objective value
        assert np.isclose(np.sum(lam), fit.objective[0], rtol=1e-6)


def test_projected_hessian_is_the_restriction_to_the_feasible_directions():
    rng = np.random.default_rng(29)
    x = [rng.standard_normal((4, 20)), rng.standard_normal((3, 3, 20)),
         rng.standard_normal((2, 3, 3, 20))]
    for objective, scope, ortho in TYPES:
        fit = synthetic_fit(x, objective, scope, ortho, 3, rng)
        g = kkt(x, fit)
        h = hessian(x, fit, g)
        for l in range(3):
            G = g.grad_constraints[l]
            H = h.H[:, :, l]
            rank = np.linalg.matrix_rank(G)
            q = G.shape[0] - rank
            assert h.projH[l].shape == (q, q)
            # eigenvalues of the restriction of H to the null space of G'
            null = sla.null_space(G.T)
            assert null.shape[1] == q
            assert np.allclose(eig(h.projH[l]), eig(null.T @ H @ null), rtol=0,
                               atol=1e-10 * np.max(np.abs(H)))
            # trace: H minus its part on the space of the constraint gradients
            range_basis = sla.orth(G)
            assert np.isclose(np.trace(h.projH[l]),
                              np.trace(H) - np.trace(range_basis.T @ H @ range_basis),
                              rtol=0, atol=1e-10 * np.max(np.abs(H)))


def test_projection_ignores_dependent_and_rescaled_constraint_gradients():
    rng = np.random.default_rng(31)
    x = [rng.standard_normal((4, 20)), rng.standard_normal((3, 3, 20))]
    for objective, scope, ortho in TYPES:
        fit = synthetic_fit(x, objective, scope, ortho, 2, rng)
        g = kkt(x, fit)
        h = hessian(x, fit, g)
        g2 = Bunch(g)
        g2.grad_constraints = []
        for G in g.grad_constraints:
            nc = G.shape[1]
            extra = [1e9 * G[:, 0], G @ rng.standard_normal(nc), np.zeros(G.shape[0]),
                     1e-9 * G[:, nc - 1]]
            # columns in another order and in other units
            cols = np.column_stack([G * 10.0 ** rng.integers(-9, 9, nc)] + extra)
            g2.grad_constraints.append(cols[:, rng.permutation(cols.shape[1])])
        h2 = hessian(x, fit, g2)
        assert np.array_equal(h2.H, h.H)
        for a, b, H in zip(h2.projH, h.projH, np.moveaxis(h.H, 2, 0)):
            assert a.shape == b.shape and a.shape[0] > 0
            assert np.allclose(eig(a), eig(b), rtol=0, atol=1e-9 * np.max(np.abs(H)))
    # no constraint gradient at all: the whole space
    g2.grad_constraints = [np.zeros((G.shape[0], 2)) for G in g.grad_constraints]
    h2 = hessian(x, fit, g2)
    for l in range(2):
        assert h2.projH[l].shape == h.H.shape[:2]
        assert np.allclose(eig(h2.projH[l]), eig(h.H[:, :, l]), rtol=0,
                           atol=1e-10 * np.max(np.abs(h.H)))


def test_results_follow_a_permutation_of_the_components():
    # Returning the components in another order changes the order of the
    # results and nothing else
    for cid in ("cov A block weight 3", "cov A global weight 3", "cov A global score 3",
                "cov A block score 3", "cor G weight 3", "cor G score 3"):
        case = CASES[cid]
        x = case_data(case)
        fit = fit_from_r(case["fit"])
        g = kkt(x, fit)
        h = hessian(x, fit, g)
        for perm in ([2, 0, 1], [1, 0, 2], [2, 1, 0]):
            new = fit_from_r(case["fit"])
            new.v = fit.v[:, perm]
            new.block_score = fit.block_score[:, :, perm]
            new.global_score = fit.global_score[:, perm]
            new.call_args["comp_order"] = fit.call_args["comp_order"][perm]
            oc = fit.call_args["ortho_cnstr"]
            if oc is not None and oc.ndim == 3:
                new.call_args["ortho_cnstr"] = oc[:, perm, :][:, :, perm]
            g2 = kkt(x, new)
            h2 = hessian(x, new, g2)
            scale = np.max(np.abs(g.grad_objective))
            for j, l in enumerate(perm):
                assert np.allclose(g2.grad_objective[:, j], g.grad_objective[:, l],
                                   rtol=0, atol=1e-12 * scale)
                assert np.allclose(g2.residuals[:, j], g.residuals[:, l],
                                   rtol=0, atol=1e-10 * scale)
                # same constraints, possibly in another order
                G, G2 = g.grad_constraints[l], g2.grad_constraints[j]
                assert G.shape == G2.shape
                assert np.allclose(G2 @ G2.T, G @ G.T, rtol=0,
                                   atol=1e-10 * np.max(np.abs(G @ G.T)))
                top = np.max(np.abs(h.H[:, :, l]))
                assert np.allclose(h2.H[:, :, j], h.H[:, :, l], rtol=0, atol=1e-9 * top)
                assert np.allclose(eig(h2.projH[j]), eig(h.projH[l]), rtol=0,
                                   atol=1e-9 * top)


def test_constants_added_to_the_data_change_nothing():
    for cid in ("cov A block score 3", "cov A global weight 3", "cor G score 2",
                "cor G weight 2", "cov V block score r3"):
        case = CASES[cid]
        x = case_data(case)
        fit = fit_from_r(case["fit"])
        shifted = []
        for i, xi in enumerate(x):
            if xi.ndim == 1:
                shifted.append(xi + 0.7)
            else:
                cst = np.arange(1, np.prod(xi.shape[:-1]) + 1).reshape(xi.shape[:-1])
                shifted.append(xi + 0.3 * (i + 1) * cst[..., None])
        g, g2 = kkt(x, fit), kkt(shifted, fit)
        scale = np.max(np.abs(g.grad_objective))
        assert np.allclose(g2.grad_objective, g.grad_objective, rtol=0, atol=1e-10 * scale)
        assert np.allclose(g2.residuals, g.residuals, rtol=0, atol=1e-10 * scale)
        for a, b in zip(g2.multipliers, g.multipliers):
            assert np.allclose(a, b, rtol=0, atol=1e-8 * np.max(np.abs(b)))
        h, h2 = hessian(x, fit), hessian(shifted, fit)
        assert np.allclose(h2.H, h.H, rtol=0, atol=1e-8 * np.max(np.abs(h.H)))


def test_a_vector_is_a_dataset_with_one_variable():
    for cid in ("cov V block score r3", "cov V2 global weight r3", "cor V2 r1"):
        case = CASES[cid]
        x = case_data(case)
        assert any(xi.ndim == 1 for xi in x)
        mat = [xi.reshape(1, -1) if xi.ndim == 1 else xi for xi in x]
        fit = fit_from_r(case["fit"])
        g, gm = kkt(x, fit), kkt(mat, fit)
        assert np.array_equal(g.grad_objective, gm.grad_objective)
        assert np.array_equal(g.residuals, gm.residuals)
        assert np.array_equal(hessian(x, fit).H, hessian(mat, fit).H)
        assert np.array_equal(hessian(x, fit, g).H, hessian(mat, fit, g).H)


def test_returned_objects():
    case = CASES["cov A block score 3"]
    x = case_data(case)
    fit = fit_from_r(case["fit"])
    g = kkt(x, fit)
    assert isinstance(g, Bunch)
    assert list(g) == ["grad_objective", "grad_constraints", "multipliers", "residuals"]
    assert isinstance(g.grad_constraints, list) and isinstance(g.multipliers, list)
    assert g.grad_objective is g["grad_objective"]
    h = hessian(x, fit)
    assert isinstance(h, Bunch) and list(h) == ["H", "projH"]
    assert isinstance(h.projH, list) and h.H.shape == (21, 21, 3)
    # the arguments are not modified
    before = fit_from_r(case["fit"])
    x0 = [xi.copy() for xi in x]
    kkt(x, fit)
    hessian(x, fit, g)
    assert all(np.array_equal(a, b) for a, b in zip(x, x0))
    assert np.array_equal(fit.block_score, before.block_score)
    assert all(np.array_equal(a, b) for i in range(3) for l in range(3)
               for a, b in zip(fit.v[i, l], before.v[i, l]))
    assert np.array_equal(fit.call_args["comp_order"], before.call_args["comp_order"])


def test_errors():
    case = CASES["cov A block score 2"]
    x = case_data(case)
    fit = fit_from_r(case["fit"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kkt(x, fit)
        hessian(x, fit)
    # the data do not match the fit
    with pytest.raises(ValueError):
        kkt(x[:2], fit)
    with pytest.raises(ValueError):
        kkt([x[0], x[2], x[1]], fit)
    with pytest.raises(ValueError):
        kkt([xi[..., :30] for xi in x], fit)
    with pytest.raises(ValueError):
        hessian(x[:2], fit)
    bad = [x[0], x[1], x[2].copy()]
    bad[2][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        kkt(bad, fit)
    # the order of calculation does not match the number of components
    wrong = fit_from_r(case["fit"])
    wrong.call_args["comp_order"] = np.array([0, 1, 2])
    with pytest.raises(ValueError):
        kkt(x, wrong)
    with pytest.raises(ValueError):
        hessian(x, wrong, kkt(x, fit))
    # objective weights that are not a matrix
    wrong = fit_from_r(case["fit"])
    wrong.call_args["w"] = 1.0
    with pytest.raises(ValueError):
        kkt(x, wrong)
    # gradients or canonical weights that lack a component
    g = kkt(x, fit)
    short = Bunch(g)
    short.grad_constraints = g.grad_constraints[:1]
    short.multipliers = g.multipliers[:1]
    with pytest.raises(ValueError):
        hessian(x, fit, short)
    wrong = fit_from_r(case["fit"])
    wrong.call_args["r"] = 3
    wrong.call_args["comp_order"] = np.array([0, 1, 2])
    with pytest.raises(ValueError):
        hessian(x, wrong, Bunch(g, grad_constraints=g.grad_constraints * 2,
                                multipliers=g.multipliers * 2))
    # a fit given as a plain dictionary is accepted
    plain = dict(fit)
    assert np.array_equal(kkt(x, plain).residuals, g.residuals)
    assert np.array_equal(hessian(x, plain).H, hessian(x, fit).H)
