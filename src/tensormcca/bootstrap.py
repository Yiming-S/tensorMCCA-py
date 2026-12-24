"""Bootstrap for tensor multiple canonical correlation analysis: bootstrap
distributions and confidence intervals."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
from scipy.stats import norm

from ._utils import (
    Bunch,
    as_data_list,
    as_rng,
    match_arg,
    new_vmat,
    qr_range,
    to_vmat,
    unfold_last,
)
from .mcca import mcca_cor, mcca_cov
from .tensor import outer_prod_nodim

__all__ = ["mcca_boot", "mcca_boot_ci"]

_TARGETS = ("v", "score.cov", "noise.cov", "score.cor", "noise.cor")
_CI_TYPES = ("basic", "normal", "normal-debiased", "percentile")
# Correlations can be undefined (NaN): see function 'build_cor_ci'.
_COR_TARGETS = ("block_score_cor", "global_score_cor", "noise_cor")


# ---------------------------------------------------------------------------
# Small counterparts of R functions
# ---------------------------------------------------------------------------


def _match_options(values, choices, sep):
    """Match option names as R's ``pmatch``: exact name or unique prefix.

    The character ``sep`` of the R names may be written as an underscore.
    Returns the matched names without repetition, in the order given, or
    ``None`` if a value is not a string or has no unique match.
    """
    if isinstance(values, str):
        values = [values]
    try:
        values = list(values)
    except TypeError:
        return None
    out = []
    for val in values:
        if not isinstance(val, str) or val == "":
            return None
        val = val.replace("_", sep)
        if val in choices:
            hit = val
        else:
            hits = [c for c in choices if c.startswith(val)]
            if len(hits) != 1:
                return None
            hit = hits[0]
        if hit not in out:
            out.append(hit)
    return out


def _cov_types(type):
    """Check the argument 'type' of the covariance helpers."""
    if isinstance(type, str):
        type = [type]
    type = [t for t in ("cov", "cor") if t in list(type)]
    if len(type) == 0:
        raise ValueError(
            "Please specify 'type' as 'cov', 'cor', or both these values."
        )
    return type


def _lower_tri(k, diag):
    """Row and column indices of the lower triangle of a ``k x k`` matrix,
    column by column (the order of R's ``lower.tri``)."""
    col, row = np.triu_indices(k, 0 if diag else 1)
    return row, col


def _center_columns(x):
    """Center the columns of a matrix (mean refined in a second pass, as in
    R's ``cov`` and ``cor``, so that constant columns become exactly zero)."""
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        mean = x.mean(axis=0)
        mean = mean + (x - mean).mean(axis=0)
        return x - mean


def _cov(x, y=None):
    """Covariance matrix of the columns of ``x``, or between the columns of
    ``x`` and those of ``y`` (denominator ``n - 1``), as R's ``cov``."""
    xc = _center_columns(x)
    yc = xc if y is None else _center_columns(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (xc.T @ yc) / (xc.shape[0] - 1)


def _cor(x):
    """Correlation matrix of the columns of ``x``, as R's ``cor``: the
    correlations of a constant column are NaN (with a warning)."""
    xc = _center_columns(x)
    sd = np.sqrt(np.sum(xc * xc, axis=0))
    zero = ~(sd > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (xc.T @ xc) / np.outer(sd, sd)
    out = np.clip(out, -1.0, 1.0)
    if np.any(zero):
        warnings.warn("The standard deviation is zero: the corresponding "
                      "correlations are NaN.", RuntimeWarning, stacklevel=2)
        out[zero, :] = np.nan
        out[:, zero] = np.nan
    np.fill_diagonal(out, 1.0)
    return out


def _cov2cor(v):
    """Scale a covariance matrix into a correlation matrix, as R's
    ``cov2cor``: the correlations of a variable whose variance is not
    positive are NaN (with a warning)."""
    v = np.asarray(v, dtype=float)
    d = np.diag(v)
    pos = ~np.isnan(d) & (d > 0)
    scale = np.full(d.shape, np.nan)
    scale[pos] = np.sqrt(1.0 / d[pos])
    if not np.all(pos) or not np.all(np.isfinite(scale)):
        warnings.warn("The covariance matrix has non-positive or missing "
                      "diagonal entries: the corresponding correlations are "
                      "NaN.", RuntimeWarning, stacklevel=2)
    with np.errstate(invalid="ignore"):
        out = (scale[:, None] * v) * scale[None, :]
    np.fill_diagonal(out, 1.0)
    return out


def _ginv(a):
    """Moore-Penrose inverse, as ``MASS::ginv``: the singular values below
    ``sqrt(eps)`` times the largest one are discarded."""
    return np.linalg.pinv(np.asarray(a, dtype=float),
                          rcond=np.sqrt(np.finfo(float).eps))


def _weight_columns(v, i):
    """Matrix whose columns are the vectorized canonical tensors of dataset
    ``i`` (one column per component, column-major order)."""
    return np.column_stack(
        [outer_prod_nodim(v[i, l]) for l in range(v.shape[1])]
    )


# ---------------------------------------------------------------------------
# Main function for the bootstrap
# ---------------------------------------------------------------------------


def mcca_boot(x, object, target=("v", "score.cov", "noise.cov", "score.cor",
                                 "noise.cor"),
              resample="data", nboot=100, n_jobs=None, control=None, rng=None):
    """Bootstrap multiple canonical correlation analysis.

    Calculates bootstrap distributions of the canonical weights, of the
    covariance or correlation matrices of the canonical scores, and of the
    covariance or correlation matrices of the noise.

    Parameters
    ----------
    x : list of array_like
        The ``m`` datasets. The last axis of each array indexes the
        individuals (same number ``n`` in all datasets). A one-dimensional
        array is a dataset with a single variable.
    object : Bunch
        The result of fitting :func:`mcca_cor` or :func:`mcca_cov` to ``x``.
    target : str or sequence of str
        Any nonempty subset of ``"v"``, ``"score.cov"``, ``"noise.cov"``,
        ``"score.cor"`` and ``"noise.cor"``. Unambiguous prefixes are
        accepted, and the dot can be written as an underscore
        (``"score_cov"``).
    resample : {"data", "residuals"}
        ``"data"``: the individuals are resampled. ``"residuals"``: the
        residuals of the fit are resampled and added to the fitted values,
        which are retained.
    nboot : int
        Number of bootstrap replicates (positive).
    n_jobs : int, optional
        Number of processes. ``None`` or ``1``: the replicates are calculated
        one after the other. Any other value is passed to
        ``joblib.Parallel`` (the package ``joblib`` is then required). The
        result does not depend on ``n_jobs``.
    control : dict, optional
        Options. ``"errorhandling"``: ``"stop"`` (default), ``"remove"`` or
        ``"pass"`` (see the Notes). ``"unbiased_score_cov"`` and
        ``"unbiased_noise_cov"``: booleans that select the corrections of
        the covariances described in the Notes (both ``True`` by default).
        The R names ``".errorhandling"``, ``"unbiased.score.cov"`` and
        ``"unbiased.noise.cov"`` are also accepted.
    rng : None, int or numpy.random.Generator
        Random number generator or seed. Each replicate uses its own
        generator, spawned from this one before the replicates are
        calculated: it draws the resampling indices, then it is passed to
        the fitting function.

    Returns
    -------
    Bunch
        ``bootstrap``: list of the bootstrap estimates, one ``Bunch`` per
        replicate, subject to the error-handling option.
        ``original``: ``Bunch`` of the corresponding estimates for the
        fitted object.

        According to ``target``, the estimates are the items

        * ``v``: canonical weights, object array of shape ``(m, r)``;
        * ``block_score_cov``: array of shape ``(m (m + 1) / 2, r)``; column
          ``l`` is the packed covariance matrix of the block scores of
          component ``l`` (covariances between the ``m`` datasets);
        * ``global_score_cov``: packed covariance matrix of the global scores
          (between the ``r`` components), array of length ``r (r + 1) / 2``;
        * ``block_score_cor``: array of shape ``(m (m - 1) / 2, r)``, packed
          correlation matrices of the block scores;
        * ``global_score_cor``: packed correlation matrix of the global
          scores, array of length ``r (r - 1) / 2``;
        * ``noise_cov``: list of ``m`` arrays, the packed noise covariance
          matrix of each dataset (between its variables, vectorized in
          column-major order), of length ``p (p + 1) / 2`` for ``p``
          variables;
        * ``noise_cor``: list of ``m`` arrays of length ``p (p - 1) / 2``,
          the packed noise correlation matrices.

        Packed matrices hold the lower triangle column by column, as in R. A
        packed covariance matrix ``S`` of order ``k`` includes the diagonal:
        ``S[0, 0], S[1, 0], ..., S[k-1, 0], S[1, 1], S[2, 1], ...``, that is
        ``S[j, i]`` for ``i, j = numpy.triu_indices(k)``. A packed
        correlation matrix leaves the diagonal out:
        ``S[1, 0], S[2, 0], ..., S[k-1, 0], S[2, 1], ...``, that is
        ``S[j, i]`` for ``i, j = numpy.triu_indices(k, 1)``.

    Warns
    -----
    UserWarning
        If the corrected covariance matrix of the global scores is not
        positive semidefinite for the original sample or for some replicates.
        The message gives the positions of these replicates in ``bootstrap``
        (numbered from 0).
    RuntimeWarning
        If a correlation is undefined because a variance is not positive
        (corrected noise variance of a variable, variance of a constant
        score or residual). This correlation is NaN.

    Notes
    -----
    Each replicate uses one vector of indices of individuals, common to all
    datasets. For the resampling of residuals, the same indices are applied
    to the residuals of each dataset and the resampled residuals are added
    to the fitted values. The refits use the options of the original fit,
    including the initial weights when these were given explicitly.

    The signs of the canonical weights are not identified: a fit is
    unchanged if, for a given component, the signs are flipped in all
    datasets that are linked by nonzero objective weights (in all datasets
    if the scaling constraints are global). For each component and each such
    group of datasets, the sign of a bootstrap replicate is chosen so that
    the inner product between its stacked weight tensors and the original
    ones is nonnegative. With the default objective weights, all datasets
    are linked and there is one common sign per component. If the inner
    product is exactly zero, for example for a dataset with zero canonical
    weights, the signs are left as fitted. The canonical scores are changed
    accordingly before their covariances and correlations are calculated.
    The components keep the order of the fit; they are not matched with
    those of the original fit in any other way.

    With ``unbiased_noise_cov=True``, the noise covariance of a dataset is
    its sample covariance minus the covariance of its signal part,
    ``L S L'``, where the columns of ``L`` are the loadings of the dataset
    (one per component) and ``S`` is the covariance matrix of the factors.
    For fits from :func:`mcca_cov`, the loadings are the canonical weights
    and the factors are fitted to each dataset by least squares. For fits
    from :func:`mcca_cor`, the factors are the canonical scores and the
    loadings are obtained by regressing each dataset on its scores. In both
    cases, ``S`` is the average of the covariance matrices between the
    factors of distinct datasets, which assumes that the noise is
    uncorrelated across datasets. Datasets with zero canonical weights are
    left out of this average. The result does not depend on the scale of
    the canonical weights, and it is not guaranteed to be positive
    semidefinite in small samples. With ``unbiased_noise_cov=False``, the
    covariance of the residuals of the fit is used instead.

    With ``unbiased_score_cov=True``, the covariance matrix of the global
    scores is corrected for the noise in the block scores. The corrected
    matrix may fail to be positive semidefinite, in which case the
    associated correlations are not meaningful. They are reported as NaN and
    a warning identifies the samples concerned (original sample and
    bootstrap replicates). See :func:`mcca_boot_ci` for their treatment in
    confidence intervals.

    Error handling (``control["errorhandling"]``): with ``"stop"``, the
    first failed replicate raises its exception. With ``"remove"``, failed
    replicates are omitted, so the list ``bootstrap`` can be shorter than
    ``nboot`` and even empty. With ``"pass"``, the exceptions stay in the
    list in place of the estimates. Inspect or remove failed replicates
    before calculating confidence intervals.

    Examples
    --------
    >>> import numpy as np
    >>> from tensormcca import mcca_cov
    >>> from tensormcca.bootstrap import mcca_boot
    >>> rng = np.random.default_rng(42)
    >>> signal = rng.standard_normal(40)
    >>> x = [rng.standard_normal((3, 40)) + signal for _ in range(2)]
    >>> fit = mcca_cov(x, init="svd", maxit=40)
    >>> boot = mcca_boot(x, fit, target=["v", "score.cov"], nboot=4, rng=1)
    >>> residual_boot = mcca_boot(x, fit, target="v", resample="residuals",
    ...                           nboot=4, rng=1)
    >>> len(boot.bootstrap), len(residual_boot.bootstrap)
    (4, 4)
    >>> boot.bootstrap[0].block_score_cov.shape
    (3, 1)
    """
    # Determine bootstrap targets
    target = _match_options(_TARGETS if target is None else target, _TARGETS, ".")
    if not target:
        raise ValueError("Please specify at least one valid bootstrap target.")
    if isinstance(nboot, (bool, np.bool_)) or not isinstance(
            nboot, (int, float, np.integer, np.floating)):
        raise TypeError("'nboot' must be a positive integer.")
    if not np.isfinite(nboot) or nboot < 1 or nboot != np.floor(nboot):
        raise ValueError("'nboot' must be a positive integer.")
    nboot = int(nboot)

    # Match other arguments
    resample = match_arg(resample, ("data", "residuals"), "resample")
    control = {} if control is None else control
    if not isinstance(control, Mapping):
        raise TypeError("'control' must be a dict.")

    def option(*names):
        for name in names:
            if name in control:
                return control[name]
        return None

    errorhandling = match_arg(option("errorhandling", ".errorhandling"),
                              ("stop", "remove", "pass"), "errorhandling")
    unbiased = option("unbiased_score_cov", "unbiased.score.cov")
    unbiased_score_cov = True if unbiased is None else bool(unbiased)
    unbiased = option("unbiased_noise_cov", "unbiased.noise.cov")
    unbiased_noise_cov = True if unbiased is None else bool(unbiased)

    # Determine if bootstrap should be computed in parallel
    parallel = not (n_jobs is None or n_jobs == 1)
    if parallel:
        try:
            from joblib import Parallel, delayed
        except ImportError as err:
            raise ImportError(
                "The package 'joblib' is required for parallel execution. "
                "Install it or use 'n_jobs=None' to run sequentially."
            ) from err

    # Numeric vectors are datasets with a single feature
    x = as_data_list(x)

    # Data dimensions
    m = len(x)
    dimx = [xi.shape for xi in x]

    # Type of maximization in fitted object
    v, _ = to_vmat(object["v"])
    call_args = object["call_args"]

    # Prepare resampling in case of residual-based bootstrap
    if resample == "data":
        xx = x
    else:  # resample == "residuals"
        resid = calculate_residuals(x, object, matrix_out=True)
        fitted = [unfold_last(x[i]) - resid[i] for i in range(m)]
        xx = Bunch(fitted=fitted, resid=resid, dimx=dimx)

    # One random number generator per replicate, so that the result does
    # not depend on the way the replicates are dispatched
    children = as_rng(rng).spawn(nboot)

    # Perform bootstrap in parallel or sequentially
    catch = errorhandling != "stop"
    args = (xx, resample, target, call_args, unbiased_score_cov,
            unbiased_noise_cov, v)
    if parallel:
        boot_out = Parallel(n_jobs=n_jobs)(
            delayed(_replicate)(args, children[b], catch) for b in range(nboot)
        )
        boot_out = list(boot_out)
    else:
        boot_out = [_replicate(args, children[b], catch) for b in range(nboot)]
    if errorhandling == "remove":
        boot_out = [obj for obj in boot_out if not isinstance(obj, BaseException)]

    # Estimate inference targets from original data
    mcca_out = Bunch()
    if "v" in target:
        mcca_out["v"] = object["v"]
    score_target = [t for t in ("cov", "cor") if "score." + t in target]
    if score_target:
        mcca_out.update(calculate_score_cov(object, score_target,
                                            unbiased_score_cov, matrix_out=False))
    noise_target = [t for t in ("cov", "cor") if "noise." + t in target]
    if noise_target:
        mcca_out.update(calculate_noise_cov(x, object, noise_target,
                                            unbiased_noise_cov, matrix_out=False))

    # Report the samples for which the corrected correlations between
    # global scores are not available (the R function also gives this
    # warning for uncorrected correlations that are undefined, which the
    # message does not describe)
    if "score.cor" in target and unbiased_score_cov:

        def test(obj):
            return (not isinstance(obj, BaseException)
                    and bool(np.any(np.isnan(obj["global_score_cor"]))))

        na_orig = test(mcca_out)
        na_boot = [b for b, obj in enumerate(boot_out) if test(obj)]
        if na_orig or na_boot:
            msg = []
            if na_orig:
                msg.append("the original sample")
            if na_boot:
                msg.append(
                    f"{len(na_boot)} of {len(boot_out)} bootstrap replicates ("
                    + ", ".join(str(b) for b in na_boot[:10])
                    + (", ..." if len(na_boot) > 10 else "") + ")"
                )
            warnings.warn(
                "The corrected covariance matrix of the global scores "
                "is not positive semidefinite for " + " and ".join(msg)
                + ". The corresponding correlations are reported as NaN. "
                "Uncorrected correlations can be obtained with "
                "'control={\"unbiased_score_cov\": False}'.",
                stacklevel=2,
            )

    return Bunch(bootstrap=boot_out, original=mcca_out)


def _replicate(args, rng, catch):
    """One bootstrap replicate; a failure is returned as an exception if
    ``catch`` is true and raised otherwise."""
    if not catch:
        return mcca_boot_single(*args, rng=rng)
    try:
        return mcca_boot_single(*args, rng=rng)
    except Exception as err:  # noqa: BLE001 (any failure of the refit)
        return err


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def calculate_score_cov(object, type=("cov", "cor"), unbiased=True,
                        matrix_out=True):
    """Covariance and correlation matrices of the canonical scores.

    Returns a ``Bunch`` with the items ``block_score_cov`` (shape
    ``(m, m, r)``) and ``global_score_cov`` (``(r, r)``) if ``"cov"`` is in
    ``type``, ``block_score_cor`` and ``global_score_cor`` if ``"cor"`` is in
    ``type``. With ``matrix_out=False`` the matrices are packed: lower
    triangle, column by column, with the diagonal for covariances and
    without it for correlations (see :func:`mcca_boot`).
    """
    type = _cov_types(type)
    out = Bunch()
    block_score = np.asarray(object["block_score"], dtype=float)
    n, m, r = block_score.shape
    global_score = np.asarray(object["global_score"], dtype=float).reshape(n, r)

    # Covariance matrix of the global scores corrected for the noise in the
    # block scores: average of the covariance matrices between the scores of
    # distinct datasets. This is equal to (m cov(global scores) - mean of the
    # covariance matrices of block scores) / (m - 1), without the loss of
    # accuracy of the subtraction when datasets have very different scales.
    def cross_score_cov():
        acc = np.zeros((r, r))
        for i in range(m):
            for j in range(m):
                if j != i:
                    acc = acc + _cov(block_score[:, i, :], block_score[:, j, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            return (acc + acc.T) / (2 * m * (m - 1))

    if "cov" in type:
        block_score_cov = np.stack(
            [_cov(block_score[:, :, l]) for l in range(r)], axis=2
        )
        global_score_cov = cross_score_cov() if unbiased else _cov(global_score)
        if matrix_out:
            out["block_score_cov"] = block_score_cov
            out["global_score_cov"] = global_score_cov
        else:
            row, col = _lower_tri(m, True)
            out["block_score_cov"] = block_score_cov[row, col, :]
            row, col = _lower_tri(r, True)
            out["global_score_cov"] = global_score_cov[row, col]
    if "cor" in type:
        if "cov" in type:
            block_score_cor = np.stack(
                [_cov2cor(block_score_cov[:, :, l]) for l in range(r)], axis=2
            )
            global_score_cor = (cov2cor_psd(global_score_cov) if unbiased
                                else _cov2cor(global_score_cov))
        else:
            block_score_cor = np.stack(
                [_cor(block_score[:, :, l]) for l in range(r)], axis=2
            )
            global_score_cor = (cov2cor_psd(cross_score_cov()) if unbiased
                                else _cor(global_score))
        if matrix_out:
            out["block_score_cor"] = block_score_cor
            out["global_score_cor"] = global_score_cor
        else:
            row, col = _lower_tri(m, False)
            out["block_score_cor"] = block_score_cor[row, col, :]
            row, col = _lower_tri(r, False)
            out["global_score_cor"] = global_score_cor[row, col]
    return out


def calculate_residuals(x, object, matrix_out=False):
    """Residuals of the datasets after removing the fitted components.

    For a fit that maximizes covariances with block constraints and
    orthogonal weights, the fitted part of a dataset is the sum over the
    components of (canonical tensor) x (canonical scores). Otherwise the data
    of each individual are projected on the orthogonal complement of the
    space spanned by the canonical tensors of the dataset.

    Returns a list of arrays with the shapes of the datasets, or of matrices
    of shape ``(number of variables, n)`` (variables vectorized in
    column-major order) if ``matrix_out`` is true.
    """
    x = as_data_list(x)
    m = len(x)
    n = x[0].shape[-1]
    v, _ = to_vmat(object["v"])
    r = v.shape[1]
    call_args = object["call_args"]
    test = (call_args["objective_type"] == "cov"
            and call_args["scope"] == "block"
            and call_args["ortho_type"] == "weight")
    if test:
        block_score = np.asarray(object["block_score"], dtype=float)
    resid = []
    for i in range(m):
        ri = unfold_last(x[i])
        vi = _weight_columns(v, i)
        if test:
            score = block_score[:, i, :].reshape(n, r)
        else:
            vi, _ = qr_range(vi)
            score = ri.T @ vi
        ri = ri - vi @ score.T
        if not matrix_out:
            ri = ri.reshape(x[i].shape, order="F")
        resid.append(ri)
    return resid


def calculate_noise_cov(x, object, type=("cov", "cor"), unbiased=True,
                        matrix_out=True):
    """Covariance and correlation matrices of the noise of each dataset.

    Returns a ``Bunch`` with the items ``noise_cov`` and/or ``noise_cor``
    (according to ``type``), each a list of ``m`` matrices between the
    variables of a dataset (vectorized in column-major order). With
    ``matrix_out=False`` the matrices are packed: lower triangle, column by
    column, with the diagonal for covariances and without it for
    correlations (see :func:`mcca_boot`).
    """
    type = _cov_types(type)
    x = as_data_list(x)
    out = Bunch()
    m = len(x)
    n = x[0].shape[-1]
    v, _ = to_vmat(object["v"])
    r = v.shape[1]
    pp = [xi.size // n for xi in x]
    if unbiased:
        # The noise covariance of a dataset is its covariance minus that of
        # its signal part. The latter is L S L^T with L the loadings of the
        # dataset and S the covariance matrix of the factors. Assuming that
        # the noise is uncorrelated across datasets, S is estimated by
        # averaging the covariances of estimated factors over all pairs of
        # distinct datasets.
        xmat = []
        loadings = []
        factors = np.zeros((n, m, r))
        nonzero = np.zeros((m, r), dtype=bool)
        for i in range(m):
            xi = unfold_last(x[i])
            xi = xi - xi.mean(axis=1, keepdims=True)
            vi = _weight_columns(v, i)
            nonzero[i, :] = np.sum(vi * vi, axis=0) > 0
            if object["call_args"]["objective_type"] == "cov":
                # Model x(i,t) = sum(l=1:r) s(t,l) v(i,l) + e(i,t): the
                # canonical weights are the loadings, the factors are fitted
                # by least squares
                loadings.append(vi)
                factors[:, i, :] = (xi.T @ vi) @ _ginv(vi.T @ vi)
            else:
                # The canonical weights map the data to the factors
                # (= scores), the loadings are obtained by regressing the
                # data on the factors
                fi = xi.T @ vi
                factors[:, i, :] = fi
                loadings.append((xi @ fi) @ _ginv(fi.T @ fi))
            xmat.append(xi)
        factor_cov = np.zeros((r, r))
        npairs = np.zeros((r, r))
        for i in range(m):
            for j in range(m):
                if j == i:
                    continue
                mask = np.outer(nonzero[i, :], nonzero[j, :]).astype(float)
                factor_cov = factor_cov + mask * _cov(factors[:, i, :],
                                                      factors[:, j, :])
                npairs = npairs + mask
        factor_cov = factor_cov / np.maximum(npairs, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            noise_cov = [
                (xmat[i] @ xmat[i].T) / (n - 1)
                - loadings[i] @ (factor_cov @ loadings[i].T)
                for i in range(m)
            ]
        if "cov" in type:
            out["noise_cov"] = noise_cov
        if "cor" in type:
            out["noise_cor"] = [_cov2cor(c) for c in noise_cov]
    else:
        resid = calculate_residuals(x, object, matrix_out=True)
        if "cov" in type:
            out["noise_cov"] = [_cov(ri.T) for ri in resid]
        if "cor" in type:
            out["noise_cor"] = [_cor(ri.T) for ri in resid]
    if not matrix_out:
        for i in range(m):
            if "cov" in type:
                row, col = _lower_tri(pp[i], True)
                out["noise_cov"][i] = out["noise_cov"][i][row, col]
            if "cor" in type:
                row, col = _lower_tri(pp[i], False)
                out["noise_cor"][i] = out["noise_cor"][i][row, col]
    return out


def mcca_boot_single(x, resample, target, call_args, unbiased_score_cov,
                     unbiased_noise_cov, vref=None, rng=None):
    """One bootstrap replicate: resample, refit, align the signs with the
    reference weights ``vref`` and calculate the targets.

    ``x`` is the list of datasets (``resample="data"``) or a ``Bunch`` with
    the fitted values and the residuals as matrices and the shapes of the
    datasets (``resample="residuals"``). ``target`` holds R names
    (``"score.cov"``). The generator ``rng`` draws the indices of the
    individuals, then it is passed to the fitting function.
    """
    rng = as_rng(rng)

    # Data dimensions
    if resample == "data":
        m = len(x)
        dimx = [xi.shape for xi in x]
    else:  # resample == "residuals"
        dimx = x["dimx"]
        m = len(dimx)
    n = dimx[0][-1]
    out = Bunch()

    # Resample data
    idx = rng.integers(0, n, size=n)
    if resample == "data":
        xstar = [xi[..., idx] for xi in x]
    else:  # resample == "residuals"
        xstar = [
            (x["fitted"][i] + x["resid"][i][:, idx]).reshape(dimx[i], order="F")
            for i in range(m)
        ]

    # Restore explicit initial values, or retain the fitted named initializer.
    initial = call_args.get("init_val")
    if initial is None:
        initial = call_args["init_method"]
    # Run mCCA on bootstrapped data
    if call_args["objective_type"] == "cor":
        result = mcca_cor(
            xstar, r=call_args["r"], w=call_args["w"], ortho=call_args["ortho_type"],
            optim=call_args["optim"], init=initial, sweep=call_args["sweep"],
            maxit=call_args["maxit"], tol=call_args["tol"],
            control=call_args["control"], rng=rng,
        )
    else:
        result = mcca_cov(
            xstar, r=call_args["r"], w=call_args["w"], scope=call_args["scope"],
            ortho=call_args["ortho_type"], optim=call_args["optim"], init=initial,
            sweep=call_args["sweep"], maxit=call_args["maxit"],
            tol=call_args["tol"], control=call_args["control"], rng=rng,
        )
    rv, _ = to_vmat(result["v"])
    if rv.shape != (m, call_args["r"]):
        raise ValueError("Bootstrap fit did not return all requested components.")

    # Align the signs of canonical weights and scores with the original fit
    if vref is not None:
        result = align_signs(result, vref)

    # Add canonical weights to output
    if "v" in target:
        out["v"] = result["v"]

    # Calculate covariance and/or correlation of scores
    score_target = [t for t in ("cov", "cor") if "score." + t in target]
    if score_target:
        out.update(calculate_score_cov(result, score_target, unbiased_score_cov,
                                       matrix_out=False))

    # Calculate covariance and/or correlation of residuals
    noise_target = [t for t in ("cov", "cor") if "noise." + t in target]
    if noise_target:
        out.update(calculate_noise_cov(xstar, result, noise_target,
                                       unbiased_noise_cov, matrix_out=False))

    return out


# ---------------------------------------------------------------------------
# Function to align the signs of a fit with reference canonical weights
# ---------------------------------------------------------------------------

# The objective and constraints of mCCA are unchanged if, for a given
# component, the signs of the canonical weights are flipped in all datasets
# linked by nonzero objective weights (all datasets if the scaling constraints
# are global). For each component and each such group of datasets, the sign is
# chosen so that the inner product between the canonical weight tensors and
# the reference ones, added up over the group, is nonnegative. If this sum is
# zero (e.g. datasets with zero canonical weights), signs are left unchanged.
# The canonical scores are modified accordingly.


def align_signs(object, vref):
    """Align the signs of the canonical weights and scores of a fit with the
    reference weights ``vref``. The fit is not modified: a new ``Bunch`` is
    returned if a sign changes, the fit itself otherwise."""
    v, _ = to_vmat(object["v"])
    vref, _ = to_vmat(vref)
    m, r = v.shape

    # Groups of datasets that change sign together
    call_args = object.get("call_args") or {}
    w = call_args.get("w")
    group = np.zeros(m, dtype=int)
    if call_args.get("scope") == "block" and np.ndim(w) == 2:
        w = np.asarray(w, dtype=float)
        group = np.arange(m)
        linked = (w + w.T) != 0
        while True:
            group_old = group.copy()
            for i in range(m):
                group[i] = np.min(group[linked[i, :] | (np.arange(m) == i)])
            if np.array_equal(group, group_old):
                break

    # Align signs
    block_score = np.asarray(object["block_score"], dtype=float)
    flip = False
    for l in range(r):
        cp = np.array([
            np.prod([np.sum(a * b) for a, b in zip(v[i, l], vref[i, l])])
            for i in range(m)
        ])
        for g in np.unique(group):
            idx = np.flatnonzero(group == g)
            if not np.sum(cp[idx]) < 0:
                continue
            if not flip:
                block_score = block_score.copy()
                flip = True
            for i in idx:
                v[i, l] = [-v[i, l][0]] + list(v[i, l][1:])
                block_score[:, i, l] = -block_score[:, i, l]
    if not flip:
        return object
    out = Bunch(object)
    out["v"] = v
    out["block_score"] = block_score
    out["global_score"] = block_score.mean(axis=1)
    return out


# ---------------------------------------------------------------------------
# Function to convert a corrected covariance matrix to a correlation matrix
# when this is meaningful
# ---------------------------------------------------------------------------

# A corrected (bias-adjusted) covariance matrix may fail to be positive
# semidefinite. In this case, the associated "correlations" can be larger
# than 1 in absolute value and the result is reported as unavailable (NaN).


def cov2cor_psd(x, tol=1e-8):
    """Correlation matrix of a corrected covariance matrix, or a matrix of
    NaN if the covariance matrix is not positive semidefinite."""
    x = np.array(x, dtype=float, ndmin=2)
    if not np.all(np.isfinite(x)):
        return np.full(x.shape, np.nan)
    eigval = np.linalg.eigvalsh((x + x.T) / 2)
    if np.any(np.diag(x) <= 0) or eigval.min() < -tol * np.max(np.abs(eigval)):
        return np.full(x.shape, np.nan)
    return _cov2cor(x)


# ---------------------------------------------------------------------------
# Main function for building bootstrap confidence intervals
# ---------------------------------------------------------------------------


def mcca_boot_ci(object, level=0.95,
                 type=("basic", "normal", "normal-debiased", "percentile")):
    """Bootstrap confidence intervals for multiple canonical correlation
    analysis.

    Calculates pointwise bootstrap confidence intervals (basic, percentile,
    normal and bias-corrected normal) for the quantities bootstrapped by
    :func:`mcca_boot`: canonical weights, covariances and correlations of
    the canonical scores, covariances and correlations of the noise.

    Parameters
    ----------
    object : Bunch
        The result of :func:`mcca_boot`. Its replicates must all be
        successful, with the same targets and dimensions as the original
        estimates.
    level : float
        Confidence level, strictly between 0 and 1.
    type : str or sequence of str
        Types of intervals: any combination of ``"basic"``, ``"normal"``,
        ``"normal-debiased"`` and ``"percentile"``. Unambiguous prefixes are
        accepted, and the hyphen can be written as an underscore.

    Returns
    -------
    Bunch
        One item per item of ``object.original``, with the same name. As in
        the R function, the items of the global scores come before those of
        the block scores and are present only together with them:

        * ``v``: object array of shape ``(m, r)``; entry ``[i, l]`` is the
          result for the canonical tensor of dataset ``i`` and component
          ``l``. Its intervals have the shape ``p`` of this tensor (plus the
          axis of the bounds); as in R, its ``bias`` and ``se`` are vectors
          of length ``prod(p)``: the vectorized tensor in column-major order
          (``bias.reshape(p, order="F")`` gives the tensor);
        * ``block_score_cov``, ``block_score_cor``: lists of ``r`` results
          (one per component) with ``m x m`` matrices;
        * ``global_score_cov``, ``global_score_cor``: one result with
          ``r x r`` matrices;
        * ``noise_cov``, ``noise_cor``: lists of ``m`` results (one per
          dataset) with square matrices of order the number of variables of
          the dataset (vectorized in column-major order).

        Each result is a ``Bunch`` with the items ``bias`` and ``se``
        (square matrices, or vectors for ``v``) and one
        item per requested type of interval, named ``basic``, ``normal``,
        ``normal_debiased`` and ``percentile``: arrays with one more axis of
        length 2 at the end, for the lower bound (index 0) and the upper
        bound (index 1).

        The results for correlations (``block_score_cor``,
        ``global_score_cor``, ``noise_cor``) have a further item ``nvalid``
        when some correlations are undefined in the original sample or in
        some replicates: a matrix giving the number of replicates used for
        each correlation (the R function returns it as an attribute). The
        item is absent when all the correlations are defined everywhere.

    Warns
    -----
    UserWarning
        If some correlations are undefined (NaN) in the original sample or
        in some replicates.

    Raises
    ------
    ValueError
        If ``level`` or ``type`` is invalid, if there is no replicate, or if
        a replicate failed, lacks a target, has other dimensions than the
        original estimates, or holds non-finite values. The message gives
        the position of the replicate in ``object.bootstrap`` (numbered from
        0).

    Notes
    -----
    For each quantity, the estimated bias is the mean of the bootstrap
    replicates minus the original estimate. The standard error is the square
    root of the mean squared deviation from the bootstrap mean, with the
    number of replicates as denominator.

    Percentile intervals are the quantiles of the bootstrap replicates of
    orders ``(1 - level) / 2`` and ``(1 + level) / 2`` (linear interpolation
    of the order statistics, the default of R and NumPy). Basic intervals
    reflect these quantiles about the original estimate. Normal intervals
    are centered at the original estimate. The ``"normal-debiased"``
    intervals subtract the estimated bias from that center. Both normal
    methods use the bootstrap standard error and standard normal quantiles.

    Correlation matrices have unit diagonals: their bias and standard error
    matrices have zero diagonals and their interval bounds have unit
    diagonals.

    Failed, incomplete or non-finite bootstrap replicates produce an error
    that identifies the replicate; they are not silently omitted. The only
    exception is correlations, which can be undefined (NaN) in the original
    sample or in some bootstrap replicates: for example if a score or a
    variable is constant, if an estimated noise variance is not positive, or
    if the corrected covariance matrix of the global scores is not positive
    semidefinite (see :func:`mcca_boot`). The bias, standard error and
    intervals of each correlation are calculated from the replicates where
    it is defined. They are NaN if the correlation is undefined in the
    original sample or in all replicates. In these cases, a warning names
    the items concerned and their item ``nvalid`` gives the number of
    replicates used for each correlation. The other correlations and the
    other targets are not affected.

    Examples
    --------
    >>> import numpy as np
    >>> from tensormcca import mcca_cov
    >>> from tensormcca.bootstrap import mcca_boot, mcca_boot_ci
    >>> rng = np.random.default_rng(42)
    >>> x = [rng.standard_normal((3, 30)), rng.standard_normal((4, 30))]
    >>> fit = mcca_cov(x, r=1, init="svd")
    >>> boot = mcca_boot(x, fit, target="v", nboot=19, rng=1)
    >>> ci = mcca_boot_ci(boot)
    >>> ci.v[0, 0].basic.shape
    (3, 2)
    >>> ci.v[0, 0]["normal_debiased"].shape
    (3, 2)
    """
    if (isinstance(level, (bool, np.bool_))
            or not isinstance(level, (int, float, np.integer, np.floating))
            or not np.isfinite(level) or level <= 0 or level >= 1):
        raise ValueError("'level' must be a finite number strictly between 0 and 1.")
    if isinstance(type, str):
        type = [type]
    if (not isinstance(type, (list, tuple, np.ndarray)) or len(type) == 0
            or not all(isinstance(t, str) for t in type)):
        raise ValueError("'type' must specify at least one supported interval type.")
    type = _match_options(type, _CI_TYPES, "-")
    if type is None:
        raise ValueError(
            "Please specify 'type' as 'basic', 'normal', 'normal-debiased', "
            "'percentile', or any combination thereof (partial match allowed)."
        )
    original = object["original"]
    bootstrap = object["bootstrap"]
    target = list(original.keys())
    out = Bunch()
    nboot = len(bootstrap)
    if nboot == 0:
        raise ValueError("At least one bootstrap replicate is required.")
    for name in target:
        if _not_finite_real(original[name], name):
            raise ValueError(
                f"Original '{name}' statistics must be finite real numbers."
            )

    # Failed or incomplete refits must not silently disappear.
    for b in range(nboot):
        replica = bootstrap[b]
        if isinstance(replica, BaseException):
            raise ValueError(f"Bootstrap replicate {b} failed: {replica}")
        for name in target:
            if (not isinstance(replica, Mapping) or name not in replica
                    or not _same_shape(original[name], replica[name])):
                raise ValueError(
                    f"Bootstrap replicate {b} has a missing or incompatible "
                    f"'{name}' target."
                )
            if _not_finite_real(replica[name], name):
                raise ValueError(
                    f"Bootstrap replicate {b} has non-finite or non-real "
                    f"'{name}' statistics."
                )

    # Intervals for correlations. If some of them are undefined in the
    # original sample or in some replicates, the item "nvalid" gives the
    # number of replicates used for each correlation.
    incomplete = []

    def cor_ci(bootmat, stat, name):
        ci, nvalid = build_cor_ci(bootmat, stat, level, type)
        result = _restore_cor_ci(ci)
        if np.any(nvalid < nboot):
            nvalid = vec2cor(nvalid)
            np.fill_diagonal(nvalid, nboot)
            result["nvalid"] = nvalid.astype(int)
            if name not in incomplete:
                incomplete.append(name)
        return result

    def stack(values):
        """Matrix with one column per replicate."""
        return np.column_stack([np.asarray(z, dtype=float).reshape(-1)
                                for z in values])

    if "v" in target:
        v, _ = to_vmat(original["v"])
        vboot = [to_vmat(obj["v"])[0] for obj in bootstrap]
        m, r = v.shape
        out["v"] = new_vmat(m, r)
        for i in range(m):
            p = tuple(vk.size for vk in v[i, 0])
            for l in range(r):
                bootmat = stack([outer_prod_nodim(vb[i, l]) for vb in vboot])
                stat = outer_prod_nodim(v[i, l])
                ci = build_ci(bootmat, stat, level, type)
                # as in R, the intervals get the dimensions of the tensor;
                # 'bias' and 'se' stay vectors (the vectorized tensor, in
                # column-major order)
                for name in ci:
                    if name not in ("bias", "se"):
                        ci[name] = ci[name].reshape(p + (2,), order="F")
                out["v"][i, l] = ci

    # As in R, the intervals of the global scores are calculated together
    # with those of the block scores and placed before them in the result
    if "block_score_cov" in target:
        stat = np.asarray(original["block_score_cov"], dtype=float)
        out["global_score_cov"] = None
        out["block_score_cov"] = []
        for l in range(stat.shape[1]):
            bootmat = stack([np.asarray(obj["block_score_cov"])[:, l]
                             for obj in bootstrap])
            ci = build_ci(bootmat, stat[:, l], level, type)
            out["block_score_cov"].append(
                Bunch({name: vec2cov(val) for name, val in ci.items()}))
        bootmat = stack([obj["global_score_cov"] for obj in bootstrap])
        ci = build_ci(bootmat, original["global_score_cov"], level, type)
        out["global_score_cov"] = Bunch(
            {name: vec2cov(val) for name, val in ci.items()})

    if "block_score_cor" in target:
        stat = np.asarray(original["block_score_cor"], dtype=float)
        out["global_score_cor"] = None
        out["block_score_cor"] = []
        for l in range(stat.shape[1]):
            bootmat = stack([np.asarray(obj["block_score_cor"])[:, l]
                             for obj in bootstrap])
            out["block_score_cor"].append(
                cor_ci(bootmat, stat[:, l], "block_score_cor"))
        bootmat = stack([obj["global_score_cor"] for obj in bootstrap])
        out["global_score_cor"] = cor_ci(bootmat, original["global_score_cor"],
                                         "global_score_cor")

    if "noise_cov" in target:
        out["noise_cov"] = []
        for i in range(len(original["noise_cov"])):
            bootmat = stack([obj["noise_cov"][i] for obj in bootstrap])
            ci = build_ci(bootmat, original["noise_cov"][i], level, type)
            out["noise_cov"].append(
                Bunch({name: vec2cov(val) for name, val in ci.items()}))

    if "noise_cor" in target:
        out["noise_cor"] = []
        for i in range(len(original["noise_cor"])):
            bootmat = stack([obj["noise_cor"][i] for obj in bootstrap])
            out["noise_cor"].append(
                cor_ci(bootmat, original["noise_cor"][i], "noise_cor"))

    if incomplete:
        warnings.warn(
            "Some correlations are undefined in the original sample or in "
            "some bootstrap replicates (" + ", ".join(incomplete)
            + "). The statistics of each correlation are calculated from the "
            "replicates where it is defined, whose number is given by the "
            "item \"nvalid\". They are NaN if the correlation is undefined "
            "in the original sample or in all replicates.",
            stacklevel=2,
        )

    return out


# ---------------------------------------------------------------------------
# Checks of the bootstrap object
# ---------------------------------------------------------------------------


def _is_container(a):
    """True for an object array and for a list or tuple that holds something
    else than plain numbers (R: a list). A list of numbers is a vector."""
    if isinstance(a, np.ndarray):
        return a.dtype == object
    if isinstance(a, (list, tuple)):
        return not all(np.isscalar(z) for z in a)
    return False


def _items(a):
    """Elements of a container, in column-major order for an object array."""
    if isinstance(a, np.ndarray):
        return list(a.reshape(-1, order="F"))
    return list(a)


def _same_shape(a, b):
    """True if two statistics have the same structure and dimensions."""
    if _is_container(a) != _is_container(b):
        return False
    if not _is_container(a):
        return np.shape(a) == np.shape(b)
    shape_a = a.shape if isinstance(a, np.ndarray) else (len(a),)
    shape_b = b.shape if isinstance(b, np.ndarray) else (len(b),)
    if shape_a != shape_b:
        return False
    return all(_same_shape(ai, bi) for ai, bi in zip(_items(a), _items(b)))


def _not_finite_real(a, name):
    """True if a statistic holds values that are not finite real numbers.
    Correlations can be undefined (NaN)."""
    if _is_container(a):
        return any(_not_finite_real(ai, name) for ai in _items(a))
    try:
        values = np.asarray(a)
    except (TypeError, ValueError):
        return True
    if values.dtype.kind not in "iuf":
        return True
    values = values.astype(float).reshape(-1)
    if name in _COR_TARGETS:
        values = values[~np.isnan(values)]
    return not bool(np.all(np.isfinite(values)))


# Correlation diagonals are fixed: their bias and SE are zero, their bounds one.
def _restore_cor_ci(ci):
    result = Bunch({name: vec2cor(val) for name, val in ci.items()})
    for name in ("bias", "se"):
        if name in result:
            np.fill_diagonal(result[name], 0.0)
    return result


# ---------------------------------------------------------------------------
# Helper function to build CIs for correlations
# ---------------------------------------------------------------------------

# A correlation can be undefined (NaN) in the original sample or in some
# bootstrap replicates, e.g. if a score or a feature is constant, if an
# estimated noise variance is not positive, or if a corrected covariance
# matrix is not positive semidefinite. The statistics of each correlation are
# calculated from the replicates where it is defined. They are NaN if it is
# undefined in the original sample or in all replicates.


def build_cor_ci(bootmat, stat, level, type):
    """Bias, standard error and intervals of correlations that can be
    undefined. Returns the result of :func:`build_ci` and the number of
    replicates used for each correlation."""
    stat = np.asarray(stat, dtype=float).reshape(-1, order="F")
    nstat = stat.size
    if nstat == 0:
        return build_ci(bootmat, stat, level, type), np.zeros(0, dtype=int)
    bootmat = _as_bootmat(bootmat, nstat)
    nboot = bootmat.shape[1]
    defined = np.isfinite(bootmat)
    nvalid = np.where(np.isfinite(stat), defined.sum(axis=1), 0)
    complete = nvalid == nboot
    if np.all(complete):
        return build_ci(bootmat, stat, level, type), nvalid

    # Start from missing values and fill in what can be calculated
    ci = build_ci(np.zeros((nstat, 1)), np.zeros(nstat), level, type)
    ci = Bunch({name: val + np.nan for name, val in ci.items()})
    if np.any(complete):
        part = build_ci(bootmat[complete, :], stat[complete], level, type)
        for name in part:
            ci[name][complete] = part[name]
    for k in np.flatnonzero(~complete & (nvalid > 0)):
        part = build_ci(bootmat[k, defined[k, :]].reshape(1, -1), stat[k:k + 1],
                        level, type)
        for name in part:
            ci[name][k] = part[name][0]
    return ci, nvalid


# ---------------------------------------------------------------------------
# Helper function to build CIs and calculate SEs
# ---------------------------------------------------------------------------


def _as_bootmat(bootmat, nstat):
    """Bootstrap statistics as a matrix with one row per statistic."""
    bootmat = np.asarray(bootmat, dtype=float)
    if bootmat.ndim != 2:
        if nstat == 0 or bootmat.size % nstat != 0:
            raise ValueError(
                "Bootstrap statistics must be finite, with matching "
                "dimensions and at least one replicate."
            )
        bootmat = bootmat.reshape((nstat, -1), order="F")
    return bootmat


def _quantile(bootmat, probs):
    """Quantiles of each row, as R's ``quantile`` (type 7): linear
    interpolation of the order statistics."""
    srt = np.sort(bootmat, axis=1)
    nboot = srt.shape[1]
    out = np.empty((srt.shape[0], len(probs)))
    for k, prob in enumerate(probs):
        index = 1 + max(nboot - 1, 0) * prob
        lo = int(np.floor(index))
        hi = int(np.ceil(index))
        qs = srt[:, lo - 1].copy()
        upper = srt[:, hi - 1]
        h = index - lo
        i = (upper != qs) if index > lo else np.zeros(qs.shape, dtype=bool)
        qs[i] = (1 - h) * qs[i] + h * upper[i]
        out[:, k] = qs
    return out


def build_ci(bootmat, stat, level, type):
    """Bias, standard error and confidence intervals of statistics.

    ``bootmat`` has one row per statistic and one column per replicate,
    ``stat`` holds the original estimates and ``type`` the types of
    intervals (R names). Returns a ``Bunch`` with the vectors ``bias`` and
    ``se`` and, for each type, a matrix with the lower and upper bounds in
    its two columns.
    """
    out = Bunch()
    stat = np.asarray(stat, dtype=float).reshape(-1, order="F")
    if stat.size == 0:
        out["bias"] = np.zeros(0)
        out["se"] = np.zeros(0)
        for name in type:
            out[name.replace("-", "_")] = np.zeros((0, 2))
        return out
    bootmat = _as_bootmat(bootmat, stat.size)
    if (bootmat.shape[0] != stat.size or bootmat.shape[1] == 0
            or not np.all(np.isfinite(bootmat)) or not np.all(np.isfinite(stat))):
        raise ValueError(
            "Bootstrap statistics must be finite, with matching dimensions "
            "and at least one replicate."
        )
    bootmean = bootmat.mean(axis=1)
    out["bias"] = bootmean - stat
    # Retain denominator B while avoiding cancellation between large second moments.
    out["se"] = np.sqrt(np.mean((bootmat - bootmean[:, None]) ** 2, axis=1))
    alpha = (1 - level) / 2
    if "basic" in type or "percentile" in type:
        percent_ci = _quantile(bootmat, (alpha, 1 - alpha))
        if "percentile" in type:
            out["percentile"] = percent_ci
        if "basic" in type:
            out["basic"] = 2 * stat[:, None] - percent_ci[:, ::-1]
    if "normal" in type:
        z = norm.ppf(1 - alpha)
        halfwidth = z * out["se"]
        out["normal"] = np.column_stack([stat - halfwidth, stat + halfwidth])
    if "normal-debiased" in type:
        stat = stat - out["bias"]
        z = norm.ppf(1 - alpha)
        halfwidth = z * out["se"]
        out["normal_debiased"] = np.column_stack([stat - halfwidth,
                                                  stat + halfwidth])
    return out


# ---------------------------------------------------------------------------
# Helper function to convert vector to covariance matrix
# ---------------------------------------------------------------------------

# Input: vectorized half-covariance matrix or matrix of vectorized
# half-covariance matrices (one per column)


def vec2cov(vec):
    """Symmetric matrix from its packed lower triangle (column by column,
    diagonal included). A matrix with two columns (lower and upper bounds)
    gives an array of shape ``(k, k, 2)``."""
    mat = np.asarray(vec, dtype=float)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    ncol = mat.shape[1]
    k = int((np.sqrt(8 * mat.shape[0] + 1) - 1) / 2)
    if ncol not in (1, 2) or k * (k + 1) // 2 != mat.shape[0]:
        raise ValueError("'vec' is not a packed covariance matrix.")
    row, col = _lower_tri(k, True)
    out = np.zeros((k, k, ncol))
    out[row, col, :] = mat
    out[col, row, :] = mat
    return out[:, :, 0] if ncol == 1 else out


# ---------------------------------------------------------------------------
# Helper function to convert vector to correlation matrix
# ---------------------------------------------------------------------------

# Input: vectorized half-correlation matrix or matrix of vectorized
# half-correlation matrices (one per column)


def vec2cor(vec):
    """Symmetric matrix with unit diagonal from its packed strict lower
    triangle (column by column). A matrix with two columns (lower and upper
    bounds) gives an array of shape ``(k, k, 2)``."""
    mat = np.asarray(vec, dtype=float)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    ncol = max(1, mat.shape[1])
    k = int((np.sqrt(8 * mat.shape[0] + 1) + 1) / 2)
    if k * (k - 1) // 2 != mat.shape[0]:
        raise ValueError("'vec' is not a packed correlation matrix.")
    row, col = _lower_tri(k, False)
    out = np.ones((k, k, ncol))
    out[row, col, :] = mat
    out[col, row, :] = mat
    return out[:, :, 0] if ncol == 1 else out
