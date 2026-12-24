"""Helpers shared by the tests: reading the R reference files and comparing
canonical weights."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).parent / "reference"


@lru_cache(maxsize=None)
def load(name):
    """Read a reference file written by R (jsonlite)."""
    with open(REFERENCE / f"{name}.json") as f:
        return json.load(f)


def arr(d):
    """Array stored by R as its dimensions and its values in column order."""
    data = np.array([np.nan if z is None or z == "NA" else z for z in d["data"]],
                    dtype=float)
    return data.reshape([int(k) for k in d["dim"]], order="F")


def scalar(z):
    """Number stored by jsonlite as an array of length one."""
    while isinstance(z, list):
        z = z[0]
    if z is None or z == "NA":
        return np.nan
    return z


def tensor(t):
    """Rank-1 tensor stored as a list of vectors."""
    return [np.array(tk, dtype=float).reshape(-1) for tk in t]


def vmat(v):
    """Canonical weights stored as [component][dataset][mode] -> (m, r) array."""
    r = len(v)
    m = len(v[0])
    out = np.empty((m, r), dtype=object)
    for l in range(r):
        for i in range(m):
            out[i, l] = tensor(v[l][i])
    return out


def vcol(v, l=0):
    """Component ``l`` of stored canonical weights as a list of rank-1 tensors."""
    return [tensor(t) for t in v[l]]


def dataset(ref, name):
    """Datasets of the reference file. A vector dataset stays a vector."""
    return [arr(d) for d in ref["data"][name]]


def expand(t):
    """Array of a rank-1 tensor."""
    out = t[0]
    for tk in t[1:]:
        out = np.multiply.outer(out, tk)
    return out


def tensor_distance(v1, v2):
    """Largest distance between corresponding canonical tensors, relative to
    their norms, after the best common sign change of each component."""
    v1 = v1 if isinstance(v1, np.ndarray) else _column(v1)
    v2 = v2 if isinstance(v2, np.ndarray) else _column(v2)
    assert v1.shape == v2.shape
    worst = 0.0
    for l in range(v1.shape[1]):
        t1 = [expand(v1[i, l]) for i in range(v1.shape[0])]
        t2 = [expand(v2[i, l]) for i in range(v1.shape[0])]
        cp = sum(float(np.sum(a * b)) for a, b in zip(t1, t2))
        sign = -1.0 if cp < 0 else 1.0
        for a, b in zip(t1, t2):
            scale = max(np.linalg.norm(a), np.linalg.norm(b), 1e-300)
            worst = max(worst, float(np.linalg.norm(a - sign * b)) / scale)
    return worst


def tensor_distance_free(v1, v2):
    """As :func:`tensor_distance`, with a separate sign for each tensor."""
    v1 = v1 if isinstance(v1, np.ndarray) else _column(v1)
    v2 = v2 if isinstance(v2, np.ndarray) else _column(v2)
    assert v1.shape == v2.shape
    worst = 0.0
    for l in range(v1.shape[1]):
        for i in range(v1.shape[0]):
            a, b = expand(v1[i, l]), expand(v2[i, l])
            scale = max(np.linalg.norm(a), np.linalg.norm(b), 1e-300)
            dist = min(np.linalg.norm(a - b), np.linalg.norm(a + b)) / scale
            worst = max(worst, float(dist))
    return worst


def _column(v):
    out = np.empty((len(v), 1), dtype=object)
    for i in range(len(v)):
        out[i, 0] = v[i]
    return out


def kwargs_from_r(args, m):
    """Translate the arguments of an R call into Python keyword arguments."""
    out = {}
    if not isinstance(args, dict):  # an empty R list is stored as []
        return out
    for key, val in args.items():
        if key == "w":
            if isinstance(val, dict):
                out["w"] = arr(val)
            else:
                out["w"] = float(scalar(val))
        elif key == "control":
            ctl = {}
            for sub, opts in val.items():
                ctl[sub] = {}
                for name, z in opts.items():
                    if name == "cnstr":  # modes are numbered from 1 in R
                        ctl[sub][name] = [int(c) - 1 for c in z]
                    elif name in ("k", "maxit"):
                        ctl[sub][name] = int(scalar(z))
                    elif name == "tol":
                        ctl[sub][name] = float(scalar(z))
                    else:
                        ctl[sub][name] = scalar(z)
            out["control"] = ctl
        elif key in ("r", "maxit", "k"):
            out[key] = int(scalar(val))
        elif key == "tol":
            out[key] = float(scalar(val))
        else:
            out[key] = scalar(val)
    return out


def fit_from_r(d):
    """Fit written by ``fit.full`` in R, as the Python functions return it.

    Indices are shifted to start from 0 (modes of the constraints, order of
    the components).
    """
    from tensormcca._utils import Bunch

    ca = d["call_args"]
    v = vmat(d["v"])
    m, r = v.shape
    w = arr(ca["w"])
    objective_type = scalar(ca["objective_type"])
    scope = scalar(ca["scope"])
    oc = ca.get("ortho_cnstr")
    ortho_cnstr = None
    if oc:
        if scalar(oc["kind"]) == "modes":
            val = oc["value"]
            ortho_cnstr = np.empty((m, r, r), dtype=object)
            for i in range(m):
                for k in range(r):
                    for l in range(r):
                        modes = val[i][k][l]
                        if modes:
                            ortho_cnstr[i, k, l] = np.array(modes, dtype=int) - 1
        else:
            val = oc["value"]
            ortho_cnstr = np.empty((m, len(val)), dtype=object)
            for l in range(len(val)):
                for i in range(m):
                    ortho_cnstr[i, l] = arr(val[l][i])
    init_method = scalar(ca.get("init_method")) if ca.get("init_method") else None
    init_args = None
    if init_method is not None:
        ia = ca.get("init_args") or {}
        opts = {key: scalar(val) for key, val in ia.items()
                if val not in (None, [], {})} if isinstance(ia, dict) else {}
        for key in ("k", "maxit"):
            if key in opts:
                opts[key] = int(opts[key])
        if init_method == "cca":
            init_args = dict(k=None, w=w, objective=objective_type,
                             scope=scope, optim=None)
        elif init_method == "svd" and objective_type == "cor":
            init_args = dict(objective="cor")
        else:
            init_args = dict(objective=objective_type, scope=scope)
        init_args.update({key: val for key, val in opts.items()
                          if key not in ("objective", "scope")})
    control = ca.get("control") or {}
    control = kwargs_from_r({"control": control}, m)["control"] if control else {}
    call_args = dict(
        objective_type=objective_type,
        r=int(scalar(ca["r"])),
        w=w,
        scope=scope,
        ortho_type=scalar(ca["ortho_type"]),
        ortho_cnstr=ortho_cnstr,
        optim=scalar(ca["optim"]),
        init_method=init_method,
        init_args=init_args,
        init_val=vmat(ca["init_val"]) if ca.get("init_val") else None,
        maxit=int(scalar(ca["maxit"])),
        tol=float(scalar(ca["tol"])),
        sweep=scalar(ca["sweep"]),
        control=control,
        comp_order=np.array(d["comp_order"], dtype=int) - 1,
    )
    return Bunch(
        v=v,
        block_score=arr(d["block_score"]),
        global_score=arr(d["global_score"]),
        objective=np.array(d["objective"], dtype=float),
        iters=np.array(d["iters"], dtype=int),
        call_args=call_args,
    )


class ReplayRNG:
    """Random number generator that replays draws recorded in R.

    It stands for a :class:`numpy.random.Generator` in the tests so that the
    two packages are compared on the same random numbers. The draws are
    replayed in the order in which they were recorded and each request is
    checked against the recorded one (kind and number of values).
    Arrays are filled in the column-major order of R.
    """

    def __init__(self, draws):
        self.draws = [(scalar(dr["fn"]), np.array(dr["values"], dtype=float))
                      for dr in draws]
        self.pos = 0

    def _next(self, fn, size):
        if self.pos >= len(self.draws):
            raise AssertionError(f"no recorded draw left for {fn}({size})")
        kind, values = self.draws[self.pos]
        n = int(np.prod(size)) if size is not None else 1
        if kind != fn or values.size != n:
            raise AssertionError(
                f"draw {self.pos}: Python asks for {fn} of size {n}, "
                f"R recorded {kind} of size {values.size}"
            )
        self.pos += 1
        if size is None:
            return float(values[0])
        return values.reshape(size, order="F")

    def standard_normal(self, size=None):
        return self._next("rnorm", size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc + scale * self._next("rnorm", size)

    def uniform(self, low=0.0, high=1.0, size=None):
        return low + (high - low) * self._next("runif", size)

    def random(self, size=None):
        return self._next("runif", size)

    def permutation(self, n):
        """Recorded ``sample(n)``, as indices from 0."""
        return self._next("sample", (int(n),)).astype(int) - 1

    def integers(self, low, high=None, size=None):
        """Recorded ``sample(n, size, replace = TRUE)``, as indices from ``low``."""
        if high is None:
            low, high = 0, low
        out = self._next("sample", size)
        return (np.asarray(out).astype(int) - 1 + low) if size is not None \
            else int(out) - 1 + low

    def spawn(self, k):
        """Child generators replay the same record, one after the other."""
        return [self] * int(k)

    def exhausted(self):
        return self.pos == len(self.draws)
