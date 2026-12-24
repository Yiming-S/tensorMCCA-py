"""Switches between the behavior of this package and that of the R package.

The package follows the R package tensorMCCA. In the few places listed here
the R code gives a result that is defined but not intended (see
docs/porting-notes.md), and the default behavior of this package differs.
Each place has a switch; setting it to ``True`` gives the behavior of the R
code. The tests that compare results with R turn all switches on, so that
they check the port itself; everything else runs with the defaults.

The switches are read when a function runs. They are meant for checking the
package against R, not for regular use.
"""

from __future__ import annotations

from contextlib import contextmanager

# F1  mcca_cor_bca (R: mcca.cor.bca). CORRECTION OF THE R ALGORITHM.
#     R returns the best point seen, starting point included, although the
#     starting point need not satisfy the orthogonality constraints on scores.
#     Default: the starting point is a candidate only if it satisfies them.
START = False

# D1  mcca_init_cca (R: mcca.init.cca).
#     R drops the singular values below 1e-14 whatever the scale of the data.
#     Default: those below 1e-8 times the largest one are dropped.
SINGULAR_VALUES = False

# D2  tnsr3d_rk1 (R: tnsr3d.rk1).
#     When a matrix of the starting decomposition has a dimension of 2 or
#     less, R scales the starting vectors by the whole vector of singular
#     values, recycled over their entries. Default: by the first one.
RANK1_START = False

# D3  optim1d_cov, mcca_cov_bca_global (R: optim1D.cov, mcca.cov.bca.global).
#     When the constraints are all zero, R drops the first direction of the
#     search space. Default: no constraint is applied.
ZERO_CONSTRAINTS = False

# D4  optim2d_cov (R: optim2D.cov).
#     With a quadratic term and a first mode of dimension 1, R lays the data
#     out in the wrong order. Default: the general formula.
LAYOUT = False

# D6  mcca_cor (R: mcca.cor).
#     R reads the options k and optim of the CCA start from 'control' when
#     control$init is given. Default: they are read from control["init"].
CONTROL = False

_NAMES = ("START", "SINGULAR_VALUES", "RANK1_START", "ZERO_CONSTRAINTS", "LAYOUT",
          "CONTROL")


def set_all(value):
    """Turn all switches on (behavior of the R package) or off (default)."""
    for name in _NAMES:
        globals()[name] = bool(value)


@contextmanager
def r_behavior(value=True):
    """Context in which all switches are set to ``value``."""
    saved = {name: globals()[name] for name in _NAMES}
    set_all(value)
    try:
        yield
    finally:
        globals().update(saved)
