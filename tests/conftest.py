"""Configuration of the tests."""

import pytest

from tensormcca import _compat


@pytest.fixture(autouse=True)
def r_behavior_in_comparisons_with_r(request, monkeypatch):
    """Run the comparisons with R with the behavior of the R package.

    In a few places the default behavior of the package differs on purpose
    from the R package (see ``tensormcca._compat`` and docs/porting-notes.md).
    The tests whose name contains ``matches_r`` compare results with the R
    package: they turn on the switches that give the behavior of the R code,
    so that they check the port itself. All other tests run with the default
    behavior.
    """
    if "matches_r" in request.node.name:
        for name in _compat._NAMES:
            monkeypatch.setattr(_compat, name, True)
