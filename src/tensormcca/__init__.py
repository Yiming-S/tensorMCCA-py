"""tensormcca: tensor-based multiple canonical correlation analysis.

Python port of the R package ``tensorMCCA`` by David Degras-Valabregue.
"""

from .bootstrap import mcca_boot, mcca_boot_ci
from .core import (
    canon_scores,
    check_arguments,
    objective_cor,
    objective_cov,
    objective_gradient,
    scale_v,
)
from .diagnostics import hessian, kkt
from .init import mcca_init_cca, mcca_init_random, mcca_init_svd
from .mcca import mcca_cor, mcca_cov
from .permutation import permutation_test
from .simulation import (
    simulate_factor_model_cor,
    simulate_factor_model_cov,
    simulate_v,
)
from .tensor import (
    hosvd,
    outer_prod,
    tnsr3d_rk1,
    tnsr_mat_prod,
    tnsr_rk1,
    tnsr_rk1_cp,
    tnsr_rk1_expand,
    tnsr_rk1_nrm,
    tnsr_vec_prod,
)

__version__ = "1.0.0"

__all__ = [
    "canon_scores",
    "check_arguments",
    "hessian",
    "hosvd",
    "kkt",
    "mcca_boot",
    "mcca_boot_ci",
    "mcca_cor",
    "mcca_cov",
    "mcca_init_cca",
    "mcca_init_random",
    "mcca_init_svd",
    "objective_cor",
    "objective_cov",
    "objective_gradient",
    "outer_prod",
    "permutation_test",
    "scale_v",
    "simulate_factor_model_cor",
    "simulate_factor_model_cov",
    "simulate_v",
    "tnsr3d_rk1",
    "tnsr_mat_prod",
    "tnsr_rk1",
    "tnsr_rk1_cp",
    "tnsr_rk1_expand",
    "tnsr_rk1_nrm",
    "tnsr_vec_prod",
]
