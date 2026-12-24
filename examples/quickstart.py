"""A complete analysis with tensormcca: simulation, fit, permutation test,
bootstrap confidence intervals and optimality diagnostics.

Run with:  python examples/quickstart.py
"""

import numpy as np

import tensormcca as tm

# Simulate three datasets measured on the same 50 individuals
# (a matrix, a 3-way array and a 4-way array) that share 2 factors.
# The last axis of each array indexes the individuals.
sim = tm.simulate_factor_model_cov(
    n=50, p=[6, (4, 5), (3, 4, 5)], r=2, score_cov=[6, 2], noise_cov=1, rng=1
)
x = sim.x
print("shapes of the datasets:", [xi.shape for xi in x])

# Tensor MCCA with two canonical components
fit = tm.mcca_cov(x, r=2)
print("objective values (sums of covariances):", np.round(fit.objective, 3))
print("canonical weights of dataset 1, component 0 (one vector per mode):")
for vec in fit.v[1, 0]:
    print("  ", np.round(vec, 3))

# Permutation test for the number of canonical components
test = tm.permutation_test(x, fit, nperm=99, rng=1)
print("corrected p-values:", test.pval_corrected)

# Bootstrap confidence intervals for the canonical weights
boot = tm.mcca_boot(x, fit, target="v", nboot=100, rng=1)
ci = tm.mcca_boot_ci(boot, type="percentile")
print("95% percentile intervals, dataset 0, component 0 (lower, upper):")
print(np.round(ci.v[0, 0].percentile, 3))

# Optimality diagnostics: the weights are orthogonal across components here,
# so the fit should satisfy the first-order optimality conditions
fit_w = tm.mcca_cov(x, r=2, ortho="weight")
res = tm.kkt(x, fit_w)
rel = np.linalg.norm(res.residuals, axis=0) / np.linalg.norm(res.grad_objective, axis=0)
print("relative KKT residuals of the two components:", np.round(rel, 6))

# Sum of correlations instead of covariances (many more individuals than
# variables are needed for the correlations to be well defined)
sim = tm.simulate_factor_model_cov(
    n=200, p=[5, (4, 5), (5, 4, 4)], r=2, score_cov=[4, 2], noise_cov=1, rng=2
)
fit_cor = tm.mcca_cor(sim.x, r=2)
print("sums of correlations (including the 3 variances):", np.round(fit_cor.objective, 3))
