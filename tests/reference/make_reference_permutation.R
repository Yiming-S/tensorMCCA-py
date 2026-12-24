## Reference results for the permutation test, calculated with the R package
## tensorMCCA. The output file permutation.json is read by the Python tests.
##
## Usage: Rscript make_reference_permutation.R
## The R packages tensorMCCA and jsonlite must be installed.

here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "common.R"))

## ---------- recording the refits ----------

## permutation.test calls the internal function mcca.perm once per permutation
## and per component, with the permuted (deflated) data. The function is
## replaced by a version that also records its arguments, its result, the
## random numbers drawn during the call (random initialization) and the
## number of iterations of the block coordinate ascent (which draws random
## numbers in each iteration if sweep = "random").

.iters <- NULL
record.iters <- function(name) {
	orig <- get(name, ns)
	assignInNamespace(name, function(...) {
		out <- orig(...)
		.iters <<- out$iters
		out
	}, ns = "tensorMCCA")
}
for (name in c("mcca.cov.bca.block", "mcca.cov.bca.global", "mcca.cor.bca"))
	record.iters(name)

perm.orig <- ns$mcca.perm
.calls <- list()
perm.recorder <- function(x, object, l) {
	before <- length(recorded())
	.iters <<- NULL
	value <- perm.orig(x, object, l)
	.calls[[length(.calls) + 1L]] <<- list(x = x, l = l, value = value,
		init.val = object$call.args$init.val, iters = .iters,
		draws = tail(recorded(), length(recorded()) - before))
	value
}
assignInNamespace("mcca.perm", perm.recorder, ns = "tensorMCCA")

## Centered data, as calculated in permutation.test
center <- function(x) {
	for (i in seq_along(x)) {
		if (is.vector(x[[i]])) dim(x[[i]]) <- c(1L, length(x[[i]]))
		d <- length(dim(x[[i]])) - 1L
		xbar <- rowMeans(x[[i]], dims = d)
		if (any(abs(xbar) > 1e-16)) x[[i]] <- x[[i]] - as.vector(xbar)
	}
	x
}

## ---------- datasets ----------

## The datasets are chosen so that the results of the R package are well
## defined (see the comments on the datasets in make_reference_core.R):
## - with correlations, many more individuals than variables and data of
##   small scale (mcca.init.cca compares singular values to 1e-14 whatever
##   the scale of the data);
## - canonical tensors of order 3 keep all their modes of dimension 3 or more
##   with correlations or global constraints, also after the reduction by
##   orthogonality constraints on weights (tnsr3d.rk1 scales its starting
##   point incorrectly when a mode has dimension 2 or less and scale = FALSE);
## - at most 5 datasets (exhaustive search in mcca.init.cca).

set.seed(1234)
data <- list()
## A: three datasets sharing three factors (covariances)
data$A <- simulate.factor.model.cov(n = 30, p = list(5, c(3,4), c(4,3,3)),
	r = 3, score.cov = c(5,3,2), noise.cov = 1)$x
## E: a dataset given as a vector
sig <- stats::rnorm(30)
data$E <- list(sig + stats::rnorm(30),
	outer(c(1,-1,0.5,0), sig) + matrix(stats::rnorm(4*30), 4, 30),
	outer(outer(c(1,0.5,-1), c(1,1,-1)), sig) + array(stats::rnorm(3*3*30), c(3,3,30)))
## E1: the same data, the first dataset given as a matrix with one row
data$E1 <- data$E
dim(data$E1[[1]]) <- c(1, 30)
## G: many more individuals than variables, small scale (correlations)
data$G <- simulate.factor.model.cov(n = 120, p = list(4, c(3,4), c(4,3,3)),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
data$G <- lapply(data$G, "*", 0.1)
## N: uncentered data without common signal
data$N <- list(matrix(stats::rnorm(4*24), 4, 24) + 1,
	array(stats::rnorm(3*3*24), c(3,3,24)) - 2)
## Z, D: data of the tests of the R package (tests/permutation.R)
z <- c(-1, 1, -1, 1)
u <- c(-1, -1, 1, 1)
data$Z <- rep(list(rbind(3 * z, u)), 2)
D <- array(0, c(2, 2, 4))
D[1, 1, ] <- 3 * z
D[2, 2, ] <- u
data$D <- list(D, D)

out <- list(R = R.version.string, data = lapply(data, function(x) lapply(x, arr)))

## ---------- cases ----------

cases <- list()
add.case <- function(id, fn, dset, args, nperm = 5, init = NULL,
	reordered = FALSE) {
	x <- data[[dset]]
	args0 <- args
	if (!is.null(init)) args$init <- init
	set.seed(2024) # for the random initialization of the fit
	fit <- do.call(fn, c(list(x = x), args))
	r <- fit$call.args$r
	## cases meant for components returned in another order than calculated
	stopifnot(reordered == !identical(as.numeric(fit$call.args$comp.order),
		as.numeric(seq_len(r))))
	ca <- fit$call.args
	m <- length(x)
	n <- if (is.vector(x[[1]])) length(x[[1]]) else tail(dim(x[[1]]), 1)
	d <- sapply(x, function(xi) max(1L, length(dim(xi)) - 1L)) # numbers of modes

	## Permutation test
	.calls <<- list()
	start.recording()
	test <- permutation.test(x, fit, nperm = nperm, parallel = FALSE)
	calls <- .calls
	stopifnot(length(calls) == nperm * r, nperm >= 2)

	## Permutations. sample() cannot be intercepted: the permutations are
	## drawn again here, in the order of the loops of permutation.test.
	## They are checked against the data that the function passed to the
	## refits: put back in their original order, these data must be the
	## centered data (first component) or the same deflated data for all
	## permutations (other components). The other random numbers of the
	## refits are drawn again too, which keeps the random number generator
	## in the state it had in permutation.test.
	xc <- center(x)
	base <- vector("list", r)
	base[[1]] <- lapply(xc, as.numeric)
	draws <- list()
	stat <- matrix(, nperm, r)
	count <- 0
	for (j in 1:nperm) {
		set.seed(j)
		for (l in 1:r) {
			count <- count + 1
			call <- calls[[count]]
			stopifnot(call$l == l)
			unpermuted <- vector("list", m)
			for (i in 1:m) {
				idx <- sample(n)
				draws[[length(draws) + 1L]] <- list(fn = "sample", values = idx)
				xi <- call$x[[i]]
				dim(xi) <- c(length(xi) / n, n)
				xi[, idx] <- xi
				unpermuted[[i]] <- as.numeric(xi)
			}
			if (is.null(base[[l]])) base[[l]] <- unpermuted
			stopifnot(identical(unpermuted, base[[l]]))
			## Random numbers drawn by the refit (random initialization)
			for (draw in call$draws) {
				stopifnot(draw$fn == "runif")
				stopifnot(identical(stats::runif(length(draw$values)), draw$values))
				draws[[length(draws) + 1L]] <- draw
			}
			## Random sweeps of the refit. In each iteration: a random order
			## of the datasets (block constraints) or, for each group of
			## variables, a random mode of each dataset (global constraints)
			if (ca$sweep == "random") {
				stopifnot(ca$optim == "bca", !is.null(call$iters))
				for (it in seq_len(call$iters)) {
					if (ca$scope == "block") {
						draws[[length(draws) + 1L]] <- list(fn = "sample",
							values = sample(m))
					} else {
						for (g in seq_len(prod(d))) for (i in 1:m)
							draws[[length(draws) + 1L]] <- list(fn = "sample",
								values = sample.int(d[i], size = 1))
					}
				}
			}
			stat[j,l] <- call$value
		}
	}
	stopifnot(identical(stat, unname(test$objective.perm)))

	## Starting weights prepared by permutation.test. With block orthogonality
	## constraints on weights, those of the components after the first are
	## expressed in bases of the spaces orthogonal to the previous canonical
	## vectors. These bases are not unique: the starting weights are written
	## in the original space.
	init.val <- calls[[1]]$init.val
	if (!is.null(init.val) && r > 1 && ca$ortho.type == "weight" &&
		ca$scope == "block") {
		for (l in 2:r) {
			cnstr <- ns$set.ortho.mat(v = fit$v[, 1:(l-1)],
				modes = ca$ortho.cnstr[, 1:(l-1), l])
			init.val[,l] <- ns$tnsr.rk1.mat.prod(init.val[,l], cnstr$mat,
				cnstr$modes, transpose.mat = TRUE)
		}
	}

	if (!is.null(args0$w) && is.matrix(args0$w)) args0$w <- arr(args0$w)
	cases[[length(cases) + 1L]] <<- list(id = id, fn = fn, data = dset,
		args = args0, nperm = nperm, fit = fit.full(fit), draws = draws,
		init_val = if (is.null(init.val)) NULL else vlist(init.val),
		objective = as.numeric(test$objective),
		objective_perm = arr(test$objective.perm),
		pval_uncorrected = as.numeric(test$pval.uncorrected),
		pval_corrected = as.numeric(test$pval.corrected))
	cat(sprintf("%-34s r = %d  order = %s  p = %s\n", id, r,
		paste(fit$call.args$comp.order, collapse = ""),
		paste(round(test$pval.uncorrected, 2), collapse = " ")))
}

## mcca.cov: scope x orthogonality x initialization
for (scope in c("block", "global")) {
for (ortho in c("score", "weight")) {
for (init in c("cca", "svd")) {
	add.case(paste("cov A", scope, ortho, init), "mcca.cov", "A",
		list(r = 3, scope = scope, ortho = ortho, init = init))
}}}

## Objective weights
wmat <- matrix(c(1,2,0.5, 2,0,1, 0.5,1,2), 3, 3)
add.case("cov A wmat block score", "mcca.cov", "A", list(r = 2, w = wmat))
add.case("cov A wmat block weight svd", "mcca.cov", "A",
	list(r = 2, w = wmat, ortho = "weight", init = "svd"))
add.case("cov A wmat global weight", "mcca.cov", "A",
	list(r = 2, w = wmat, scope = "global", ortho = "weight"))
add.case("cov A wmat global score svd", "mcca.cov", "A",
	list(r = 2, w = wmat, scope = "global", init = "svd"))
add.case("cov A w1 block score", "mcca.cov", "A", list(r = 2, w = 1))
add.case("cov A w1 global weight", "mcca.cov", "A",
	list(r = 2, w = 1, scope = "global", ortho = "weight"))

## A dataset given as a vector. With block orthogonality constraints on
## weights and more than one component, mcca.cov stops with an error if a
## dataset has a single variable (set.ortho.mat): this case is left out.
add.case("cov E block score", "mcca.cov", "E", list(r = 2))
add.case("cov E block score svd", "mcca.cov", "E", list(r = 2, init = "svd"))
add.case("cov E global score", "mcca.cov", "E", list(r = 2, scope = "global"))
add.case("cov E global weight svd", "mcca.cov", "E",
	list(r = 2, scope = "global", ortho = "weight", init = "svd"))

## Uncentered data, one component
add.case("cov N r1", "mcca.cov", "N", list(r = 1))
add.case("cov N weight alldim", "mcca.cov", "N", list(r = 2, ortho = "weight",
	control = list(ortho = list(method = "alldim"))))

## Other options of the fit
add.case("cov A weight maxdim", "mcca.cov", "A", list(r = 3, ortho = "weight",
	control = list(ortho = list(method = "maxdim"))))
add.case("cov A weight cnstr", "mcca.cov", "A", list(r = 3, ortho = "weight",
	control = list(ortho = list(cnstr = c(1,2,3)))))
add.case("cov A init options", "mcca.cov", "A", list(r = 2, init = "svd",
	control = list(init = list(k = 4, maxit = 5))))
add.case("cov A maxit tol", "mcca.cov", "A", list(r = 2, maxit = 4, tol = 1e-3))
add.case("cov A grad.scale", "mcca.cov", "A",
	list(r = 2, ortho = "weight", optim = "grad.scale"), nperm = 3)
add.case("cov A grad.rotate", "mcca.cov", "A",
	list(r = 2, ortho = "weight", optim = "grad.rotate"), nperm = 3)
add.case("cov A grad.scale global", "mcca.cov", "A",
	list(r = 1, scope = "global", optim = "grad.scale"), nperm = 3)
## random initialization and random sweeps
add.case("cov A random", "mcca.cov", "A", list(r = 2, init = "random"))
add.case("cov A random global weight", "mcca.cov", "A",
	list(r = 2, init = "random", scope = "global", ortho = "weight"))
add.case("cov A sweep random", "mcca.cov", "A", list(r = 2, sweep = "random"))
add.case("cov A sweep random global", "mcca.cov", "A", list(r = 2,
	scope = "global", ortho = "weight", init = "random", sweep = "random"))

## Starting weights given by the user
pA <- list(5, c(3,4), c(4,3,3))
set.seed(99)
v0 <- randv(pA, 2)
for (scope in c("block", "global")) {
for (ortho in c("score", "weight")) {
	add.case(paste("cov A init matrix", scope, ortho), "mcca.cov", "A",
		list(r = 3, scope = scope, ortho = ortho), init = v0)
}}
add.case("cov A init list block score", "mcca.cov", "A", list(r = 2),
	init = v0[,2])
add.case("cov A init list block weight", "mcca.cov", "A",
	list(r = 2, ortho = "weight"), init = v0[,2])
add.case("cov A init matrix wmat", "mcca.cov", "A", list(r = 2, w = wmat),
	init = v0)
## the same starting weights for two components: the second ones do not
## satisfy the orthogonality constraints
fitA <- mcca.cov(data$A, r = 2, init = "svd")
vsame <- cbind(fitA$v[,1], fitA$v[,1])
add.case("cov A init same score", "mcca.cov", "A", list(r = 2), init = vsame)
add.case("cov A init same weight", "mcca.cov", "A",
	list(r = 2, ortho = "weight"), init = vsame)
## starting weights of a dataset with a single variable: those of the second
## component are removed by the orthogonality constraints on scores. (The
## dataset is given as a matrix: mcca.cov does not accept starting weights
## for a dataset given as a vector.)
set.seed(7)
v0 <- randv(list(1, 4, c(3,3)), 2)
add.case("cov E1 init matrix block score", "mcca.cov", "E1", list(r = 2),
	init = v0)
add.case("cov E1 init matrix global score", "mcca.cov", "E1",
	list(r = 2, scope = "global"), init = v0)
## components returned in another order than they were calculated (few
## iterations from random starting weights; the third component reuses the
## second column of starting weights). With so few iterations the results
## depend much on the starting weights.
set.seed(8)
v0 <- randv(pA, 2)
add.case("cov A reordered block score", "mcca.cov", "A", list(r = 3, maxit = 1),
	init = v0, reordered = TRUE)
add.case("cov A reordered block weight", "mcca.cov", "A",
	list(r = 3, ortho = "weight", maxit = 1), init = v0, reordered = TRUE)
add.case("cov A reordered global score", "mcca.cov", "A",
	list(r = 3, scope = "global", maxit = 2), init = v0, reordered = TRUE)
add.case("cov A reordered global weight", "mcca.cov", "A",
	list(r = 3, scope = "global", ortho = "weight", maxit = 2), init = v0,
	reordered = TRUE)

## Data of the tests of the R package
## components returned in another order than they were calculated
start <- matrix(rep(list(list(c(1, 0)), list(c(0, 1))), each = 2), nrow = 2)
add.case("cov Z init order", "mcca.cov", "Z", list(r = 2), nperm = 8,
	init = start)
add.case("cov Z init reordered score", "mcca.cov", "Z", list(r = 2), nperm = 8,
	init = start[, 2:1], reordered = TRUE)
add.case("cov Z init reordered weight", "mcca.cov", "Z",
	list(r = 2, ortho = "weight"), nperm = 8, init = start[, 2:1],
	reordered = TRUE)
## starting values removed by the constraints and replaced
e1 <- c(1, 0)
e2 <- c(0, 1)
first <- rep(list(list(e1, e1)), 2)
second <- rep(list(list(e2, e2)), 2)
removed <- second
removed[[1]] <- first[[1]] # direction of the first component
add.case("cov D init removed", "mcca.cov", "D", list(r = 2), nperm = 8,
	init = cbind(first, removed))
add.case("cov D init removed w1", "mcca.cov", "D", list(r = 2, w = 1),
	nperm = 8, init = cbind(first, removed))
add.case("cov D init removed weight", "mcca.cov", "D",
	list(r = 2, ortho = "weight"), nperm = 8, init = cbind(first, removed))

## mcca.cor
for (ortho in c("score", "weight")) {
for (init in c("cca", "svd")) {
	add.case(paste("cor G", ortho, init), "mcca.cor", "G",
		list(r = 2, ortho = ortho, init = init))
}}
add.case("cor G wmat score", "mcca.cor", "G", list(r = 2, w = wmat))
add.case("cor G wmat weight svd", "mcca.cor", "G",
	list(r = 2, w = wmat, ortho = "weight", init = "svd"))
add.case("cor G grad.scale", "mcca.cor", "G", list(r = 1, optim = "grad.scale"),
	nperm = 3)
add.case("cor G grad.scale weight", "mcca.cor", "G",
	list(r = 2, ortho = "weight", optim = "grad.scale"), nperm = 3)
add.case("cor G random sweep random", "mcca.cor", "G",
	list(r = 2, init = "random", sweep = "random"))
pG <- list(4, c(3,4), c(4,3,3))
set.seed(98)
v0 <- randv(pG, 2)
add.case("cor G init matrix score", "mcca.cor", "G", list(r = 2), init = v0)
add.case("cor G init matrix weight", "mcca.cor", "G",
	list(r = 2, ortho = "weight"), init = v0)
add.case("cor G init list score", "mcca.cor", "G", list(r = 2), init = v0[,1])
## components returned in another order than they were calculated
set.seed(28)
v0 <- randv(pG, 2)
add.case("cor G reordered score", "mcca.cor", "G", list(r = 2, maxit = 1),
	init = v0, reordered = TRUE)
add.case("cor G reordered weight", "mcca.cor", "G",
	list(r = 2, ortho = "weight", maxit = 1), init = v0, reordered = TRUE)

out$cases <- cases
write.reference(out, file.path(here, "permutation.json"))
