## Reference results for the bootstrap (mcca.boot and mcca.boot.ci),
## calculated with the R package tensorMCCA. The output file bootstrap.json
## is read by the Python tests (tests/test_bootstrap.py).
##
## Usage: Rscript make_reference_bootstrap.R
## The R packages tensorMCCA and jsonlite must be installed.

here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "common.R"))

## ---------- serialization ----------

pyname <- function(name) gsub("[.-]", "_", name)

## Estimates of one bootstrap replicate or of the original sample.
## Missing values are written by jsonlite as "NA" and "NaN".
statlist <- function(b) {
	if (inherits(b, "error")) return(list(error = conditionMessage(b)))
	out <- list()
	if (!is.null(b$v)) out$v <- vlist(b$v)
	for (name in c("block.score.cov", "global.score.cov", "block.score.cor",
		"global.score.cor"))
		if (!is.null(b[[name]])) out[[pyname(name)]] <- arr(b[[name]])
	for (name in c("noise.cov", "noise.cor"))
		if (!is.null(b[[name]])) out[[pyname(name)]] <- lapply(b[[name]], arr)
	out
}

## Result of mcca.boot.ci. Canonical weights: [[component]][[dataset]].
## The attribute "nvalid" is written as an item.
cilist <- function(ci) {
	one <- function(z) {
		res <- lapply(z, arr)
		names(res) <- pyname(names(z))
		if (!is.null(attr(z, "nvalid"))) res$nvalid <- arr(attr(z, "nvalid"))
		res
	}
	out <- list()
	if (!is.null(ci$v))
		out$v <- lapply(seq_len(ncol(ci$v)), function(l)
			lapply(seq_len(nrow(ci$v)), function(i) one(ci$v[[i,l]])))
	for (name in c("block.score.cov", "block.score.cor", "noise.cov", "noise.cor"))
		if (!is.null(ci[[name]])) out[[pyname(name)]] <- lapply(ci[[name]], one)
	for (name in c("global.score.cov", "global.score.cor"))
		if (!is.null(ci[[name]])) out[[pyname(name)]] <- one(ci[[name]])
	out
}

## Value of an expression and the warnings it gives
capture <- function(expr) {
	warned <- character()
	value <- withCallingHandlers(expr, warning = function(w) {
		warned <<- c(warned, conditionMessage(w))
		invokeRestart("muffleWarning")
	})
	list(value = value, warned = warned)
}

## ---------- checks of the resampling indices ----------

## Copies of the bootstrap functions in which sample() records its result.
## The code of the functions is not changed.
recording.env <- function() {
	e <- new.env(parent = ns)
	for (name in c("mcca.boot", "mcca.boot.single")) {
		f <- get(name, envir = ns)
		environment(f) <- e
		assign(name, f, envir = e)
	}
	e$sample <- function(x, size, replace = FALSE)
		record.sample(base::sample(x, size, replace))
	e
}

## One bootstrap replicate calculated outside of mcca.boot from the indices
## of the resampled individuals
replicate.by.hand <- function(x, fit, idx, target, resample, control) {
	ca <- fit$call.args
	x <- lapply(x, function(xi) if (is.null(dim(xi))) matrix(xi, 1) else xi)
	m <- length(x)
	n <- length(idx)
	if (resample == "data") {
		xstar <- lapply(x, function(xi) {
			out <- matrix(xi, ncol = n)[, idx, drop = FALSE]
			dim(out) <- dim(xi)
			out
		})
	} else {
		resid <- ns$calculate.residuals(x, fit, matrix.out = TRUE)
		xstar <- lapply(1:m, function(i) {
			out <- (as.numeric(x[[i]]) - resid[[i]]) + resid[[i]][, idx, drop = FALSE]
			dim(out) <- dim(x[[i]])
			out
		})
	}
	init <- if (!is.null(ca$init.val)) ca$init.val else ca$init.method
	refit <- if (ca$objective.type == "cor") {
		mcca.cor(xstar, r = ca$r, w = ca$w, ortho = ca$ortho.type,
			optim = ca$optim, init = init, sweep = ca$sweep, maxit = ca$maxit,
			tol = ca$tol, control = ca$control)
	} else {
		mcca.cov(xstar, r = ca$r, w = ca$w, scope = ca$scope,
			ortho = ca$ortho.type, optim = ca$optim, init = init,
			sweep = ca$sweep, maxit = ca$maxit, tol = ca$tol,
			control = ca$control)
	}
	refit <- ns$align.signs(refit, fit$v)
	unbiased <- function(name) !identical(control[[name]], FALSE)
	out <- list()
	if ("v" %in% target) out$v <- refit$v
	type <- c("cov", "cor")[c("score.cov", "score.cor") %in% target]
	if (length(type) > 0)
		out <- c(out, ns$calculate.score.cov(refit, type,
			unbiased("unbiased.score.cov"), matrix.out = FALSE))
	type <- c("cov", "cor")[c("noise.cov", "noise.cor") %in% target]
	if (length(type) > 0)
		out <- c(out, ns$calculate.noise.cov(xstar, refit, type,
			unbiased("unbiased.noise.cov"), matrix.out = FALSE))
	out
}

## ---------- datasets ----------

set.seed(2025)
data <- list()
## A: three datasets sharing two factors (covariances, block constraints)
data$A <- simulate.factor.model.cov(n = 40, p = list(4, c(3,2), c(2,3,2)),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
## B: all modes of the tensor of order 3 have dimension 3 (global constraints)
data$B <- simulate.factor.model.cov(n = 40, p = list(3, c(3,3), c(3,3,3)),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
## G: many more individuals than variables and data of small scale
## (correlations: see the comments in make_reference_core.R)
data$G <- simulate.factor.model.cov(n = 120, p = list(3, c(3,3), c(3,3,3)),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
data$G <- lapply(data$G, "*", 0.1)
## G2: the first two datasets of G (no tensor of order 3: with orthogonal
## weights, the constraints would leave it a mode of dimension 2)
data$G2 <- data$G[1:2]
## P: four datasets
data$P <- simulate.factor.model.cov(n = 30, p = list(3, c(2,3), 4, c(3,2)),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
## N: the corrected covariance matrix of the global scores is indefinite
## (data of the test 'bootstrap.R' of the R package)
data$N <- list(rbind(c(-2, -3, 1, 2, 1, 2), c(-2, -3, 0, 0, 2, 2)),
	rbind(c(3, 1, 1, 3, -2, 3), c(2, -1, -1, 1, -3, 3)))
## V: a vector dataset (dataset with a single variable)
signal <- stats::rnorm(30)
data$V <- list(signal + stats::rnorm(30, sd = 0.5),
	matrix(stats::rnorm(90, sd = 0.7), 3, 30) + rep(signal, each = 3),
	array(stats::rnorm(120, sd = 0.7), c(2, 2, 30)) + rep(signal, each = 4))

out <- list(R = R.version.string, data = lapply(data, function(x) lapply(x, arr)))

## ---------- fits ----------

fits <- list()
fitdata <- list()
add.fit <- function(name, dset, fit) {
	fits[[name]] <<- fit
	fitdata[[name]] <<- dset
}
add.fit("A.block.score", "A", mcca.cov(data$A, r = 2))
add.fit("A.block.weight", "A", mcca.cov(data$A, r = 2, ortho = "weight", init = "svd"))
add.fit("A.w1", "A", mcca.cov(data$A, r = 2, w = 1, init = "svd"))
add.fit("A.grad", "A", mcca.cov(data$A, r = 2, ortho = "weight", optim = "grad.scale"))
add.fit("B.global.score", "B", mcca.cov(data$B, r = 2, scope = "global"))
add.fit("B.global.weight", "B", mcca.cov(data$B, r = 2, scope = "global",
	ortho = "weight", init = "svd"))
add.fit("G.cor.score", "G", mcca.cor(data$G, r = 2))
add.fit("G2.cor.weight", "G2", mcca.cor(data$G2, r = 2, ortho = "weight", init = "svd"))
## two pairs of datasets that are not linked by the objective weights
## (default initialization: mcca.init.svd is not determined in this case,
## because the singular vector that it calculates is zero up to rounding
## errors for one of the pairs)
wpairs <- matrix(0, 4, 4)
wpairs[1,2] <- wpairs[2,1] <- wpairs[3,4] <- wpairs[4,3] <- 1
add.fit("P.pairs", "P", mcca.cov(data$P, r = 2, w = wpairs))
## initial values given by the user
v0 <- randv(list(4, c(3,2), c(2,3,2)), 2)
add.fit("A.init.val", "A", mcca.cov(data$A, r = 2, init = v0))
## random initialization
set.seed(11)
add.fit("A.random", "A", mcca.cov(data$A, r = 2, init = "random"))
add.fit("N.nonpsd", "N", mcca.cov(data$N, r = 2, ortho = "weight", w = 1 + diag(2)))
add.fit("V.vector", "V", mcca.cov(data$V, r = 1, init = "svd"))
out$fits <- lapply(names(fits), function(name)
	list(name = name, data = fitdata[[name]], fit = fit.full(fits[[name]])))

## ---------- bootstrap ----------

all.targets <- c("v", "score.cov", "noise.cov", "score.cor", "noise.cor")
cases <- list()
add.case <- function(id, fitname, target = all.targets, resample = "data",
	nboot = 5, seed = 1, control = list(), ci = list(), predrawn = TRUE)
{
	fit <- fits[[fitname]]
	x <- data[[fitdata[[fitname]]]]
	n <- nrow(fit$block.score)

	## Indices of the resampled individuals: mcca.boot.single calls
	## sample(n, n, replace = TRUE) once per replicate
	set.seed(seed)
	idx <- lapply(seq_len(nboot), function(b) sample(n, n, replace = TRUE))
	set.seed(seed)
	res <- capture(mcca.boot(x, fit, target = target, resample = resample,
		nboot = nboot, parallel = FALSE, control = control))
	boot <- res$value
	stopifnot(length(boot$bootstrap) == nboot)

	## Check 1: the same call with copies of the bootstrap functions in which
	## sample() records its result gives the same result, and the recorded
	## indices are the ones drawn above (no other random draw in between).
	## With a random initialization, the uniform draws of each replicate come
	## after its indices: all the draws are then taken from this record.
	e <- recording.env()
	start.recording()
	set.seed(seed)
	boot2 <- suppressWarnings(e$mcca.boot(x, fit, target = target,
		resample = resample, nboot = nboot, parallel = FALSE, control = control))
	draws <- recorded()
	stopifnot(identical(boot2, boot))
	if (predrawn) {
		stopifnot(identical(lapply(draws, "[[", "values"), idx),
			all(sapply(draws, "[[", "fn") == "sample"))
		## Check 2: each replicate calculated outside of mcca.boot from
		## these indices
		for (b in seq_len(nboot)) {
			byhand <- suppressWarnings(replicate.by.hand(x, fit, idx[[b]],
				target, resample, control))
			stopifnot(isTRUE(all.equal(byhand, boot$bootstrap[[b]],
				tolerance = 1e-12)))
		}
	} else {
		stopifnot(sum(sapply(draws, "[[", "fn") == "sample") == nboot)
	}

	## Confidence intervals
	## (item 'keep': targets written to the file, all of them by default)
	cis <- lapply(ci, function(call) {
		res <- capture(mcca.boot.ci(boot, level = call$level, type = call$type))
		value <- res$value
		if (!is.null(call$keep)) value <- value[call$keep]
		list(level = call$level, type = call$type, value = cilist(value),
			warned = res$warned)
	})
	cases[[length(cases) + 1]] <<- list(id = id, fit = fitname,
		target = target, resample = resample, nboot = nboot, seed = seed,
		control = control, draws = draws,
		bootstrap = lapply(boot$bootstrap, statlist),
		original = statlist(boot$original), warned = res$warned, ci = cis)
	cat(sprintf("%-34s replicates %d  warnings %d\n", id, nboot, length(res$warned)))
}
types <- c("basic", "normal", "normal-debiased", "percentile")
biased <- list(unbiased.score.cov = FALSE, unbiased.noise.cov = FALSE)

## Covariances, block constraints
add.case("A block score data", "A.block.score", nboot = 6, seed = 101,
	ci = list(list(level = 0.95, type = types),
		list(level = 0.8, type = c("perc", "normal-deb"))))
add.case("A block weight residuals", "A.block.weight", resample = "residuals",
	nboot = 5, seed = 102, ci = list(list(level = 0.9, type = types)))
add.case("A block score data biased", "A.block.score", nboot = 4, seed = 103,
	control = biased, ci = list(list(level = 0.95, type = c("normal", "basic"))))
add.case("A block weight residuals biased", "A.block.weight",
	resample = "residuals", nboot = 4, seed = 104, control = biased)
add.case("A block score residuals", "A.block.score", resample = "residuals",
	nboot = 3, seed = 105)
add.case("A block weight data", "A.block.weight", nboot = 3, seed = 106,
	control = list(unbiased.noise.cov = FALSE))

## Targets one at a time
for (target in all.targets)
	add.case(paste("A single", target), "A.block.score", target = target,
		nboot = 3, seed = 110)
add.case("A cor targets", "A.block.score", target = c("score.cor", "noise.cor"),
	nboot = 3, seed = 111)
add.case("A cor targets biased", "A.block.weight",
	target = c("noise.cor", "score.cor"), nboot = 3, seed = 112,
	control = biased, ci = list(list(level = 0.95, type = "percentile")))
add.case("A partial targets", "A.block.score", target = c("score.cov", "noise.cov"),
	nboot = 3, seed = 113, control = list(unbiased.score.cov = FALSE))

## Other options of the fit. With w = 1 (variances in the objective), the
## result of the block update of a dataset of order 3 or more can jump
## between two values under perturbations of the size of rounding errors
## (optim.gen.cov), so the replicates of this case are only determined up to
## the tolerance of convergence: the Python tests compare them more loosely.
add.case("A w1", "A.w1", target = c("v", "score.cov", "score.cor"),
	nboot = 4, seed = 120)
add.case("A grad.scale", "A.grad", target = c("v", "score.cov"), nboot = 3,
	seed = 121)
add.case("A initial values", "A.init.val", target = c("v", "score.cov"),
	nboot = 4, seed = 122)
add.case("A random initialization", "A.random", target = c("v", "score.cov"),
	nboot = 4, seed = 123, predrawn = FALSE)

## Covariances, global constraints
add.case("B global score data", "B.global.score",
	target = c("v", "score.cov", "score.cor"), nboot = 5, seed = 130,
	ci = list(list(level = 0.95, type = types)))
add.case("B global weight residuals", "B.global.weight", resample = "residuals",
	nboot = 3, seed = 131)
add.case("B global score data biased", "B.global.score",
	target = c("score.cor", "noise.cov", "noise.cor"), nboot = 3, seed = 132,
	control = biased)
add.case("B global weight data", "B.global.weight",
	target = c("v", "score.cov"), nboot = 4, seed = 133)

## Correlations
add.case("G cor score data", "G.cor.score", nboot = 4, seed = 140,
	ci = list(list(level = 0.95, type = types, keep = c("v", "block.score.cov",
		"global.score.cov", "block.score.cor", "global.score.cor"))))
add.case("G cor score residuals biased", "G.cor.score",
	target = c("v", "score.cov", "score.cor", "noise.cor"),
	resample = "residuals", nboot = 3, seed = 141, control = biased)
add.case("G2 cor weight residuals", "G2.cor.weight", resample = "residuals",
	nboot = 5, seed = 142, ci = list(list(level = 0.9, type = types)))
add.case("G2 cor weight data biased", "G2.cor.weight", nboot = 4, seed = 143,
	control = biased)

## Datasets that are not linked by the objective weights: each pair of
## datasets has its own sign. (No case with global constraints: a component
## is then carried by one pair only and, in the replicates where it is not
## carried by the same pair as in the original fit, its inner product with
## the original weights is zero and its sign is left as fitted, that is,
## it is arbitrary.)
add.case("P pairs block", "P.pairs", target = c("v", "score.cov", "score.cor"),
	nboot = 6, seed = 150)

## Corrected covariance matrix of the global scores not positive semidefinite
add.case("N nonpsd one replicate", "N.nonpsd", target = "score.cor", nboot = 1,
	seed = 3)
add.case("N nonpsd", "N.nonpsd", target = c("score.cov", "score.cor"),
	nboot = 8, seed = 160, ci = list(list(level = 0.95, type = types)))

## Vector dataset
add.case("V vector data", "V.vector", target = c("v", "score.cov", "noise.cov"),
	nboot = 4, seed = 170, ci = list(list(level = 0.95, type = types)))
add.case("V vector residuals", "V.vector", resample = "residuals", nboot = 4,
	seed = 171)
out$cases <- cases

## ---------- confidence intervals of given bootstrap objects ----------

## Objects of the test 'bootstrap-ci.R' of the R package
synthetic <- list()
add.synthetic <- function(id, object, level = 0.95, type = types) {
	res <- capture(mcca.boot.ci(object, level = level, type = type))
	synthetic[[length(synthetic) + 1]] <<- list(id = id, level = level,
		type = type, original = statlist(object$original),
		bootstrap = lapply(object$bootstrap, statlist),
		value = cilist(res$value), warned = res$warned)
}
for (components in 1:2) {
	weights <- matrix(vector("list", 3L * components), 3L, components)
	for (component in seq_len(components)) {
		weights[[1,component]] <- list(c(1,2,3) * component)
		weights[[2,component]] <- list(c(.5,1) * component, c(.2,.4,.6))
		weights[[3,component]] <- list(c(.1,.2), c(.3,.4) * component, c(.5,.6))
	}
	replicas <- lapply(c(-.3,-.1,.1,.3), function(delta) {
		current <- weights
		for (component in seq_len(components)) for (block in 1:3)
			current[[block,component]][[1]] <- current[[block,component]][[1]] + delta
		list(v = current)
	})
	add.synthetic(paste("weights", components),
		list(original = list(v = weights), bootstrap = replicas))
	original <- list(block.score.cov = matrix(seq_len(10L * components), 10L, components),
		global.score.cov = seq_len(components * (components + 1L) / 2),
		block.score.cor = matrix(seq_len(6L * components) / 100, 6L, components),
		global.score.cor = seq_len(components * (components - 1L) / 2) / 100,
		noise.cov = list(3, 1:10), noise.cor = list(numeric(0), (1:6) / 100))
	replicas <- lapply(c(-.03,-.01,.01,.03), function(delta) {
		lapply(original, function(target) {
			if (is.list(target)) lapply(target, function(x) x + delta) else target + delta
		})
	})
	add.synthetic(paste("matrices", components),
		list(original = original, bootstrap = replicas))
	add.synthetic(paste("matrices", components, "level 0.5"),
		list(original = original, bootstrap = replicas), level = 0.5,
		type = c("percentile", "normal"))
}
original <- list(block.score.cor = matrix(.5, 1L, 3L), global.score.cor = c(.1, .2, .3))
replicas <- lapply(c(-.03, -.01, .01, .03, NA), function(delta) {
	list(block.score.cor = original$block.score.cor,
		global.score.cor = original$global.score.cor + delta)
})
add.synthetic("undefined in one replicate",
	list(original = original, bootstrap = replicas))
missing <- original
missing$global.score.cor[] <- NA_real_
add.synthetic("undefined in the original sample",
	list(original = missing, bootstrap = replicas))
add.synthetic("undefined in all replicates",
	list(original = original, bootstrap = replicas[5]))
noise <- list(v = matrix(list(list(c(1, 2))), 1L, 1L),
	noise.cor = list(c(.1, .2, .3), numeric(0)))
replicas <- lapply(1:6, function(b) {
	draw <- noise
	draw$v[[1]][[1]] <- draw$v[[1]][[1]] + b / 10
	draw$noise.cor[[1]] <- draw$noise.cor[[1]] + (b - 3) / 100
	if (b <= 2) draw$noise.cor[[1]][2] <- NaN
	draw
})
add.synthetic("undefined noise correlations",
	list(original = noise, bootstrap = replicas))
add.synthetic("single replicate",
	list(original = list(noise.cov = list(10)),
		bootstrap = list(list(noise.cov = list(7)))),
	type = c("bas", "normal", "normal-deb", "perc"))
out$synthetic <- synthetic

## Quantiles and normal quantiles used by the intervals
set.seed(7)
xq <- stats::rnorm(23)
probs <- c(0.005, 0.025, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95, 0.975, 0.995)
out$quantile <- list(x = xq, probs = probs,
	value = as.numeric(quantile(xq, probs, names = FALSE)),
	qnorm = qnorm(probs))

write.reference(out, file.path(here, "bootstrap.json"))
