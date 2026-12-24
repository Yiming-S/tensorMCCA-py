## Functions shared by the scripts that calculate the reference results with
## the R package tensorMCCA. The results are written as JSON files and read
## by the Python tests (tests/helpers.py).

suppressMessages({
	library(tensorMCCA)
	library(jsonlite)
})
ns <- asNamespace("tensorMCCA")

## ---------- serialization ----------

## Array: dimensions and values in column-major order
arr <- function(a) {
	a <- unname(a)
	list(dim = if (is.null(dim(a))) length(a) else dim(a), data = as.numeric(a))
}

## Canonical weights: [[component]][[dataset]][[mode]]
## (a single rank-1 tensor is written as a list of vectors)
vlist <- function(v) {
	if (is.numeric(v[[1]])) return(lapply(v, as.numeric))
	if (is.null(dim(v))) dim(v) <- c(length(v), 1)
	lapply(seq_len(ncol(v)), function(l) lapply(seq_len(nrow(v)),
		function(i) lapply(v[[i,l]], as.numeric)))
}

## Modes of the orthogonality constraints on weights (numbered from 1):
## [[dataset]][[component]][[component]]
modelist <- function(om) {
	d <- dim(om)
	lapply(1:d[1], function(i) lapply(1:d[2], function(k) lapply(1:d[3],
		function(l) as.numeric(om[[i,k,l]]))))
}

## Main results of a fit
fitlist <- function(fit) {
	list(v = vlist(fit$v), block_score = arr(fit$block.score),
		global_score = arr(fit$global.score),
		objective = as.numeric(fit$objective), iters = as.numeric(fit$iters),
		comp_order = as.numeric(fit$call.args$comp.order),
		r = as.numeric(fit$call.args$r))
}

## Complete fit, with the arguments of the call (read in Python with
## helpers.fit_from_r)
fit.full <- function(fit) {
	ca <- fit$call.args
	oc <- ca$ortho.cnstr
	ortho.cnstr <- if (is.null(oc)) {
		NULL
	} else if (length(dim(oc)) == 3) {
		list(kind = "modes", value = modelist(oc))
	} else {
		if (is.null(dim(oc))) dim(oc) <- c(length(oc), 1)
		list(kind = "arrays", value = lapply(seq_len(ncol(oc)), function(l)
			lapply(seq_len(nrow(oc)), function(i) arr(oc[[i,l]]))))
	}
	ia <- ca$init.args
	out <- fitlist(fit)
	out$call_args <- list(objective_type = ca$objective.type, r = ca$r,
		w = arr(ca$w), scope = ca$scope, ortho_type = ca$ortho.type,
		ortho_cnstr = ortho.cnstr, optim = ca$optim,
		init_method = ca$init.method,
		init_args = if (is.null(ia)) NULL else ia[setdiff(names(ia), c("w", "x"))],
		init_val = if (is.null(ca$init.val)) NULL else vlist(ca$init.val),
		maxit = ca$maxit, tol = ca$tol, sweep = ca$sweep, control = ca$control)
	out
}

## Random canonical weights for datasets of dimensions p (list)
randv <- function(p, r) {
	m <- length(p)
	v <- vector("list", m * r)
	dim(v) <- c(m, r)
	for (i in 1:m) for (l in 1:r) v[[i,l]] <- lapply(p[[i]], stats::rnorm)
	v
}

## Write the results
write.reference <- function(out, file) {
	write(toJSON(out, digits = NA, auto_unbox = FALSE, null = "null"), file)
	cat("written:", file, "(", round(file.size(file) / 1e6, 2), "MB )\n")
}

## ---------- recording random draws ----------

## The package calls rnorm() and runif() without importing them from 'stats',
## so the versions defined below in the global environment are found first.
## They return the same numbers as the original functions and record the
## underlying standard draws, which the Python tests replay
## (helpers.ReplayRNG) to compare the two packages on the same random numbers.
## Calls to sample() cannot be intercepted (it is found in 'base' first):
## repeat them in the script after set.seed() and record them with
## record.sample().

.draws <- list()
start.recording <- function() .draws <<- list()
recorded <- function() .draws
rnorm <- function(n, mean = 0, sd = 1) {
	z <- stats::rnorm(n)
	.draws[[length(.draws) + 1L]] <<- list(fn = "rnorm", values = z)
	mean + sd * z
}
runif <- function(n, min = 0, max = 1) {
	u <- stats::runif(n)
	.draws[[length(.draws) + 1L]] <<- list(fn = "runif", values = u)
	min + (max - min) * u
}
## indices are recorded as drawn by R (numbered from 1)
record.sample <- function(idx) {
	.draws[[length(.draws) + 1L]] <<- list(fn = "sample", values = idx)
	invisible(idx)
}
