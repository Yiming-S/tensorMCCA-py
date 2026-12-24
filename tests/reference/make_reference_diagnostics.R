## Reference results for the optimality diagnostics 'kkt' and 'hessian',
## calculated with the R package tensorMCCA. The output file diagnostics.json
## is read by the Python tests (tests/test_diagnostics.py).
##
## Usage: Rscript make_reference_diagnostics.R
## The R packages tensorMCCA and jsonlite must be installed.

here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "common.R"))

## ---------- serialization ----------

## Result of kkt(). 'aliased' gives, for each component, the constraints
## (columns, numbered from 1) that qr() finds redundant: their multipliers
## are NA in qr.coef() and zero in the result of kkt().
kktlist <- function(g) {
	aliased <- lapply(seq_along(g$grad.constraints), function(l)
		as.numeric(which(is.na(qr.coef(qr(g$grad.constraints[[l]]),
			g$grad.objective[,l])))))
	list(grad_objective = arr(g$grad.objective),
		grad_constraints = lapply(g$grad.constraints, arr),
		multipliers = lapply(g$multipliers, arr),
		residuals = arr(g$residuals), aliased = aliased)
}

## Result of hessian(). The Hessian matrices are symmetric: their lower
## triangles are saved (diagonal included, in column-major order) with the
## largest difference between the matrices and their transposes. The
## projected matrices depend on the basis chosen for the space orthogonal to
## the constraint gradients: only their dimensions and eigenvalues (in
## decreasing order) are saved.
eigvals <- function(a) {
	if (nrow(a) == 0) return(numeric(0))
	eigen((a + t(a)) / 2, symmetric = TRUE, only.values = TRUE)$values
}
projlist <- function(h) {
	list(projH_dim = lapply(h$projH, function(a) as.numeric(dim(a))),
		projH_eig = lapply(h$projH, eigvals))
}
hesslist <- function(h) {
	pp <- dim(h$H)[1]
	H <- lapply(seq_len(dim(h$H)[3]), function(l) matrix(h$H[,,l], pp, pp))
	c(list(H_dim = as.numeric(dim(h$H)),
		H_lower = lapply(H, function(a) a[lower.tri(a, diag = TRUE)]),
		H_asym = max(sapply(H, function(a) max(abs(a - t(a)))))), projlist(h))
}

## A fit must be obtained without warning: the diagnostics take the fit
## as given, but the reference fits should be well defined
clean <- function(expr) withCallingHandlers(expr, warning = function(w)
	stop("warning while fitting: ", conditionMessage(w)))

data <- list()
cases <- list()
store <- list() # data, fits and results in R, by case
## 'shift' is added to the data before the fit and the diagnostics
## 'scale.lambda': the Hessian is also calculated with the Lagrange
## multipliers multiplied by this number, to check the argument 'grad'
add.fit <- function(id, fn, dset, x, fit, shift = 0, scale.lambda = NULL) {
	g <- kkt(x, fit)
	h <- hessian(x, fit, g)
	stopifnot(isTRUE(all.equal(h, hessian(x, fit))))
	out <- list(id = id, fn = fn, data = dset, shift = shift,
		fit = fit.full(fit), kkt = kktlist(g), hessian = hesslist(h))
	if (!is.null(scale.lambda)) {
		g2 <- g
		g2$multipliers <- lapply(g$multipliers, "*", scale.lambda)
		out$scale_lambda <- scale.lambda
		out$hessian_scaled <- hesslist(hessian(x, fit, g2))
	}
	cases[[length(cases) + 1]] <<- out
	store[[id]] <<- list(x = x, fit = fit, g = g, h = h)
	invisible(fit)
}
add.case <- function(id, fn, dset, args, shift = 0, scale.lambda = NULL) {
	x <- lapply(data[[dset]], "+", shift)
	fit <- clean(do.call(fn, c(list(x = x), args)))
	add.fit(id, fn, dset, x, fit, shift, scale.lambda)
}

## ---------- datasets ----------

set.seed(2025)
z <- c(-1, 1, -1, 1)
u <- c(-1, -1, 1, 1)
## A: datasets of orders 1, 2, 3 sharing two factors (covariances)
data$A <- simulate.factor.model.cov(n = 40, p = list(4, c(3,4), c(3,3,4)),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
## G: many more individuals than variables, data of small scale
## (correlations). No mode of dimension 3 or less in the dataset of order 3:
## with orthogonality constraints on weights, the data are reduced by one
## dimension per constraint and tnsr3d.rk1 starts from a wrongly scaled
## point when a mode has dimension 2.
data$G <- simulate.factor.model.cov(n = 120, p = list(4, c(3,4), c(4,4,4)),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
data$G <- lapply(data$G, "*", 0.1)
## V: a dataset given as a vector (first), V2: the same in second position
data$V <- list(stats::rnorm(50), matrix(stats::rnorm(4*50), 4, 50),
	array(stats::rnorm(3*4*50), c(3,4,50)))
data$V <- lapply(data$V, "*", 0.1)
data$V2 <- data$V[c(2,1,3)]
## C: five datasets
data$C <- simulate.factor.model.cov(n = 60, p = list(3, c(2,3), 4, c(3,2), 2),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
data$C <- lapply(data$C, "*", 0.1)
## D: a dataset of order 4
data$D <- simulate.factor.model.cov(n = 60, p = list(c(2,2,2,2), c(2,3), 3),
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
data$D <- lapply(data$D, "*", 0.1)
## Small datasets of the tests of the R package (tests/diagnostics.R)
data$T1 <- list(rbind(2 * z, u), rbind(2 * z, u / 2))
data$T1s <- lapply(data$T1, function(block) block + c(0, 10))
D <- array(0, c(2, 2, 4))
D[1, 1, ] <- z
for (s in c(0.5, 1, 2)) data[[paste0("T2_", s)]] <- list(s * D, s * D)
D <- array(0, c(2, 2, 4))
D[1, 1, ] <- 5 * z
D[2, 2, ] <- u
D[1, 2, ] <- 2 * z * u
data$T3 <- list(D, D)
for (m in 2:4) data[[paste0("T4_", m)]] <- lapply(1:m, function(i) rbind(i * z))
data$T5 <- list(rbind(z, u), rbind(2 * z))
for (m in 2:3) for (s in c(1, 1e-6, 1e-9, 1e-11)) {
	x <- rep(list(rbind(z, u / 2)), m)
	x[[1]] <- s * x[[1]]
	if (m == 3) x[[2]] <- s * x[[2]]
	data[[paste0("T6_", m, "_", s)]] <- x
}
data$T7a <- list(z + 2 * u, rbind(2 * z + u, u))
data$T7b <- data$T7a[2:1]
data$T7am <- list(rbind(z + 2 * u), rbind(2 * z + u, u))
data$T7bm <- data$T7am[2:1]

wmat <- matrix(c(1,2,0.5, 2,0,1, 0.5,1,2), 3, 3)

## ---------- main cases ----------

## All types of constraints and r = 1, 2, 3
for (r in 1:3) {
	for (scope in c("block", "global")) {
	for (ortho in c("score", "weight")) {
		add.case(paste("cov A", scope, ortho, r), "mcca.cov", "A",
			list(r = r, scope = scope, ortho = ortho))
	}}
	for (ortho in c("score", "weight")) {
		add.case(paste("cor G", ortho, r), "mcca.cor", "G",
			list(r = r, ortho = ortho))
	}
}

## Objective weights with nonzero diagonal
for (scope in c("block", "global")) {
for (ortho in c("score", "weight")) {
	add.case(paste("cov A wmat", scope, ortho), "mcca.cov", "A",
		list(r = 2, w = wmat, scope = scope, ortho = ortho), scale.lambda = 2)
}}
for (ortho in c("score", "weight")) {
	add.case(paste("cor G wmat", ortho), "mcca.cor", "G",
		list(r = 2, w = wmat, ortho = ortho), scale.lambda = 2)
}

## A dataset given as a vector. With orthogonality constraints on scores in
## each dataset, the canonical weight of the vector dataset is zero for the
## components after the first and its scaling constraint is redundant.
## (mcca.cov with constraints on weights in each dataset and mcca.cor stop
## with an error for r > 1 with these data.)
add.case("cov V block r1", "mcca.cov", "V", list(r = 1))
add.case("cov V global r1", "mcca.cov", "V",
	list(r = 1, scope = "global", ortho = "weight"))
add.case("cov V global score r2", "mcca.cov", "V", list(r = 2, scope = "global"))
for (dset in c("V", "V2")) {
	add.case(paste("cor", dset, "r1"), "mcca.cor", dset, list(r = 1))
	add.case(paste("cov", dset, "block score r3"), "mcca.cov", dset, list(r = 3),
		scale.lambda = 1.5)
	add.case(paste("cov", dset, "global weight r3"), "mcca.cov", dset,
		list(r = 3, scope = "global", ortho = "weight"))
}

## Modes of the orthogonality constraints on weights. With constraints in
## all modes, the last component of the first fit is zero in two datasets.
add.case("cov A weight alldim r4", "mcca.cov", "A", list(r = 4, ortho = "weight",
	control = list(ortho = list(method = "alldim"))))
add.case("cov A weight maxdim r2", "mcca.cov", "A", list(r = 2, ortho = "weight",
	control = list(ortho = list(method = "maxdim"))))
add.case("cov A weight cnstr r3", "mcca.cov", "A", list(r = 3, ortho = "weight",
	control = list(ortho = list(cnstr = c(1,2,3)))))
add.case("cor G weight alldim r2", "mcca.cor", "G", list(r = 2, ortho = "weight",
	control = list(ortho = list(method = "alldim"))))

## Five datasets
add.case("cov C block weight", "mcca.cov", "C", list(r = 2, ortho = "weight"))
add.case("cov C block score", "mcca.cov", "C", list(r = 2))
add.case("cov C global score", "mcca.cov", "C", list(r = 2, scope = "global"))
add.case("cor C score", "mcca.cor", "C", list(r = 2))

## A dataset of order 4
add.case("cov D block weight", "mcca.cov", "D", list(r = 2, ortho = "weight"))
add.case("cov D global score", "mcca.cov", "D", list(r = 2, scope = "global"))
## mcca.cor stops with an error for a dataset of order 4 (in optim.gen.cor).
## The diagnostics for correlations are calculated for the canonical weights
## of the first fit, scaled so that the canonical scores have variance 1:
## not a solution, the diagnostics take the fit as given.
for (ortho in c("weight", "score")) {
	s <- store[["cov D block weight"]]
	fit <- s$fit
	fit$v <- scale.v(fit$v, type = "var", x = s$x)
	fit$block.score <- canon.scores(s$x, fit$v)
	fit$global.score <- apply(fit$block.score, c(1, 3), mean)
	fit$call.args$objective.type <- "cor"
	fit$call.args$ortho.type <- ortho
	fit$call.args$w <- matrix(1, 3, 3)
	add.fit(paste("cor D", ortho, "(not a solution)"), "mcca.cor", "D", s$x, fit)
}

## Data that are not centered
add.case("cov A shifted block weight", "mcca.cov", "A",
	list(r = 2, ortho = "weight"), shift = 3)
add.case("cov A shifted global score", "mcca.cov", "A",
	list(r = 2, scope = "global"), shift = 3)
add.case("cor G shifted score", "mcca.cor", "G", list(r = 2), shift = -0.2)

## Another optimization method, fits stopped before convergence (the KKT
## residuals are then far from zero)
add.case("cov A grad.rotate", "mcca.cov", "A", list(r = 1, optim = "grad.rotate"))
add.case("cov A maxit 1 block weight", "mcca.cov", "A",
	list(r = 2, ortho = "weight", init = "svd", maxit = 1))
add.case("cov A maxit 1 global score", "mcca.cov", "A",
	list(r = 2, scope = "global", init = "svd", maxit = 1))
add.case("cor G maxit 1 score", "mcca.cor", "G", list(r = 2, init = "svd", maxit = 1))

## ---------- components that are not in the order of calculation ----------

## Random starting points on pure noise, as in the tests of the R package:
## the first reordered fit of each type is kept, with its data
types <- list(
	"cov block weight" = list("mcca.cov", list(ortho = "weight")),
	"cov global weight" = list("mcca.cov", list(scope = "global", ortho = "weight")),
	"cov global score" = list("mcca.cov", list(scope = "global", ortho = "score")),
	"cov block score" = list("mcca.cov", list(ortho = "score")),
	"cor weight" = list("mcca.cor", list(ortho = "weight")),
	"cor score" = list("mcca.cor", list(ortho = "score")))
found <- character(0)
set.seed(8)
for (rep in 1:40) {
	x <- replicate(2, 0.1 * array(stats::rnorm(360), c(3, 3, 40)), simplify = FALSE)
	for (type in setdiff(names(types), found)) {
		args <- c(list(x = x, r = 3, init = "random", tol = 1e-12), types[[type]][[2]])
		fit <- clean(do.call(types[[type]][[1]], args))
		order <- fit$call.args$comp.order
		if (identical(as.integer(order), 1:3)) next
		dset <- paste0("N", rep)
		data[[dset]] <- x
		found <- c(found, type)
		g <- kkt(x, fit)
		out <- list(id = paste("reordered", type), fn = types[[type]][[1]],
			data = dset, shift = 0, fit = fit.full(fit), kkt = kktlist(g),
			hessian = hesslist(hessian(x, fit, g)))

		## Fits made before the order was saved: the components are taken to
		## be in the order of calculation
		old <- fit
		old$call.args$comp.order <- NULL
		g <- kkt(x, old)
		out$no_order <- list(kkt = kktlist(g), hessian = hesslist(hessian(x, old, g)))

		## Fit without the component calculated first, arranged as the fitting
		## functions do when they drop a component that is not feasible (this
		## did not happen with the data used here): the order of calculation
		## of the remaining components does not start from 1
		keep <- which(order != 1)
		sub <- fit
		sub$v <- fit$v[, keep, drop = FALSE]
		sub$block.score <- fit$block.score[, , keep, drop = FALSE]
		sub$global.score <- fit$global.score[, keep, drop = FALSE]
		sub$objective <- fit$objective[keep]
		sub$iters <- fit$iters[keep]
		sub$call.args$comp.order <- order[keep]
		sub$call.args$r <- length(keep)
		if (length(dim(fit$call.args$ortho.cnstr)) == 3)
			sub$call.args$ortho.cnstr <- fit$call.args$ortho.cnstr[, keep, keep,
				drop = FALSE]
		g <- kkt(x, sub)
		out$dropped <- list(fit = fit.full(sub), kkt = kktlist(g),
			hessian = hesslist(hessian(x, sub, g)))
		cases[[length(cases) + 1]] <- out
	}
}
cat("reordered fits:", paste(found, collapse = ", "), "\n")
reordered <- found

## ---------- tests of the R package ----------

for (dset in c("T1", "T1s", "T2_0.5", "T2_1", "T2_2", "T4_2", "T4_3", "T4_4",
	"T5", "T7a", "T7b", "T7am", "T7bm"))
	add.case(paste("cov", dset), "mcca.cov", dset, list())
add.case("cov T3 alldim", "mcca.cov", "T3", list(r = 2, ortho = "weight",
	control = list(ortho = list(method = "alldim"))))
add.case("cov T3 cnstr", "mcca.cov", "T3", list(r = 2, ortho = "weight",
	control = list(ortho = list(cnstr = 1L))))
for (dset in grep("^T6", names(data), value = TRUE))
	add.case(paste("cor", dset), "mcca.cor", dset, list())

## ---------- projection with dependent constraint gradients ----------

## In the fits above, the constraint gradients are dependent only when some
## of them are zero. Here hessian() is given (argument 'grad') constraint
## gradients with more columns: a multiple of a column, a combination of
## columns, a zero column, a column that differs from another one by 1e-11
## in relative terms (these four do not change the space spanned) and a
## column that differs from another one by 1e-5 (one more dimension).
proj <- list()
set.seed(5)
for (id in c("cov A block score 3", "cov A block weight 3", "cov A global weight 3",
	"cor G weight 2", "cov V block score r3", "cov T4_3", "cor T6_3_1e-09")) {
	s <- store[[id]]
	g2 <- s$g
	g2$grad.constraints <- lapply(s$g$grad.constraints, function(G) {
		nc <- ncol(G)
		e <- matrix(stats::rnorm(2 * nrow(G)), ncol = 2)
		nrm <- sqrt(colSums(G^2))
		cbind(G, 1000 * G[,1], G %*% stats::rnorm(nc), 0,
			G[,nc] + 1e-11 * nrm[nc] * e[,1], G[,1] + 1e-5 * nrm[1] * e[,2])
	})
	h2 <- hessian(s$x, s$fit, g2)
	stopifnot(identical(h2$H, s$h$H), sapply(h2$projH, nrow) ==
		pmax(sapply(s$h$projH, nrow) - 1, 0))
	proj[[length(proj) + 1]] <- c(list(id = id,
		grad_constraints = lapply(g2$grad.constraints, arr)), projlist(h2))
}

## ---------- regression on matrices with dependent columns ----------

## qr() finds a column dependent when the norm of its part orthogonal to the
## previous columns is less than 1e-7 times its norm. NA coefficients
## (aliased columns) are written as "NA".
qrcases <- list()
add.qr <- function(a, y = stats::rnorm(nrow(a))) {
	q <- qr(a)
	qrcases[[length(qrcases) + 1]] <<- list(a = arr(a), y = y, rank = q$rank,
		pivot = as.numeric(q$pivot), coef = as.list(unname(qr.coef(q, y))),
		resid = as.numeric(qr.resid(q, y)))
}
set.seed(7)
a <- matrix(stats::rnorm(40), 8, 5)
add.qr(a)
add.qr(cbind(a[,1], a[,1], a[,2], a[,1] - a[,2], a[,3]))
add.qr(cbind(0, a[,1], 0, a[,2], 2 * a[,2]))
add.qr(cbind(a[,1], a[,2], a[,1] + 1e-6 * a[,3], a[,2] + 1e-9 * a[,4]))
add.qr(cbind(1e-12 * a[,1], 1e8 * a[,2], 1e-12 * (a[,1] + a[,2]), a[,3]))
add.qr(matrix(0, 6, 3))
add.qr(matrix(stats::rnorm(15), 3, 5))
add.qr(cbind(c(1,2,3), c(2,4,6), c(1,0,0), c(0,1,0), c(0,0,1)))
add.qr(matrix(stats::rnorm(16), 4, 4))
add.qr(cbind(a[,1:2], a[,1:2] %*% matrix(stats::rnorm(6), 2, 3), a[,3:5]))
add.qr(matrix(stats::rnorm(6), 6, 1))
add.qr(matrix(stats::rnorm(4), 1, 4))

## ---------- output ----------

naliased <- sapply(cases, function(cs) sum(lengths(cs$kkt$aliased)))
cat("cases:", length(cases), " with redundant constraints:", sum(naliased > 0), "\n")
stopifnot(length(reordered) == 6)
out <- list(R = R.version.string, data = lapply(data, function(x) lapply(x, arr)),
	cases = cases, reordered = reordered, projection = proj, qr = qrcases)
write.reference(out, file.path(here, "diagnostics.json"))
