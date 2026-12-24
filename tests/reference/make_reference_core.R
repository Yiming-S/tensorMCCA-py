## Reference results for the core of the package, calculated with the R
## package tensorMCCA. The output file core.json is read by the Python tests.
##
## Usage: Rscript make_reference_core.R
## The R packages tensorMCCA and jsonlite must be installed.

here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "common.R"))
## the scores are left out: they follow from the data and the weights
try.fit <- function(expr) {
	tryCatch({
		f <- fitlist(expr)
		f$block_score <- f$global_score <- NULL
		f
	}, error = function(e) list(error = conditionMessage(e)))
}

## ---------- datasets ----------

set.seed(2024)
data <- list()
## A: three datasets sharing two factors (main dataset for covariances)
data$A <- simulate.factor.model.cov(n = 40, p = list(6, c(4,5), c(3,4,5)), 
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
## B: pure noise
data$B <- list(matrix(stats::rnorm(5*120), 5, 120), array(stats::rnorm(3*4*120), c(3,4,120)), 
	array(stats::rnorm(4*4*5*120), c(4,4,5,120)))
data$B <- lapply(data$B, "*", 0.2)
## C: four datasets
data$C <- simulate.factor.model.cov(n = 30, p = list(5, c(3,4), c(2,3), 4), 
	r = 2, score.cov = c(3,1.5), noise.cov = 1)$x
## D: a dataset of order 5
data$D <- simulate.factor.model.cov(n = 60, p = list(c(2,3,2,3), c(4,3), 5), 
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
## E: a vector dataset and datasets with modes of dimension 1
data$E <- list(stats::rnorm(30), array(stats::rnorm(3*1*30), c(3,1,30)), 
	matrix(stats::rnorm(4*30), 4, 30) , array(stats::rnorm(1*4*30), c(1,4,30)))
## F: uncentered data
data$F <- lapply(data$A, function(xx) xx + 3)
## G: many more individuals than variables in all datasets (main dataset 
## for correlations: with correlations, the solutions are not unique when 
## two datasets have together more variables than there are individuals). 
## The data are scaled down because mcca.init.cca compares singular values 
## to 1e-14 whatever the scale of the data: with larger values, singular 
## values that are zero up to rounding errors are kept and the results of 
## mcca.cor for the components after the first vary from run to run.
data$G <- simulate.factor.model.cov(n = 200, p = list(5, c(4,5), c(5,4,4)), 
	r = 2, score.cov = c(4,2), noise.cov = 1)$x
data$G <- lapply(data$G, "*", 0.1)
## H: uncentered data
data$H <- lapply(data$G, function(xx) xx - 0.2)
## S: tensors of order 3 with modes of dimension 2
data$S <- simulate.factor.model.cov(n = 60, p = list(4, c(2,3), c(2,3,4)), 
	r = 2, score.cov = c(4,2), noise.cov = 1)$x

out <- list(R = R.version.string, data = lapply(data, function(x) lapply(x, arr)))

## ---------- tensor utilities ----------

u <- list()
x4 <- array(stats::rnorm(3*4*2*5), c(3,4,2,5))
vv <- lapply(c(3,4,2,5), rnorm)
u$x4 <- arr(x4)
u$vv <- vv
u$tvp <- list()
for (modes in list(c(1,3), c(2,4), 1:4, 4, c(1,2,3), c(3,1), 2)) {
	u$tvp[[length(u$tvp) + 1]] <- list(modes = modes,
		value = arr(tnsr.vec.prod(x4, vv[modes], modes)))
}
x3 <- array(stats::rnorm(3*4*5), c(3,4,5))
mats <- list(matrix(stats::rnorm(2*3), 2, 3), matrix(stats::rnorm(6*4), 6, 4),
	matrix(stats::rnorm(3*5), 3, 5))
u$x3 <- arr(x3)
u$mats <- lapply(mats, arr)
u$tmp <- list()
for (modes in list(1, c(2,3), 1:3, 3)) {
	u$tmp[[length(u$tmp) + 1]] <- list(modes = modes,
		value = arr(tnsr.mat.prod(x3, mats[modes], modes)))
}
u$outer <- arr(outer.prod(vv))
pA <- list(6, c(4,5), c(3,4,5))
v1 <- randv(pA, 3)
v2 <- randv(pA, 3)
u$v1 <- vlist(v1)
u$v2 <- vlist(v2)
u$nrm_block <- arr(tnsr.rk1.nrm(v1, "block"))
u$nrm_global <- as.numeric(tnsr.rk1.nrm(v1, "global"))
u$nrm_block_vec <- as.numeric(tnsr.rk1.nrm(v1[,1], "block"))
u$nrm_global_vec <- as.numeric(tnsr.rk1.nrm(v1[,1], "global"))
u$cp1 <- arr(tnsr.rk1.cp(v1))
u$cp2 <- arr(tnsr.rk1.cp(v1, v2))
u$expand <- arr(tnsr.rk1.expand(v1)[[3,2]])

## rank-1 approximations
u$rk1 <- list()
xs <- list(matrix(stats::rnorm(20), 5, 4), array(stats::rnorm(60), c(3,4,5)),
	array(stats::rnorm(72), c(3,2,4,3)), array(stats::rnorm(2*3*2*3*2), c(2,3,2,3,2)),
	stats::rnorm(7), matrix(stats::rnorm(8), 2, 4))
for (xx in xs) {
	for (scale in c(TRUE, FALSE)) {
		res <- tnsr.rk1(xx, scale = scale, maxit = 200, tol = 1e-10)
		u$rk1[[length(u$rk1) + 1]] <- list(x = arr(xx), scale = scale,
			v = lapply(res, as.numeric))
	}
}
init3 <- lapply(c(3,4,5), rnorm)
u$rk1_3d_init <- list(x = arr(xs[[2]]), init = init3,
	v = lapply(tnsr3d.rk1(xs[[2]], init = init3, maxit = 300, tol = 1e-12), as.numeric))
init4 <- lapply(c(3,2,4,3), rnorm)
u$rk1_4d_init <- list(x = arr(xs[[3]]), init = init4,
	v = lapply(tnsr.rk1(xs[[3]], init = init4, maxit = 300, tol = 1e-12), as.numeric))

## HOSVD
u$hosvd <- list()
for (r in list(NULL, 1, c(2,2,2), c(3,1,2))) {
	res <- hosvd(xs[[2]], r)
	u$hosvd[[length(u$hosvd) + 1]] <- list(x = arr(xs[[2]]), r = r,
		factors = lapply(res$factors, arr), core = arr(res$core))
}
res <- hosvd(xs[[5]])
u$hosvd_vec <- list(x = arr(xs[[5]]), factors = lapply(res$factors, arr),
	core = arr(res$core))

## scaling, scores, objectives
xA <- data$A
u$scale <- list(
	norm_block = vlist(scale.v(v1)),
	norm_global = vlist(scale.v(v1, scope = "global")),
	var = vlist(scale.v(v1, type = "var", x = xA)),
	norm_block_vec = vlist(scale.v(v1[,2])),
	norm_global_tensor = lapply(scale.v(v1[[3,1]], scope = "global"), as.numeric))
u$scores <- arr(canon.scores(xA, v1))
wmat <- matrix(c(1,2,0.5, 2,0,1, 0.5,1,2), 3, 3)
u$wmat <- arr(wmat)
u$obj <- list(
	cov = objective.cov(xA, v1), cov_w1 = objective.cov(xA, v1, 1),
	cov_wmat = objective.cov(xA, v1, wmat), cor = objective.cor(xA, v1),
	cor_w1 = objective.cor(xA, v1, 1), cor_wmat = objective.cor(xA, v1, wmat),
	cov_single = objective.cov(xA, v1[,2]))
u$grad <- list(
	single = vlist(objective.gradient(xA, v1[,1], 1 - diag(3))),
	multi = vlist(objective.gradient(xA, v1, wmat)))

## deflation
oa <- vector("list", 6); dim(oa) <- c(3, 2)
for (i in 1:3) for (l in 1:2) oa[[i,l]] <- array(stats::rnorm(prod(pA[[i]])), pA[[i]])
u$deflate <- list(
	ortho = lapply(1:2, function(l) lapply(1:3, function(i) arr(oa[[i,l]]))),
	block = lapply(ns$deflate.x(xA, oa, "block"), arr),
	global = lapply(ns$deflate.x(xA, oa, "global"), arr),
	block_rk1 = lapply(ns$deflate.x(xA, v1[,1:2], "block"), arr))

## separability
seps <- list(
	list(x = matrix(1, 3, 3), freediag = FALSE),
	list(x = 1 - diag(3), freediag = FALSE),
	list(x = 1 - diag(3), freediag = TRUE),
	list(x = tcrossprod(c(1,2,3)), freediag = FALSE),
	list(x = wmat, freediag = FALSE),
	list(x = wmat, freediag = TRUE),
	list(x = matrix(1, 2, 2), freediag = TRUE),
	list(x = matrix(1, 4, 4), freediag = TRUE),
	list(x = matrix(1, 4, 4), freediag = FALSE),
	list(x = matrix(2, 1, 1), freediag = FALSE))
u$separable <- lapply(seps, function(s) {
	res <- ns$separable(s$x, s$freediag)
	list(x = arr(s$x), freediag = s$freediag, separable = res$separable,
		a = if (is.null(res$a)) NULL else as.numeric(res$a))
})

## modes of the orthogonality constraints on weights (1-based)
u$ortho_mode <- list(
	cyclical = modelist(ns$set.ortho.mode(xA, 4, method = "cyclical")),
	alldim = modelist(ns$set.ortho.mode(xA, 3, method = "alldim")),
	maxdim = modelist(ns$set.ortho.mode(xA, 3, method = "maxdim")),
	cnstr = modelist(ns$set.ortho.mode(xA, 3, cnstr = c(1,2,3))))
out$units <- u

## ---------- internal functions that the package does not call ----------

un <- list()
un$cosine <- list(matrix = arr(ns$cosine.dist(v1, v2)), 
	vector = as.numeric(ns$cosine.dist(v1[,1], v2[,1])), 
	same = as.numeric(ns$cosine.dist(v1[,1], v1[,1])))
un$reorient <- lapply(1:6, function(k) {
	sc <- matrix(stats::rnorm(20 * 4), 20, 4)
	if (k > 3) sc[,2] <- -sc[,1] + 0.1 * sc[,2]
	ww <- if (k %% 2 == 0) 1 - diag(4) else matrix(1, 4, 4)
	res <- ns$reorient(sc, ww)
	list(score = arr(sc), w = arr(ww), flip = res$flip, objective = res$objective)
})
un$wrapper <- lapply(list(c(5,8), c(3,4,8), c(3,2,4,8), c(2,3,2,2,8)), function(dims) {
	xx <- array(stats::rnorm(prod(dims)), dims)
	list(x = arr(xx), v = lapply(ns$tnsr.rk1.wrapper(xx), as.numeric))
})
un$score <- lapply(list(4, c(3,4), c(3,3,4)), function(dims) {
	target <- array(stats::rnorm(prod(dims)), dims)
	cn <- array(stats::rnorm(prod(dims) * 25), c(dims, 25))
	res <- ns$tnsr.rk1.score(if (length(dims) == 1) as.numeric(target) else target, 
		cn, maxit = 20)
	list(x = arr(target), cnstr = arr(cn), v = lapply(res, as.numeric))
})
vs <- scale.v(v1)
sc1 <- canon.scores(xA, vs[,1])[,,1]
un$check <- list(
	cov_ok = as.logical(ns$check.solution(vs[,1], scope = "block", objective = "cov")), 
	cov_bad = as.logical(ns$check.solution(v1[,1], scope = "block", objective = "cov")), 
	weights_block = as.logical(ns$check.solution(vs[,1], ortho = vs[,2:3], 
		scope = "block", objective = "cov")), 
	weights_global = as.logical(ns$check.solution(vs[,1], ortho = vs[,2:3], 
		scope = "global", objective = "cov")), 
	cor_bad = as.logical(ns$check.solution(vs[,1], score = sc1, scope = "block", 
		objective = "cor")), 
	scores_block = as.logical(ns$check.solution(vs[,1], score = sc1, 
		ortho = canon.scores(xA, vs[,2])[,,1], scope = "block", objective = "cov")), 
	scores_global = as.logical(ns$check.solution(vs[,1], score = sc1, 
		ortho = cbind(rowMeans(canon.scores(xA, vs[,2])[,,1])), scope = "global", 
		objective = "cov")), 
	scores_zero = as.logical(ns$check.solution(vs[,1], score = sc1, 
		ortho = matrix(0, 40, 3), scope = "block", objective = "cov")))
out$unused <- un

## ---------- initialization ----------

inits <- list()
add.init <- function(id, fn, dset, args) {
	res <- tryCatch(vlist(do.call(fn, c(list(x = data[[dset]]), args))),
		error = function(e) list(error = conditionMessage(e)))
	if (!is.null(args$w) && is.matrix(args$w)) args$w <- arr(args$w)
	inits[[length(inits) + 1]] <<- list(id = id, fn = fn, data = dset,
		args = args, v = res)
}
cor.sets <- c("B", "C", "D", "E", "G", "H", "S")
for (dset in names(data)) {
	for (fn in c("mcca.init.svd", "mcca.init.cca")) {
		add.init(paste(fn, dset, "cov.block"), fn, dset, list())
		add.init(paste(fn, dset, "cov.global"), fn, dset, list(scope = "global"))
		if (dset %in% cor.sets) 
			add.init(paste(fn, dset, "cor"), fn, dset, list(objective = "cor"))
	}
}
add.init("svd A wmat", "mcca.init.svd", "A", list(w = wmat))
add.init("svd G wmat cor", "mcca.init.svd", "G", list(w = wmat, objective = "cor"))
add.init("cca G wmat cor", "mcca.init.cca", "G", list(w = wmat, objective = "cor"))
add.init("cca G w1 cor", "mcca.init.cca", "G", list(w = 1, objective = "cor"))
add.init("cca G k3 cor", "mcca.init.cca", "G", list(k = 3, objective = "cor"))
add.init("svd G k3 cor", "mcca.init.svd", "G", list(k = 3, objective = "cor"))
add.init("svd A w1", "mcca.init.svd", "A", list(w = 1))
add.init("svd A k2", "mcca.init.svd", "A", list(k = 2))
add.init("cca A wmat", "mcca.init.cca", "A", list(w = wmat))
add.init("cca A wmat global", "mcca.init.cca", "A", list(w = wmat, scope = "global"))
add.init("cca A w1", "mcca.init.cca", "A", list(w = 1))
add.init("cca A k2", "mcca.init.cca", "A", list(k = 2))
add.init("cca A greedy", "mcca.init.cca", "A", list(optim = "greedy"))
add.init("cca C greedy", "mcca.init.cca", "C", list(optim = "greedy"))
add.init("cca C greedy cor", "mcca.init.cca", "C",
	list(optim = "greedy", objective = "cor"))
out$inits <- inits

## random initialization, with the uniform draws recorded
rinits <- list()
for (case in list(list(dset = "A", args = list()), 
	list(dset = "A", args = list(scope = "global")), 
	list(dset = "G", args = list(objective = "cor")), 
	list(dset = "E", args = list()))) {
	set.seed(7)
	start.recording()
	v <- tryCatch(vlist(do.call(mcca.init.random, 
		c(list(x = data[[case$dset]]), case$args))), 
		error = function(e) list(error = conditionMessage(e)))
	rinits[[length(rinits) + 1]] <- list(data = case$dset, args = case$args, 
		draws = recorded(), v = v)
}
out$random_inits <- rinits

## ---------- fits ----------

fits <- list()
add.fit <- function(id, fn, dset, args, init = NULL) {
	args0 <- args
	if (!is.null(init)) args$init <- init
	res <- try.fit(do.call(fn, c(list(x = data[[dset]]), args)))
	if (!is.null(args0$w) && is.matrix(args0$w)) args0$w <- arr(args0$w)
	fits[[length(fits) + 1]] <<- list(id = id, fn = fn, data = dset,
		args = args0, init = if (is.null(init)) NULL else vlist(init), fit = res)
}
for (dset in names(data)) {
	for (scope in c("block", "global")) {
	for (ortho in c("score", "weight")) {
	for (init in c("cca", "svd")) {
		add.fit(paste("cov", dset, scope, ortho, init), "mcca.cov", dset,
			list(r = 3, scope = scope, ortho = ortho, init = init))
	}}}
	if (!(dset %in% cor.sets)) next
	for (ortho in c("score", "weight")) {
	for (init in c("cca", "svd")) {
		add.fit(paste("cor", dset, ortho, init), "mcca.cor", dset,
			list(r = 3, ortho = ortho, init = init))
	}}
}
for (scope in c("block", "global")) {
for (ortho in c("score", "weight")) {
	add.fit(paste("cov A wmat", scope, ortho), "mcca.cov", "A",
		list(r = 3, w = wmat, scope = scope, ortho = ortho))
	add.fit(paste("cov A w1", scope, ortho), "mcca.cov", "A",
		list(r = 2, w = 1, scope = scope, ortho = ortho))
}}
wz <- matrix(c(0,1,0, 1,0,1, 0,1,0), 3, 3)
add.fit("cov A wzero block", "mcca.cov", "A", list(r = 2, w = wz))
add.fit("cov A wzero global", "mcca.cov", "A", list(r = 2, w = wz, scope = "global"))
add.fit("cor G wmat score", "mcca.cor", "G", list(r = 2, w = wmat))
add.fit("cor G wmat weight", "mcca.cor", "G", list(r = 2, w = wmat, ortho = "weight"))
add.fit("cor G wmat svd", "mcca.cor", "G", list(r = 2, w = wmat, init = "svd"))
add.fit("cor G w2", "mcca.cor", "G", list(r = 2, w = 2))
for (optim in c("grad.scale", "grad.rotate")) {
	add.fit(paste("cov A", optim, "r1"), "mcca.cov", "A", list(r = 1, optim = optim))
	add.fit(paste("cov A", optim, "weight"), "mcca.cov", "A",
		list(r = 2, optim = optim, ortho = "weight"))
	add.fit(paste("cov A", optim, "global r1"), "mcca.cov", "A",
		list(r = 1, optim = optim, scope = "global"))
}
add.fit("cor G grad.scale r1", "mcca.cor", "G", list(r = 1, optim = "grad.scale"))
add.fit("cor G grad.scale weight", "mcca.cor", "G",
	list(r = 2, optim = "grad.scale", ortho = "weight"))
for (method in c("alldim", "maxdim", "cyclical")) {
	add.fit(paste("cov A weight", method), "mcca.cov", "A", list(r = 4,
		ortho = "weight", control = list(ortho = list(method = method))))
	add.fit(paste("cor G weight", method), "mcca.cor", "G", list(r = 3,
		ortho = "weight", control = list(ortho = list(method = method))))
}
add.fit("cov A weight cnstr", "mcca.cov", "A", list(r = 3, ortho = "weight",
	control = list(ortho = list(cnstr = c(1,2,3)))))
add.fit("cov A init k", "mcca.cov", "A", list(r = 2,
	control = list(init = list(k = 3))))
add.fit("cov C greedy", "mcca.cov", "C", list(r = 2,
	control = list(init = list(optim = "greedy"))))
add.fit("cov A svd init opts", "mcca.cov", "A", list(r = 2, init = "svd",
	control = list(init = list(k = 4, maxit = 5))))
add.fit("cov A maxit 3", "mcca.cov", "A", list(r = 2, maxit = 3))
add.fit("cov A tol", "mcca.cov", "A", list(r = 2, tol = 1e-10))
add.fit("cor G tol", "mcca.cor", "G", list(r = 2, tol = 1e-10))
add.fit("cov A r10", "mcca.cov", "A", list(r = 10))
add.fit("cov A r10 weight", "mcca.cov", "A", list(r = 10, ortho = "weight"))
add.fit("cor G r8", "mcca.cor", "G", list(r = 8))
v0 <- randv(pA, 2)
add.fit("cov A init list", "mcca.cov", "A", list(r = 3), init = v0)
add.fit("cov A init list weight", "mcca.cov", "A", list(r = 3, ortho = "weight"),
	init = v0)
add.fit("cov A init list global", "mcca.cov", "A", list(r = 2, scope = "global"),
	init = v0)
add.fit("cov A init vector", "mcca.cov", "A", list(r = 2), init = v0[,1])
v0 <- randv(list(5, c(4,5), c(5,4,4)), 2)
add.fit("cor G init list", "mcca.cor", "G", list(r = 3), init = v0)
add.fit("cor G init list weight", "mcca.cor", "G", list(r = 3, ortho = "weight"),
	init = v0)
add.fit("cor G init vector", "mcca.cor", "G", list(r = 2), init = v0[,2])
add.fit("cor G weight cnstr", "mcca.cor", "G", list(r = 3, ortho = "weight", 
	control = list(ortho = list(cnstr = c(1,2,1)))))
add.fit("cor G svd k", "mcca.cor", "G", list(r = 2, init = "svd", 
	control = list(init = list(k = 3))))
add.fit("cor G maxit 3", "mcca.cor", "G", list(r = 2, maxit = 3))
out$fits <- fits

cat("fits:", length(fits), " errors in R:",
	sum(sapply(fits, function(f) !is.null(f$fit$error))), "\n")
for (f in fits) if (!is.null(f$fit$error)) cat("  R error |", f$id, "|",
	substr(f$fit$error, 1, 90), "\n")
for (f in inits) if (!is.null(f$v$error)) cat("  R error |", f$id, "|",
	substr(f$v$error, 1, 90), "\n")
write.reference(out, file.path(here, "core.json"))
