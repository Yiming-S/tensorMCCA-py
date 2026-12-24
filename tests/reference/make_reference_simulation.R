## Reference results for the simulation functions (simulate.v,
## simulate.factor.model.cov, simulate.factor.model.cor), calculated with the
## R package tensorMCCA. The output file simulation.json is read by
## tests/test_simulation.py.
##
## Usage: Rscript make_reference_simulation.R
## The R packages tensorMCCA and jsonlite must be installed.
##
## For each case the script sets the seed, records the random draws of the
## R function (see common.R), and writes the arguments, the draws and the
## results (or the error message). The Python tests replay the draws.

here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "common.R"))

## ---------- serialization of the arguments ----------

## Numeric arguments keep the form they have in R: scalar (vector of length
## 1), vector, matrix / array (with dimensions), list
enc <- function(a) {
	if (is.null(a)) return(list(kind = "null"))
	if (is.character(a)) return(list(kind = "string", value = a))
	if (is.logical(a)) return(list(kind = "logical", value = a))
	if (is.list(a)) return(list(kind = "list", items = lapply(unname(a), enc)))
	if (!is.null(dim(a)))
		return(list(kind = "array", dim = dim(a), data = as.numeric(a)))
	if (length(a) == 1) return(list(kind = "scalar", value = as.numeric(a)))
	list(kind = "vector", data = as.numeric(a))
}

## Dimensions of the datasets: list of vectors, or a vector ('p' not a list)
enc.p <- function(p) {
	if (is.list(p)) list(kind = "plist", items = lapply(p, as.numeric))
	else list(kind = "atomic", data = as.numeric(p))
}

## Constraint option: a string, or modes numbered from 1
enc.ortho <- function(a) {
	if (is.numeric(a)) list(kind = "modes", data = as.numeric(a)) else enc(a)
}

enc.args <- function(args) {
	out <- list()
	for (name in names(args)) {
		a <- args[[name]]
		out[[gsub(".", "_", name, fixed = TRUE)]] <-
			if (name == "p") enc.p(a)
			else if (name %in% c("ortho", "ortho.v")) enc.ortho(a)
			else enc(a)
	}
	out
}

## ---------- running the cases ----------

## set.ortho.mode() draws the modes of the option "random" with sample.int(),
## which cannot be recorded inside the package: the same draws are made here
## first and recorded, then the seed is set again
record.random.modes <- function(fn, args) {
	ortho <- args[[if (fn == "simulate.v") "ortho" else "ortho.v"]]
	if (!identical(ortho, "random")) return(invisible())
	p <- args$p
	if (!is.list(p)) p <- list(p)
	r <- as.integer(args$r)
	if (fn == "simulate.factor.model.cor") r <- min(r, sapply(p, prod))
	if (r < 2) return(invisible())
	for (i in seq_along(p))
		record.sample(sample.int(length(p[[i]]), choose(r, 2), replace = TRUE))
}

## Eigenvalue decompositions calculated by the functions: covariance matrices
## of the scores, then of the noise (simulate.factor.model.cov), or of the
## data (simulate.factor.model.cor). In simulate.factor.model.cov the
## simulated scores and noise depend on the signs and on the choice of the
## eigenvectors. The tests can replace the decomposition of Python by this one.
eigen.used <- function(fn, args) {
	mats <- list()
	if (fn == "simulate.factor.model.cov") {
		m <- length(args$p)
		sc <- args$score.cov
		if (is.list(sc)) {
			mats <- lapply(sc, as.matrix)
		} else if (!is.null(dim(sc)) && length(sc) > 0) {
			sc <- array(sc, c(m, m, length(sc) / m^2))
			mats <- lapply(seq_len(dim(sc)[3]), function(l) matrix(sc[,,l], m, m))
		}
		nc <- args$noise.cov
		if (is.list(nc)) mats <- c(mats, lapply(nc, as.matrix))
	} else if (fn == "simulate.factor.model.cor") {
		if (is.list(args$x.cov)) mats <- args$x.cov
	}
	if (length(mats) == 0) return(NULL)
	lapply(mats, function(S) {
		eig <- eigen(S, TRUE)
		list(s = arr(S), values = as.numeric(eig$values), vectors = arr(eig$vectors))
	})
}

cases <- list()
add.case <- function(id, fn, args, seed = 1) {
	set.seed(seed)
	start.recording()
	record.random.modes(fn, args)
	set.seed(seed)
	warn <- character()
	res <- withCallingHandlers(
		tryCatch(do.call(fn, args), error = function(e) list(error = conditionMessage(e))),
		warning = function(w) {
			warn <<- c(warn, conditionMessage(w))
			invokeRestart("muffleWarning")
		})
	## the draws made before an error are also written
	out <- list(id = id, fn = fn, seed = seed, args = enc.args(args), draws = recorded())
	if (!is.null(res$error)) {
		out$error <- res$error
	} else {
		if (length(warn) > 0) out$warnings <- unique(warn)
		if (fn == "simulate.v") {
			out$v <- vlist(res)
			out$v_dim <- dim(res)
		} else {
			## a dataset with missing values (negative variance of the noise)
			## is not written
			out$x <- lapply(res$x, function(xx)
				if (anyNA(xx)) list(nan = all(is.nan(xx))) else arr(xx))
			out$v <- if (is.null(res$v)) NULL else vlist(res$v)
			out$v_dim <- dim(res$v)
			out$score <- if (is.null(res$score)) NULL else arr(res$score)
			out$eigen <- eigen.used(fn, args)
		}
	}
	cases[[length(cases) + 1]] <<- out
}
sv <- function(id, ..., seed = 1)
	add.case(paste("v:", id), "simulate.v", list(...), seed)
cv <- function(id, ..., seed = 1)
	add.case(paste("cov:", id), "simulate.factor.model.cov", list(...), seed)
cr <- function(id, ..., seed = 1)
	add.case(paste("cor:", id), "simulate.factor.model.cor", list(...), seed)

## ---------- QR decomposition ----------

## The simulated weights are columns of the orthogonal factor of qr(): the
## Python port of this decomposition is checked on its own
set.seed(100)
qr.mats <- list()
for (dims in list(c(5,3), c(4,4), c(3,5), c(6,1), c(1,1), c(1,3), c(2,2)))
	qr.mats[[length(qr.mats) + 1]] <- matrix(stats::rnorm(prod(dims)), dims[1], dims[2])
a1 <- stats::rnorm(5); a2 <- stats::rnorm(5); a3 <- stats::rnorm(5)
qr.mats <- c(qr.mats, list(
	cbind(a1, -a1, a2),                    # dependent column in the middle
	cbind(a1, a1 * (1 + 1e-12), a2, a3),
	cbind(a1, 2 * a1, 3 * a1),
	cbind(a1, a2, a1 + a2, a1 - a2, a3),
	cbind(0 * a1, a1, a2),                 # null column
	matrix(0, 3, 2),
	cbind(a1, a1 + 1e-9 * a2, a1 - 1e-9 * a3, a3, a2),
	diag(3)[, 3:1],
	cbind(c(0,1,0), c(0,2,0)),
	matrix(c(-0.3, 0.2), 2, 1)))
qr.ref <- lapply(qr.mats, function(x) {
	x <- unname(x)
	qrx <- qr(x)
	list(x = arr(x), rank = qrx$rank, pivot = qrx$pivot,
		q = arr(qr.Q(qrx)), q_complete = arr(qr.Q(qrx, TRUE)))
})

## ---------- simulate.v ----------

pA <- list(4, c(3,4), c(3,4,3))
pB <- list(3, c(2,3))
pC <- list(4, c(3,4), c(2,3,2))

## all constraint options, one or several tensors
for (r in 1:4) sv(paste("cyclical r", r), p = pA, r = r, seed = r)
for (r in 1:4) sv(paste("random r", r), p = pA, r = r, ortho = "random", seed = 10 + r)
sv("random r 3 other seed", p = pA, r = 3, ortho = "random", seed = 20)
sv("random r 3 matrices", p = list(c(4,5), c(5,4)), r = 3, ortho = "random", seed = 21)
for (r in 1:3) sv(paste("alldim r", r), p = pA, r = r, ortho = "alldim", seed = 30 + r)
for (r in c(1,3,4)) sv(paste("maxdim r", r), p = pA, r = r, ortho = "maxdim", seed = 40 + r)
for (r in c(1,3,6)) sv(paste("none r", r), p = pA, r = r, ortho = "none", seed = 50 + r)
sv("mode 1 r 3", p = pA, r = 3, ortho = 1, seed = 61)
sv("mode 1 r 1", p = pA, r = 1, ortho = 1L, seed = 62)
sv("modes 1 2 3", p = pA, r = 3, ortho = c(1,2,3), seed = 63)
sv("modes 1 1 2", p = pA, r = 2, ortho = c(1L,1L,2L), seed = 64)
sv("mode 2 matrices", p = list(c(3,4), c(2,5)), r = 4, ortho = 2, seed = 65)
sv("ortho NULL", p = pA, r = 2, ortho = NULL, seed = 66)
sv("ortho partial alldim", p = pA, r = 2, ortho = "all", seed = 67)
sv("ortho partial cyclical", p = pA, r = 2, ortho = "cyc", seed = 68)
sv("maxdim ties", p = list(c(3,3), c(2,4,4)), r = 3, ortho = "maxdim", seed = 69)

## many tensors: the previous vectors are dependent or were themselves
## obtained from QR decompositions
sv("cyclical matrix 2x3 r 5", p = list(c(2,3)), r = 5, seed = 71)
sv("cyclical matrix 2x4 r 5", p = list(c(2,4)), r = 5, seed = 72)
for (r in 5:7) sv(paste("cyclical 3-way 3x3x2 r", r), p = list(c(3,3,2)), r = r, seed = 73)
for (r in 6:8) sv(paste("cyclical 3-way 4x3x2 r", r), p = list(c(4,3,2)), r = r, seed = 74)
sv("cyclical 3-way 3x3x3 r 7", p = list(c(3,3,3)), r = 7, seed = 75)
for (r in 3:4) sv(paste("cyclical vector r", r), p = list(4), r = r, seed = 76)
sv("cyclical mixed r 5", p = list(c(3,3), c(4,3,2), c(3,4)), r = 5, seed = 77)
for (seed in c(1, 2, 6, 9, 13, 30))
	sv(paste("random matrix r 5 seed", seed), p = list(c(3,4)), r = 5, ortho = "random",
		seed = seed)
for (seed in c(9, 11, 13, 30, 47, 57))
	sv(paste("random matrix r 6 seed", seed), p = list(c(3,4)), r = 6, ortho = "random",
		seed = seed)
sv("random matrix 3x3 r 6", p = list(c(3,3)), r = 6, ortho = "random", seed = 57)
## random constraints for which qr() moves a dependent column to the end
for (seed in c(15, 46, 58))
	sv(paste("random matrix 4x4 r 6 seed", seed), p = list(c(4,4)), r = 6, ortho = "random",
		seed = seed)
sv("random matrix 4x4 r 7", p = list(c(4,4)), r = 7, ortho = "random", seed = 46)
sv("random matrix 3x4 r 6 seed 95", p = list(c(3,4)), r = 6, ortho = "random", seed = 95)
sv("random matrix 3x3 r 5", p = list(c(3,3)), r = 5, ortho = "random", seed = 127)
sv("random 3-way 3x3x3 r 6", p = list(c(3,3,3)), r = 6, ortho = "random", seed = 11)

## scale
sv("scale scalar", p = pA, r = 2, scale = 2.5, seed = 121)
sv("scale vector", p = pA, r = 2, scale = c(1, 1.25, 1.5), seed = 122)
sv("scale with zero", p = pA, r = 2, scale = c(0, 2, 1), ortho = "alldim", seed = 123)
sv("scale zero", p = pA, r = 3, scale = 0, seed = 124)
sv("scale vector none", p = pA, r = 3, scale = c(0.5, 3, 0), ortho = "none", seed = 125)
sv("scale vector random", p = pA, r = 3, scale = c(2, 0, 1), ortho = "random", seed = 126)
sv("scale mode", p = pA, r = 3, scale = 4, ortho = 1, seed = 127)

## number of tensors
for (ortho in c("cyclical", "random", "alldim", "none"))
	sv(paste("r 0", ortho), p = pA, r = 0, ortho = ortho, seed = 131)
sv("r 0 mode", p = pA, r = 0, ortho = 1, seed = 132)
sv("r 0.7", p = pA, r = 0.7, seed = 133)
sv("r 2.9", p = pA, r = 2.9, ortho = "alldim", seed = 134)

## forms of p
sv("p vector not list", p = c(3,4), r = 2, seed = 141)
sv("p number", p = 5, r = 3, ortho = "alldim", seed = 142)
sv("p not integer", p = list(c(3.7, 4.2), 5.9), r = 2, seed = 143)
sv("p single matrix", p = list(c(3,4)), r = 3, ortho = "maxdim", seed = 144)
sv("p order 4", p = list(c(2,3,2,3), 6), r = 3, seed = 145)

## dimensions equal to 1
pE <- list(1, c(3,1), c(1,2))
for (ortho in c("cyclical", "random", "alldim", "maxdim", "none"))
	sv(paste("dimension 1", ortho, "r 1"), p = pE, r = 1, ortho = ortho, seed = 151)
sv("dimension 1 mode", p = list(c(4,1), c(1,3)), r = 1, ortho = c(2,1), seed = 152)
sv("dimension 1 cyclical r 2", p = list(c(3,1)), r = 2, seed = 153)
sv("dimension 1 cyclical r 3", p = list(c(3,1)), r = 3, seed = 154)
sv("dimension 1 cyclical r 2 error", p = pE, r = 2, seed = 155)
sv("dimension 1 none r 2", p = pE, r = 2, ortho = "none", seed = 156)

## too many tensors for the constraints
sv("alldim too many", p = pC, r = 3, ortho = "alldim", seed = 161)
sv("maxdim too many", p = pA, r = 5, ortho = "maxdim", seed = 162)
sv("mode too many", p = pA, r = 4, ortho = 1, seed = 163)
sv("cyclical too many", p = list(c(2,2)), r = 6, seed = 164)
sv("cyclical vector too many", p = list(3), r = 4, seed = 165)

## invalid arguments
sv("error p zero", p = list(c(3,0)), r = 1)
sv("error r negative", p = pA, r = -1)
sv("error r vector", p = pA, r = c(1,2))
sv("error scale length", p = pA, r = 1, scale = c(1,2))
sv("error scale negative", p = pA, r = 1, scale = -1)
sv("error scale negative entry", p = pA, r = 1, scale = c(1,-2,1))
for (mode in list(0, 3L, 99L, 1.5, -1))
	sv(paste("error mode", mode), p = list(c(4,3)), r = 2, ortho = mode)
sv("error mode second dataset", p = pA, r = 2, ortho = c(1,3,1))
sv("error mode length", p = pA, r = 2, ortho = c(1,1))
sv("error mode r 0", p = pA, r = 0, ortho = 2)
sv("error ortho string", p = pA, r = 2, ortho = "foo")
sv("error ortho logical", p = pA, r = 2, ortho = TRUE)

## ---------- covariance matrices ----------

set.seed(200)
rand.cov <- function(k, rank = k) {
	a <- matrix(stats::rnorm(k * rank), k, rank)
	tcrossprod(a)
}
S3a <- rand.cov(3)                     # positive definite
S3b <- tcrossprod(c(1, 2, -1))         # rank 1
S3c <- diag(3)                         # equal eigenvalues
S3d <- matrix(0, 3, 3)                 # null
S3e <- rand.cov(3, 2)                  # rank 2
S3f <- matrix(2, 3, 3)                 # global model as a block model
S2a <- matrix(c(1, 0.6, 0.6, 2), 2, 2)
S2b <- rand.cov(2)
N3 <- rand.cov(3); N6 <- rand.cov(6)   # noise for pB (3 and 6 variables)
N3r <- rand.cov(3, 1); N6r <- rand.cov(6, 2)
N4 <- rand.cov(4); N12a <- rand.cov(12); N12b <- rand.cov(12, 5) # noise for pC
n <- 6

## ---------- simulate.factor.model.cov ----------

## defaults, number of components, centering
cv("default", n = n, p = pC, r = 2, seed = 201)
for (center in c(TRUE, FALSE)) {
	cv(paste("r 0 center", center), n = n, p = pC, r = 0, center = center, seed = 202)
	cv(paste("r 1 center", center), n = n, p = pC, r = 1, center = center, seed = 203)
	cv(paste("r 3 center", center), n = n, p = pA, r = 3, center = center, seed = 204)
}
cv("r 1.9", n = n, p = pB, r = 1.9, seed = 205)

## scale.v and ortho.v
cv("scale.v scalar", n = n, p = pC, r = 2, scale.v = 2, seed = 211)
cv("scale.v vector", n = n, p = pC, r = 2, scale.v = c(1, 2, 0.5), seed = 212)
cv("scale.v zero entry", n = n, p = pC, r = 2, scale.v = c(1, 0, 3), seed = 213)
for (ortho in c("cyclical", "random", "alldim", "maxdim", "none"))
	cv(paste("ortho.v", ortho), n = n, p = pA, r = 3, ortho.v = ortho, seed = 214)
cv("ortho.v mode", n = n, p = pA, r = 3, ortho.v = 1, seed = 215)
cv("ortho.v modes", n = n, p = pA, r = 2, ortho.v = c(1, 2, 3), seed = 216)
cv("ortho.v partial", n = n, p = pA, r = 2, ortho.v = "max", seed = 217)

## score.cov as a number or a vector (global factor model)
cv("score.cov NULL", n = n, p = pB, r = 2, score.cov = NULL, seed = 221)
cv("score.cov scalar", n = n, p = pB, r = 2, score.cov = 3, seed = 222)
cv("score.cov vector", n = n, p = pB, r = 2, score.cov = c(4, 2), seed = 223)
cv("score.cov vector recycled", n = n, p = pB, r = 3, score.cov = c(4, 2), seed = 224)
cv("score.cov vector too long", n = n, p = pB, r = 2, score.cov = c(4, 2, 1, 7), seed = 225)
cv("score.cov zero", n = n, p = pB, r = 2, score.cov = 0, seed = 226)
cv("score.cov zero entry", n = n, p = pB, r = 2, score.cov = c(3, 0), seed = 227)
cv("score.cov integer", n = n, p = pB, r = 2, score.cov = 2:1, seed = 228)

## score.cov as matrices (block factor model)
cv("score.cov list", n = n, p = pC, r = 2, score.cov = list(S3a, S3e), seed = 231)
cv("score.cov list recycled", n = n, p = pC, r = 3, score.cov = list(S3a), seed = 232)
cv("score.cov list too long", n = n, p = pC, r = 1, score.cov = list(S3e, S3a), seed = 233)
cv("score.cov matrix r 1", n = n, p = pC, r = 1, score.cov = S3a, seed = 234)
cv("score.cov array", n = n, p = pC, r = 2, score.cov = array(c(S3a, S3b), c(3,3,2)),
	seed = 235)
cv("score.cov array r 1", n = n, p = pC, r = 1, score.cov = array(S3e, c(3,3,1)), seed = 236)
cv("score.cov rank 1", n = n, p = pC, r = 2, score.cov = list(S3b, S3f), seed = 237)
cv("score.cov identity", n = n, p = pC, r = 2, score.cov = array(S3c, c(3,3,2)), seed = 238)
cv("score.cov null matrix", n = n, p = pC, r = 3, score.cov = list(S3a, S3d, S3e), seed = 239)
cv("score.cov list m 2", n = n, p = pB, r = 2, score.cov = list(S2a, S2b), seed = 240)
cv("score.cov list no center", n = n, p = pB, r = 2, score.cov = list(S2a, S2b),
	center = FALSE, seed = 241)
## one dataset: 1 x 1 matrices
cv("score.cov m 1 list of numbers", n = n, p = list(c(2,3)), r = 2, score.cov = list(2, 3),
	seed = 242)
cv("score.cov m 1 list of matrices", n = n, p = list(c(2,3)), r = 2,
	score.cov = list(matrix(2), matrix(3)), seed = 243)
cv("score.cov m 1 matrix", n = n, p = list(c(2,3)), r = 1, score.cov = matrix(2), seed = 244)
cv("score.cov m 1 array", n = n, p = list(c(2,3)), r = 2, score.cov = array(c(2,3), c(1,1,2)),
	seed = 245)
## model without factors: all empty specifications are equivalent
cv("score.cov empty list r 0", n = n, p = pB, r = 0, score.cov = list(), seed = 246)
cv("score.cov empty vector r 0", n = n, p = pB, r = 0, score.cov = numeric(0), seed = 246)
cv("score.cov empty array r 0", n = n, p = pB, r = 0,
	score.cov = array(numeric(0), c(2L, 2L, 0L)), seed = 246)

## noise.cov as numbers
cv("noise.cov NULL", n = n, p = pC, r = 1, noise.cov = NULL, seed = 251)
cv("noise.cov scalar", n = n, p = pC, r = 1, noise.cov = 0.5, seed = 252)
cv("noise.cov vector", n = n, p = pC, r = 1, noise.cov = c(0.5, 1, 2), seed = 253)
cv("noise.cov vector recycled", n = n, p = pC, r = 1, noise.cov = c(1, 4), seed = 254)
cv("noise.cov vector too long", n = n, p = pB, r = 1, noise.cov = c(1, 4, 9), seed = 255)
cv("noise.cov zero", n = n, p = pC, r = 2, noise.cov = 0, center = FALSE, seed = 256)
cv("noise.cov zero entry", n = n, p = pC, r = 2, noise.cov = c(0, 1, 0), seed = 257)
## a numeric matrix is not taken as a covariance matrix: its first entries
## are variances
cv("noise.cov numeric matrix", n = n, p = pB, r = 1, noise.cov = diag(2) + 1, seed = 258)
cv("noise.cov numeric matrix m 1", n = n, p = list(c(2,2)), r = 1, noise.cov = rand.cov(4),
	seed = 259)
cv("noise.cov numeric matrix not symmetric", n = n, p = pC, r = 1,
	noise.cov = matrix(c(1, 2, 3, 4, 5, 6), 2, 3), seed = 260)

## noise.cov as matrices
cv("noise.cov list", n = n, p = pB, r = 2, noise.cov = list(N3, N6), seed = 261)
cv("noise.cov list no center", n = n, p = pB, r = 2, noise.cov = list(N3, N6),
	center = FALSE, seed = 262)
cv("noise.cov list r 0", n = n, p = pB, r = 0, noise.cov = list(N3, N6), seed = 263)
cv("noise.cov rank deficient", n = n, p = pB, r = 1, noise.cov = list(N3r, N6r), seed = 264)
cv("noise.cov null matrix", n = n, p = pB, r = 1, noise.cov = list(matrix(0, 3, 3), N6),
	seed = 265)
cv("noise.cov identity", n = n, p = pB, r = 1, noise.cov = list(diag(3), 2 * diag(6)),
	seed = 266)
cv("noise.cov three datasets", n = n, p = pC, r = 2, noise.cov = list(N4, N12a, N12b),
	seed = 267)
cv("noise.cov single feature", n = n, p = list(2, 1), r = 0,
	noise.cov = list(diag(c(1, 0)), matrix(2)), center = FALSE, seed = 268)
cv("noise.cov single feature number", n = n, p = list(2, 1), r = 1,
	noise.cov = list(diag(2), 2), seed = 269)

## block factor model with correlated noise
cv("block model with noise matrices", n = n, p = pB, r = 2, scale.v = c(1.2, 0.8),
	score.cov = list(S2a, S2b), noise.cov = list(N3, N6r), ortho.v = "alldim", seed = 271)
cv("block model with noise matrices no center", n = n, p = pC, r = 3,
	score.cov = array(c(S3a, S3e, S3c), c(3,3,3)), noise.cov = list(N4, N12a, N12b),
	ortho.v = "none", center = FALSE, seed = 272)
cv("block model random constraints", n = n, p = pA, r = 3, score.cov = list(S3a, S3b),
	noise.cov = c(0.1, 0.2, 0.3), ortho.v = "random", seed = 273)

## dimensions equal to 1, one individual
cv("dimension 1", n = n, p = list(1, c(3,1), c(1,2)), r = 1, ortho.v = "none", seed = 281)
cv("one individual", n = 1, p = pB, r = 2, center = FALSE, seed = 282)
cv("one individual centered", n = 1, p = pB, r = 2, seed = 283)
cv("p number", n = n, p = 3, r = 1, seed = 284)

## invalid arguments
skew <- diag(3); skew[1, 2] <- 9
negative <- diag(c(1, 1, -1e-6))
cv("error r negative", n = n, p = pC, r = -1)
cv("error ortho.v", n = n, p = pC, r = 1, ortho.v = "foo")
cv("error ortho.v mode", n = n, p = pC, r = 1, ortho.v = 4)
cv("error scale.v length", n = n, p = pC, r = 1, scale.v = c(1, 2))
cv("error scale.v negative", n = n, p = pC, r = 1, scale.v = -1)
cv("error too many components", n = n, p = pC, r = 3, ortho.v = "alldim")
cv("error score.cov negative", n = n, p = pC, r = 2, score.cov = c(1, -1))
cv("error score.cov empty", n = n, p = pC, r = 1, score.cov = numeric(0))
cv("error score.cov empty list", n = n, p = pC, r = 1, score.cov = list())
cv("error score.cov string", n = n, p = pC, r = 1, score.cov = "a")
cv("error score.cov logical", n = n, p = pC, r = 1, score.cov = TRUE)
cv("error score.cov list dimensions", n = n, p = pC, r = 2, score.cov = list(S3a, S2a))
cv("error score.cov list of numbers", n = n, p = pC, r = 1, score.cov = list(S3a[1:2, ]))
cv("error score.cov matrix r 2", n = n, p = pC, r = 2, score.cov = S3a)
cv("error score.cov matrix r 0", n = n, p = pC, r = 0, score.cov = S3a)
cv("error score.cov matrix dimensions", n = n, p = pC, r = 1, score.cov = S2a)
cv("error score.cov array 1 1 r", n = n, p = pC, r = 2, score.cov = array(2, c(1L, 1L, 2L)))
cv("error score.cov array 2 2 r", n = n, p = pC, r = 2,
	score.cov = array(diag(2), c(2L, 2L, 2L)))
cv("error score.cov array r", n = n, p = pC, r = 3, score.cov = array(S3a, c(3, 3, 2)))
cv("error score.cov not symmetric", n = n, p = pC, r = 1, score.cov = list(skew),
	noise.cov = 0)
cv("error score.cov not symmetric transposed", n = n, p = pC, r = 1,
	score.cov = list(t(skew)), noise.cov = 0)
cv("error score.cov negative eigenvalue", n = n, p = pC, r = 1, score.cov = list(negative),
	noise.cov = 0)
cv("error score.cov negative eigenvalue scaled", n = n, p = pC, r = 1,
	score.cov = list(1e6 * negative), noise.cov = 0)
cv("error score.cov second matrix", n = n, p = pC, r = 2, score.cov = list(S3a, negative))
cv("error score.cov infinite", n = n, p = pC, r = 1, score.cov = list(diag(c(1, Inf, 1))))
cv("error noise.cov string", n = n, p = pC, r = 1, noise.cov = "a")
cv("error noise.cov list length", n = n, p = pB, r = 1, noise.cov = list(N3))
cv("error noise.cov dimensions", n = n, p = pB, r = 1, noise.cov = list(N3, N3))
cv("error noise.cov number in list", n = n, p = pB, r = 1, noise.cov = list(N3, 2))
cv("error noise.cov not symmetric", n = n, p = list(3, 3), r = 1, noise.cov = list(N3, skew))
cv("error noise.cov negative eigenvalue", n = n, p = list(3, 3), r = 1,
	noise.cov = list(negative, N3))
cv("error noise.cov infinite", n = n, p = list(3, 3), r = 1,
	noise.cov = list(N3, diag(c(1, Inf, 1))))
cv("error p vector", n = n, p = c(2, 3), r = 1)
## negative variances of the noise: warnings and missing values
cv("warning noise.cov negative", n = n, p = pB, r = 1, noise.cov = -1)
cv("warning noise.cov negative entry", n = n, p = pB, r = 1, noise.cov = c(1, -2))

## ---------- simulate.factor.model.cor ----------

X3 <- rand.cov(3); X6 <- rand.cov(6)
X3r <- rand.cov(3, 2); X6r <- rand.cov(6, 3)
X4 <- rand.cov(4); X12 <- rand.cov(12)

## defaults, number of components, centering
cr("default", n = n, p = pC, r = 2, score.var = c(0.9, 0.5), seed = 301)
for (center in c(TRUE, FALSE)) {
	cr(paste("r 0 center", center), n = n, p = pC, r = 0, score.var = 0.5, center = center,
		seed = 302)
	cr(paste("r 1 center", center), n = n, p = pC, r = 1, score.var = 0.5, center = center,
		seed = 303)
	cr(paste("r 3 center", center), n = n, p = pA, r = 3, score.var = c(0.9, 0.6, 0.3),
		center = center, seed = 304)
}
cr("r reduced", n = n, p = pB, r = 10, score.var = 0.5, ortho.v = "none", seed = 305)
cr("r reduced to 1", n = n, p = list(3, 1), r = 3, score.var = 0.5, seed = 306)
cr("r 2.9", n = n, p = pA, r = 2.9, score.var = 0.5, seed = 307)

## score.var
cr("score.var recycled", n = n, p = pA, r = 3, score.var = 0.4, seed = 311)
cr("score.var not sorted", n = n, p = pA, r = 3, score.var = c(0.3, 0.9, 0.6), seed = 312)
cr("score.var recycled then sorted", n = n, p = pA, r = 3, score.var = c(0.3, 0.9),
	seed = 313)
cr("score.var too long", n = n, p = pA, r = 2, score.var = c(0.9, 0.5, 0.2, 1), seed = 314)
cr("score.var zero", n = n, p = pA, r = 2, score.var = 0, seed = 315)
cr("score.var one", n = n, p = pA, r = 2, score.var = 1, seed = 316)
cr("score.var zero and one", n = n, p = pA, r = 2, score.var = c(0, 1), seed = 317)
cr("score.var matrix", n = n, p = pA, r = 2, score.var = matrix(c(0.2, 0.4, 0.6, 0.8), 2),
	seed = 318)
cr("score.var r 0 empty", n = n, p = pA, r = 0, score.var = numeric(0), seed = 319)

## x.cov
cr("x.cov NULL", n = n, p = pB, r = 2, score.var = c(0.9, 0.5), x.cov = NULL, seed = 321)
cr("x.cov scalar", n = n, p = pB, r = 2, score.var = c(0.9, 0.5), x.cov = 4, seed = 322)
cr("x.cov vector", n = n, p = pC, r = 2, score.var = c(0.9, 0.5), x.cov = c(1, 4, 0.25),
	seed = 323)
cr("x.cov vector recycled", n = n, p = pC, r = 2, score.var = c(0.9, 0.5), x.cov = c(2, 3),
	seed = 324)
cr("x.cov vector too long", n = n, p = pB, r = 1, score.var = 0.5, x.cov = c(2, 3, 5),
	seed = 325)
cr("x.cov zero", n = n, p = pB, r = 1, score.var = 0.5, x.cov = 0, seed = 326)
cr("x.cov numeric matrix", n = n, p = pB, r = 1, score.var = 0.5, x.cov = diag(2) + 1,
	seed = 327)
cr("x.cov numeric matrix not symmetric", n = n, p = pC, r = 1, score.var = 0.5,
	x.cov = matrix(c(1, 2, 3, 4, 5, 6), 2, 3), seed = 328)
cr("x.cov list", n = n, p = pB, r = 2, score.var = c(0.9, 0.5), x.cov = list(X3, X6),
	seed = 331)
cr("x.cov list no center", n = n, p = pB, r = 2, score.var = c(0.9, 0.5),
	x.cov = list(X3, X6), center = FALSE, seed = 332)
cr("x.cov list r 0", n = n, p = pB, r = 0, score.var = 0, x.cov = list(X3, X6), seed = 333)
cr("x.cov list identity", n = n, p = pB, r = 1, score.var = 0.5,
	x.cov = list(diag(3), 4 * diag(6)), seed = 334)
cr("x.cov list three datasets", n = n, p = pC, r = 2, score.var = c(0.8, 0.2),
	x.cov = list(X4, X12, 2 * X12), ortho.v = "none", seed = 335)
cr("x.cov rank deficient", n = n, p = pB, r = 1, score.var = 0.5, x.cov = list(X3r, X6r),
	seed = 336)
cr("x.cov null matrix", n = n, p = pB, r = 1, score.var = 0.5,
	x.cov = list(matrix(0, 3, 3), X6), seed = 337)

## ortho.v
for (ortho in c("cyclical", "random", "alldim", "maxdim", "none"))
	cr(paste("ortho.v", ortho), n = n, p = pA, r = 3, score.var = c(0.9, 0.6, 0.3),
		ortho.v = ortho, seed = 341)
cr("ortho.v mode", n = n, p = pA, r = 3, score.var = c(0.9, 0.6, 0.3), ortho.v = 1, seed = 342)
cr("ortho.v modes", n = n, p = pA, r = 2, score.var = c(0.9, 0.6), ortho.v = c(1, 2, 3),
	seed = 343)
cr("ortho.v partial none", n = n, p = pA, r = 3, score.var = 0.5, ortho.v = "no", seed = 344)
cr("ortho.v none no center", n = n, p = pA, r = 4, score.var = 0.5, ortho.v = "none",
	center = FALSE, seed = 345)

## dimensions equal to 1, one individual
cr("dimension 1", n = n, p = list(1, c(3,1), c(1,2)), r = 1, score.var = 0.5,
	ortho.v = "none", seed = 351)
cr("dimension 1 alldim", n = n, p = list(1, c(3,1)), r = 1, score.var = 0.5,
	ortho.v = "alldim", center = FALSE, seed = 352)
cr("one individual r 1", n = 1, p = pB, r = 1, score.var = 0.5, center = FALSE, seed = 353)
cr("p number", n = n, p = 3, r = 2, score.var = 0.5, seed = 354)

## invalid arguments
cr("error r negative", n = n, p = pB, r = -1, score.var = 0.5)
cr("error ortho.v", n = n, p = pB, r = 1, score.var = 0.5, ortho.v = "foo")
cr("error ortho.v mode", n = n, p = pB, r = 1, score.var = 0.5, ortho.v = 3)
cr("error too many components", n = n, p = pC, r = 4, score.var = 0.5, ortho.v = "alldim")
cr("error score.var above 1", n = n, p = pB, r = 1, score.var = 1.5)
cr("error score.var negative", n = n, p = pB, r = 2, score.var = c(0.5, -0.1))
cr("error score.var string", n = n, p = pB, r = 1, score.var = "a")
cr("error score.var empty", n = n, p = pB, r = 1, score.var = numeric(0))
cr("error x.cov negative", n = n, p = pB, r = 1, score.var = 0.5, x.cov = c(1, -1))
cr("error x.cov string", n = n, p = pB, r = 1, score.var = 0.5, x.cov = "a")
cr("error x.cov logical", n = n, p = pB, r = 1, score.var = 0.5, x.cov = TRUE)
cr("error x.cov list length", n = n, p = pB, r = 1, score.var = 0.5, x.cov = list(X3))
cr("error x.cov number in list", n = n, p = list(3, 1), r = 1, score.var = 0.5,
	x.cov = list(X3, 2))
cr("error x.cov dimensions", n = n, p = pB, r = 1, score.var = 0.5,
	x.cov = list(diag(2), diag(3)))
cr("error x.cov not square", n = n, p = pB, r = 1, score.var = 0.5,
	x.cov = list(X3, X6[, 1:3]))
cr("error x.cov not symmetric", n = n, p = pB, r = 1, score.var = 0.5,
	x.cov = list(skew, X6))
cr("error x.cov negative eigenvalue", n = n, p = pB, r = 1, score.var = 0.5,
	x.cov = list(negative, X6))
cr("error x.cov infinite", n = n, p = pB, r = 1, score.var = 0.5,
	x.cov = list(diag(c(1, Inf, 1)), X6))
## defect of the R function: with one individual and several components the
## scores of a dataset lose their dimensions and R stops with an error
cr("R error one individual r 2", n = 1, p = pB, r = 2, score.var = 0.5, center = FALSE,
	seed = 361)

## ---------- output ----------

is.error <- sapply(cases, function(case) !is.null(case$error))
cat("cases:", length(cases), " errors in R:", sum(is.error), "\n")
for (case in cases[is.error])
	cat("  R error |", case$id, "|", substr(case$error, 1, 80), "\n")
ids <- sapply(cases, "[[", "id")
stopifnot(!anyDuplicated(ids))
out <- list(R = R.version.string, qr = qr.ref, cases = cases)
write.reference(out, file.path(here, "simulation.json"))
