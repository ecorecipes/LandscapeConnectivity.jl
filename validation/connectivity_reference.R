#!/usr/bin/env Rscript
# Independent numerical cross-validation of LandscapeConnectivity.jl against:
#   - R gdistance 1.6.5 (costDistance, accCost, passage(theta=0), transitionMatrix commute-time)
#   - R landscapemetrics 2.2.1 (patch, class, and landscape FRAGSTATS metrics)
#   - R igraph 2.3.4 (weighted shortest paths and tropical max-product paths)
#   - R survival 3.8.6 (exact conditional logistic regression clogit for iSSF)
#
# Licence boundary: zero GPL R source code is copied into LandscapeConnectivity.jl;
# only public API numerical outputs are exported as JSON fixtures for test/test_validation.jl.

suppressPackageStartupMessages({
  library(gdistance)
  library(raster)
  library(terra)
  library(landscapemetrics)
  library(igraph)
  library(survival)
  library(MASS)
  library(jsonlite)
})

# ------------------------------------------------------------------------------
# 1. gdistance: least-cost, corridor accCost, passage(theta=0), commute-time
# ------------------------------------------------------------------------------
set.seed(20261130)

res_mat <- matrix(c(
   1.0,  2.0,  8.0, 12.0,  4.0,  2.0,
   1.5,  1.2,  9.0, 15.0,  3.0,  1.8,
   4.0,  2.5,  2.0,  2.2,  2.5,  3.5,
  10.0, 14.0,  3.0, 18.0,  8.0,  5.0,
  12.0,  6.0,  2.0,  4.0,  2.0,  1.5,
   5.0,  3.0,  1.5,  2.0,  1.2,  1.0
), nrow = 6, ncol = 6, byrow = TRUE)

make_raster_from_mat <- function(mat, cs = 1.0) {
  raster(
    mat,
    xmn = 0, xmx = ncol(mat) * cs,
    ymn = 0, ymx = nrow(mat) * cs,
    crs = "+proj=utm +zone=18 +datum=WGS84 +units=m"
  )
}

focal_rc <- list(c(1, 1), c(1, 6), c(3, 3), c(6, 1), c(6, 6))

rc_to_cells <- function(r, rc_list) {
  sapply(rc_list, function(rc) cellFromRowCol(r, rc[1], rc[2]))
}

# Exact commute-time distance from gdistance's geoCorrected transitionMatrix
commute_from_tr <- function(tr, cells) {
  W <- as.matrix(transitionMatrix(tr))
  W <- 0.5 * (W + t(W))
  diag(W) <- 0
  vol_g <- sum(W)
  L <- diag(rowSums(W)) - W
  Lp <- MASS::ginv(L)
  k <- length(cells)
  C <- matrix(0.0, k, k)
  for (i in seq_len(k)) {
    for (j in seq_len(k)) {
      if (i != j) {
        ci <- cells[i]
        cj <- cells[j]
        C[i, j] <- vol_g * (Lp[ci, ci] + Lp[cj, cj] - 2.0 * Lp[ci, cj])
      }
    }
  }
  list(vol_g = vol_g, commute = unname(C))
}

run_gdistance_case <- function(mat, cs, dirs, combine) {
  r_cond <- make_raster_from_mat(1.0 / mat, cs)
  tfun <- if (combine == "arithmetic") {
    mean
  } else {
    function(x) 2.0 / (1.0 / x[1] + 1.0 / x[2])
  }
  tr_raw <- transition(r_cond, transitionFunction = tfun, directions = dirs)
  tr_c <- geoCorrection(tr_raw, type = "c", multpl = FALSE)
  tr_r <- geoCorrection(tr_raw, type = "r", multpl = FALSE)
  cells <- rc_to_cells(r_cond, focal_rc)
  pts <- xyFromCell(r_cond, cells)
  lc_mat <- as.matrix(costDistance(tr_c, pts))
  # Try gdistance::commuteDistance; fall back to exact Chandra formula on transitionMatrix(tr_r)
  # (gdistance 1.6.5 has an upstream Matrix/igraph subscript bug in .rD on R 4.6.0)
  cm_native <- tryCatch(unname(as.matrix(commuteDistance(tr_r, pts))), error = function(e) NULL)
  cm_tr <- commute_from_tr(tr_r, cells)
  list(
    cell_size = cs,
    directions = dirs,
    combine = combine,
    vol_g = cm_tr$vol_g,
    least_cost = unname(lc_mat),
    commute = if (!is.null(cm_native)) cm_native else cm_tr$commute,
    commute_source = if (!is.null(cm_native)) "gdistance::commuteDistance" else "transitionMatrix_ginv"
  )
}

gd_8_arith <- run_gdistance_case(res_mat, 1.0, 8, "arithmetic")
gd_8_harm  <- run_gdistance_case(res_mat, 1.0, 8, "harmonic")
gd_4_harm  <- run_gdistance_case(res_mat, 1.0, 4, "harmonic")
gd_8_cs10  <- run_gdistance_case(res_mat, 10.0, 8, "harmonic")

# Accumulated cost corridor & net random-walk passage (theta = 0) from (1,1) to (6,6)
r_cond_h <- make_raster_from_mat(1.0 / res_mat, 1.0)
tr_h <- geoCorrection(
  transition(r_cond_h, function(x) 2.0 / (1.0 / x[1] + 1.0 / x[2]), directions = 8),
  type = "c", multpl = FALSE
)
pt_start <- xyFromCell(r_cond_h, cellFromRowCol(r_cond_h, 1, 1))
pt_end   <- xyFromCell(r_cond_h, cellFromRowCol(r_cond_h, 6, 6))
acc_s <- as.matrix(accCost(tr_h, pt_start))
acc_t <- as.matrix(accCost(tr_h, pt_end))
min_c <- acc_s[6, 6]
corridor_gd <- acc_s + acc_t - min_c
passage_net <- as.matrix(passage(tr_h, pt_start, pt_end, theta = 0, totalNet = "net"))

# Barrier wall surface (row 4 blocked except col 3)
res_barrier <- res_mat
res_barrier[4, c(1, 2, 4, 5, 6)] <- NA
r_cond_bar <- make_raster_from_mat(1.0 / res_barrier, 1.0)
tr_bar <- geoCorrection(
  transition(r_cond_bar, function(x) 2.0 / (1.0 / x[1] + 1.0 / x[2]), directions = 8),
  type = "c", multpl = FALSE
)
pts_bar <- xyFromCell(r_cond_bar, rc_to_cells(r_cond_bar, focal_rc))
gd_barrier_lc <- unname(as.matrix(costDistance(tr_bar, pts_bar)))

# ------------------------------------------------------------------------------
# 2. igraph: weighted shortest paths & max-product paths on 7-patch network
# ------------------------------------------------------------------------------
patch_areas <- c(12.0, 8.0, 15.0, 1.5, 14.0, 9.0, 11.0)
P_mat <- matrix(0.0, 7, 7)
diag(P_mat) <- 1.0
add_sym <- function(M, i, j, val) { M[i, j] <- val; M[j, i] <- val; M }
P_mat <- add_sym(P_mat, 1, 2, 0.72)
P_mat <- add_sym(P_mat, 1, 3, 0.65)
P_mat <- add_sym(P_mat, 2, 3, 0.80)
P_mat <- add_sym(P_mat, 3, 4, 0.75)
P_mat <- add_sym(P_mat, 4, 5, 0.70)
P_mat <- add_sym(P_mat, 5, 6, 0.78)
P_mat <- add_sym(P_mat, 5, 7, 0.68)
P_mat <- add_sym(P_mat, 6, 7, 0.82)
P_mat <- add_sym(P_mat, 3, 5, 0.05)

el <- which(P_mat > 0 & upper.tri(P_mat), arr.ind = TRUE)
w_neglog <- -log(P_mat[el])
g_hab <- graph_from_edgelist(el, directed = FALSE)
d_neglog <- distances(g_hab, weights = w_neglog)
p_star_igraph <- exp(-d_neglog)

W_irr <- matrix(0.0, 7, 7)
W_irr <- add_sym(W_irr, 1, 2, 0.5)
W_irr <- add_sym(W_irr, 2, 3, 1.2)
W_irr <- add_sym(W_irr, 1, 4, 0.4)
W_irr <- add_sym(W_irr, 4, 3, 0.8)
W_irr <- add_sym(W_irr, 3, 5, 0.6)
W_irr <- add_sym(W_irr, 5, 6, 1.5)
W_irr <- add_sym(W_irr, 2, 5, 0.25)
el_w <- which(W_irr > 0 & upper.tri(W_irr), arr.ind = TRUE)
g_irr <- make_empty_graph(n = 7, directed = FALSE)
g_irr <- add_edges(g_irr, as.vector(t(el_w)))
d_irr <- distances(g_irr, weights = 1.0 / W_irr[el_w])

# ------------------------------------------------------------------------------
# 3. landscapemetrics: patch, class, and landscape FRAGSTATS metrics
# ------------------------------------------------------------------------------
lsm_mat <- matrix(c(
  1, 1, 1, 2, 2, 3, 3, 3,
  1, 1, 2, 2, 2, 3, 1, 3,
  1, 2, 2, 3, 3, 3, 1, 1,
  2, 2, 3, 3, 1, 1, 1, 2,
  2, 3, 3, 1, 1, 1, 2, 2,
  3, 3, 1, 1, 2, 2, 2, 3,
  3, 1, 1, 2, 2, 3, 3, 3,
  1, 1, 2, 2, 3, 3, 3, 2
), nrow = 8, ncol = 8, byrow = TRUE)

extract_lsm <- function(mat, cs, dirs) {
  r <- terra::rast(mat)
  terra::ext(r) <- c(0, ncol(mat) * cs, 0, nrow(mat) * cs)
  terra::crs(r) <- "EPSG:32618"

  cm_list <- list(
    ca = lsm_c_ca(r),
    pland = lsm_c_pland(r),
    np = lsm_c_np(r, directions = dirs),
    pd = lsm_c_pd(r, directions = dirs),
    lpi = lsm_c_lpi(r, directions = dirs),
    te = lsm_c_te(r, count_boundary = FALSE),
    ed = lsm_c_ed(r, count_boundary = FALSE),
    ai = lsm_c_ai(r),
    cohesion = lsm_c_cohesion(r, directions = dirs),
    division = lsm_c_division(r, directions = dirs),
    mesh = lsm_c_mesh(r, directions = dirs)
  )
  classes <- sort(unique(as.integer(mat)))
  cls_out <- lapply(classes, function(cl) {
    vals <- list(class = cl)
    for (nm in names(cm_list)) {
      df <- cm_list[[nm]]
      vals[[nm]] <- df$value[df$class == cl][1]
    }
    vals
  })

  p_area <- lsm_p_area(r, directions = dirs)
  p_perim <- lsm_p_perim(r, directions = dirs)
  p_para <- lsm_p_para(r, directions = dirs)
  p_shape <- lsm_p_shape(r, directions = dirs)
  p_frac <- lsm_p_frac(r, directions = dirs)
  p_df <- data.frame(
    class = p_area$class,
    id = p_area$id,
    area = p_area$value,
    perim = p_perim$value,
    para = p_para$value,
    shape = p_shape$value,
    frac = p_frac$value
  )
  p_df <- p_df[order(p_df$class, p_df$area, p_df$perim, p_df$shape), ]

  lm_out <- list(
    pr = lsm_l_pr(r)$value[1],
    shdi = lsm_l_shdi(r)$value[1],
    sidi = lsm_l_sidi(r)$value[1],
    shei = lsm_l_shei(r)$value[1],
    contag = lsm_l_contag(r)$value[1],
    lpi = lsm_l_lpi(r, directions = dirs)$value[1],
    te = lsm_l_te(r, count_boundary = FALSE)$value[1],
    ed = lsm_l_ed(r, count_boundary = FALSE)$value[1],
    division = lsm_l_division(r, directions = dirs)$value[1],
    mesh = lsm_l_mesh(r, directions = dirs)$value[1]
  )

  list(
    cell_size = cs,
    directions = dirs,
    class_metrics = cls_out,
    patch_metrics = p_df,
    landscape_metrics = lm_out
  )
}

lsm_8 <- extract_lsm(lsm_mat, 30.0, 8)
lsm_4 <- extract_lsm(lsm_mat, 30.0, 4)

# ------------------------------------------------------------------------------
# 4. survival::clogit: exact conditional logistic regression for iSSF
# ------------------------------------------------------------------------------
set.seed(20261130)
n_strata <- 60
m_per_stratum <- 10
true_beta <- c(1.1, -0.35, 0.45, 0.8)

stratum_vec <- integer(0)
used_vec <- integer(0)
X_list <- list()

for (s in seq_len(n_strata)) {
  hab <- rnorm(m_per_stratum, 0, 1.0)
  sl  <- rgamma(m_per_stratum, shape = 2.0, scale = 1.5)
  lsl <- log(sl)
  ct  <- cos(runif(m_per_stratum, -pi, pi))
  Xs  <- cbind(hab, sl, lsl, ct)
  eta <- as.vector(Xs %*% true_beta)
  probs <- exp(eta - max(eta))
  probs <- probs / sum(probs)
  chosen <- sample.int(m_per_stratum, size = 1, prob = probs)
  u <- integer(m_per_stratum)
  u[chosen] <- 1L
  stratum_vec <- c(stratum_vec, rep(s, m_per_stratum))
  used_vec <- c(used_vec, u)
  X_list[[s]] <- Xs
}
X_all <- do.call(rbind, X_list)
colnames(X_all) <- c("habitat", "step_length", "log_step_length", "cos_turn")
df_issf <- as.data.frame(X_all)
df_issf$used <- used_vec
df_issf$stratum <- stratum_vec

fit_clogit <- clogit(
  used ~ habitat + step_length + log_step_length + cos_turn + strata(stratum),
  data = df_issf,
  method = "exact"
)
vc <- vcov(fit_clogit)
se <- sqrt(diag(vc))

issf_out <- list(
  stratum_id = stratum_vec,
  used = as.logical(used_vec),
  covariates = unname(X_all),
  cov_names = c("habitat", "step_length", "log_step_length", "cos_turn"),
  coef = unname(as.numeric(coef(fit_clogit))),
  se = unname(as.numeric(se)),
  vcov = unname(vc),
  null_loglik = as.numeric(fit_clogit$loglik[1]),
  loglik = as.numeric(fit_clogit$loglik[2]),
  aic = as.numeric(AIC(fit_clogit)),
  concordance = as.numeric(fit_clogit$concordance[["concordance"]])
)

# ------------------------------------------------------------------------------
# Write provenance-stamped JSON fixture
# ------------------------------------------------------------------------------
fixture <- list(
  metadata = list(
    generator = "validation/connectivity_reference.R",
    r_version = R.version.string,
    packages = list(
      gdistance = as.character(packageVersion("gdistance")),
      landscapemetrics = as.character(packageVersion("landscapemetrics")),
      igraph = as.character(packageVersion("igraph")),
      survival = as.character(packageVersion("survival")),
      raster = as.character(packageVersion("raster")),
      terra = as.character(packageVersion("terra")),
      jsonlite = as.character(packageVersion("jsonlite"))
    )
  ),
  gdistance = list(
    resistance_matrix = unname(res_mat),
    resistance_barrier = unname(res_barrier),
    focal_rc = focal_rc,
    case_8_arith = gd_8_arith,
    case_8_harm = gd_8_harm,
    case_4_harm = gd_4_harm,
    case_8_cs10 = gd_8_cs10,
    corridor_11_66 = unname(corridor_gd),
    passage_net_11_66 = unname(passage_net),
    barrier_least_cost = gd_barrier_lc
  ),
  igraph = list(
    patch_areas = patch_areas,
    dispersal_probs = unname(P_mat),
    p_star = unname(p_star_igraph),
    irregular_conductance = unname(W_irr),
    irregular_least_cost = unname(d_irr)
  ),
  landscapemetrics = list(
    grid = unname(lsm_mat),
    case_dir8 = lsm_8,
    case_dir4 = lsm_4
  ),
  clogit = issf_out
)

out_dir <- file.path("test", "fixtures", "validation")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
out_path <- file.path(out_dir, "r_connectivity_reference.json")
write_json(fixture, out_path, auto_unbox = TRUE, digits = 12, na = "string", pretty = TRUE)
cat("Wrote", out_path, "\n")
