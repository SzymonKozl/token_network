library(arrow)
library(dplyr)
library(igraph)

# Compares attention graphs of pruned models: data/rj_{experts kept}/attention.
# For each model: disparity-filter backbone, then mean shortest-path distance
# (with its distribution), mean local clustering coefficient and the
# distribution of edge lengths (token position differences).
#
# Memory: one model at a time. The full graph is never built as an igraph
# object; the disparity filter runs on plain edge vectors and only the
# (much smaller) backbone becomes an igraph graph.

DATA_DIR <- "./data"
OUT_DIR <- "./data_analysis/results"
PPL_CSV <- file.path(OUT_DIR, "perplexity_c4.csv") # from perplexity.py
# unpruned model: does not depend on the pruning method, shared by all of them
UNPRUNED_DIR <- file.path(DATA_DIR, "rj_128")
CONTEXT_LIMIT <- 32768 # Qwen3 native context; later tokens may be noisy
ALPHA <- 0.01

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# ---------------------------------------------------------------------------
# disparity filter (Serrano, Boguna, Vespignani 2009), undirected
#
# For an edge (i, j) with weight w, seen from node i with degree k and
# strength s: p = w / s, alpha = (1 - p)^(k - 1). An edge is kept if it is
# significant (alpha < threshold) from at least one of its endpoints. Nodes
# with degree 1 give alpha = 1, i.e. their only edge is judged by the other
# endpoint.
# ---------------------------------------------------------------------------

disparity_alpha <- function(w, s, k) {
  ifelse(k > 1, (1 - w / s)^(k - 1), 1)
}

# sum of x per 1-based node id, for nodes 1..n
node_sum <- function(ids, x, n) {
  agg <- rowsum(x, ids)
  out <- numeric(n)
  out[as.integer(rownames(agg))] <- agg[, 1]
  out
}

# returns a logical mask over edges (from, to are 1-based node ids)
disparity_keep <- function(from, to, w, n, alpha) {
  k <- tabulate(from, n) + tabulate(to, n)
  s <- node_sum(from, w, n) + node_sum(to, w, n)
  pmin(
    disparity_alpha(w, s[from], k[from]),
    disparity_alpha(w, s[to], k[to])
  ) < alpha
}

# alternative: plain weight threshold
weight_keep <- function(w, thold) w > thold

# ---------------------------------------------------------------------------
# per-model analysis
#
# Two variants per model:
#   all        - the whole graph
#   no_token0  - token 0 (attention sink: the top-attended token of every
#                token in the less pruned models) removed together with its
#                edges BEFORE the disparity filter, so significance is judged
#                among the remaining edges only
# ---------------------------------------------------------------------------

VARIANTS <- c(all = "all tokens", no_token0 = "token 0 removed")

# edge length bins: [2^k, 2^(k+1)), k = 0..15, covers lengths 1..65535
LENGTH_BREAKS <- 2^(0:16)
# geometric check of edge lengths: plot and fit lengths up to this quantile
# (the far tail is sparse: mostly counts of 0 or 1); set to 1 to use all
PMF_MAX_QUANTILE <- 0.99

# Returns list(stats = one-row data.frame, distr = data.frame(distance, n_pairs),
#              elen = data.frame(bin_lo, bin_hi, n_edges),
#              elen_pmf = data.frame(length, n_edges) for every length with n_edges > 0).
# Mean distance and the distribution come from one distance_table() call
# (unweighted, each unordered pair once), so the all-pairs search runs once.
backbone_stats <- function(from, to, w, n, label) {
  n_edges <- length(w)
  keep <- disparity_keep(from, to, w, n, ALPHA)
  n_kept <- sum(keep)
  cat(sprintf(
    "[%s] %d nodes, kept %d / %d edges (%.3f%%)\n",
    label, n, n_kept, n_edges, 100 * n_kept / n_edges
  ))

  g <- make_graph(rbind(from[keep], to[keep]), n = n, directed = FALSE)
  # edge length: distance between token positions (renumbering keeps differences)
  elen <- from[keep] - to[keep]
  rm(keep)
  stopifnot(all(elen >= 1), max(elen) < max(LENGTH_BREAKS))
  elen_counts <- hist(elen, breaks = LENGTH_BREAKS, right = FALSE, plot = FALSE)$counts
  elen_exact <- tabulate(elen)
  elen_nz <- which(elen_exact > 0)
  comps <- components(g)
  dt <- distance_table(g, directed = FALSE)
  counts <- dt$res # counts[d] = number of node pairs at distance d
  mean_dist <- sum(seq_along(counts) * counts) / sum(counts)
  # mean over nodes with degree >= 2 (local clustering is undefined below that)
  mean_clust <- transitivity(g, type = "localaverage", isolates = "NaN")
  cat(sprintf(
    "[%s] mean distance %.4f, mean local clustering %.4f, %d components\n",
    label, mean_dist, mean_clust, comps$no
  ))

  list(
    stats = data.frame(
      n_nodes = n,
      n_edges = n_edges,
      n_edges_kept = n_kept,
      frac_edges_kept = n_kept / n_edges,
      n_components = comps$no,
      largest_component_frac = max(comps$csize) / n,
      unconnected_pairs = dt$unconnected,
      mean_distance = mean_dist,
      max_distance = length(counts),
      mean_clustering = mean_clust,
      frac_nodes_degree_lt2 = mean(degree(g) < 2),
      mean_edge_length = mean(elen),
      median_edge_length = median(elen)
    ),
    distr = data.frame(distance = seq_along(counts), n_pairs = counts),
    elen = data.frame(
      bin_lo = head(LENGTH_BREAKS, -1),
      bin_hi = tail(LENGTH_BREAKS, -1) - 1, # inclusive
      n_edges = elen_counts
    ),
    elen_pmf = data.frame(length = elen_nz, n_edges = elen_exact[elen_nz])
  )
}

DISTR_DIR <- file.path(OUT_DIR, "distance_distributions")
dir.create(DISTR_DIR, showWarnings = FALSE, recursive = TRUE)

# bar plot of the share of connected node pairs at each distance, mean marked
plot_distance_distribution <- function(distr, mean_dist, experts, variant) {
  png_path <- file.path(DISTR_DIR, sprintf("distance_distribution_%s_%03d.png", variant, experts))
  png(png_path, width = 1600, height = 1100, res = 200)
  frac <- distr$n_pairs / sum(distr$n_pairs)
  mids <- barplot(
    frac,
    names.arg = distr$distance,
    col = "steelblue", border = NA,
    ylim = c(0, 1.08 * max(frac)),
    las = 1,
    xlab = "shortest-path distance (hops)",
    ylab = "fraction of connected node pairs",
    main = sprintf("Distance distribution: %d experts kept, %s", experts, VARIANTS[[variant]]),
    sub = sprintf("disparity backbone, alpha = %g, first %d tokens", ALPHA, CONTEXT_LIMIT),
    cex.sub = 0.8
  )
  box(bty = "l")
  # bars sit at mids[d] for distance d; place the mean on the same scale
  step <- if (length(mids) > 1) mids[2] - mids[1] else 1
  abline(v = mids[1] + (mean_dist - 1) * step, col = "firebrick", lty = 2, lwd = 2)
  legend("topright", bty = "n", col = "firebrick", lty = 2, lwd = 2,
         legend = sprintf("mean = %.3f", mean_dist))
  dev.off()
  cat("saved", png_path, "\n")
}

ELEN_DIR <- file.path(OUT_DIR, "edge_length_distributions")
dir.create(ELEN_DIR, showWarnings = FALSE, recursive = TRUE)

# histogram of backbone edge lengths on a log x axis (power-of-2 bins), median marked
plot_edge_length_distribution <- function(elen, median_len, experts, variant) {
  png_path <- file.path(ELEN_DIR, sprintf("edge_length_%s_%03d.png", variant, experts))
  png(png_path, width = 1600, height = 1100, res = 200)
  frac <- elen$n_edges / sum(elen$n_edges)
  lo <- elen$bin_lo
  hi <- elen$bin_hi + 1 # right edge of [lo, hi)
  plot(
    NA, xlim = c(1, max(hi[frac > 0])), ylim = c(0, 1.08 * max(frac)),
    log = "x", xaxt = "n", las = 1,
    xlab = "edge length = position difference (tokens, log scale)",
    ylab = "fraction of backbone edges",
    main = sprintf("Edge length distribution: %d experts kept, %s", experts, VARIANTS[[variant]]),
    sub = sprintf("disparity backbone, alpha = %g, first %d tokens, bins [2^k, 2^(k+1))", ALPHA, CONTEXT_LIMIT),
    cex.sub = 0.8
  )
  rect(lo, 0, hi, frac, col = "steelblue", border = "white")
  axis(1, at = 10^(0:5), labels = c("1", "10", "100", "1k", "10k", "100k"))
  abline(v = median_len, col = "firebrick", lty = 2, lwd = 2)
  legend("topright", bty = "n", col = "firebrick", lty = 2, lwd = 2,
         legend = sprintf("median = %g", median_len))
  box(bty = "l")
  dev.off()
  cat("saved", png_path, "\n")
}

# Edge length: geometric or power law? One PNG, two panels, same data.
#   left  - log y, linear x: geometric P(l) = p (1 - p)^(l - 1) is a line,
#           log P = a + b l with b = log(1 - p)
#   right - log-log: power law P(l) ~ l^gamma is a line, log P = c + gamma log l
# Each panel has a linear fit of log P, weighted by counts (lengths with 0 edges
# cannot be logged; weighting keeps sparse tail lengths from dominating). Both
# panels also show the maximum-likelihood geometric, p = 1 / mean length, for
# comparison. Fits use lengths up to the PMF_MAX_QUANTILE quantile (the MLE is
# then only approximately that of the truncated geometric).
# Returns one row with all fits.
plot_edge_length_pmf <- function(pmf, experts, variant) {
  total <- sum(pmf$n_edges)
  cum <- cumsum(pmf$n_edges) / total
  max_len <- pmf$length[which(cum >= PMF_MAX_QUANTILE)[1]]
  d <- pmf[pmf$length <= max_len, ]
  d$p <- d$n_edges / total # probabilities w.r.t. all edges

  geo <- lm(log(p) ~ length, data = d, weights = n_edges)
  pl <- lm(log(p) ~ log(length), data = d, weights = n_edges)
  a <- unname(coef(geo)[1])
  b <- unname(coef(geo)[2])
  c0 <- unname(coef(pl)[1])
  gamma <- unname(coef(pl)[2])
  r2_geo <- summary(geo)$r.squared
  r2_pl <- summary(pl)$r.squared
  p_mle <- 1 / weighted.mean(d$length, d$n_edges)

  pt_col <- adjustcolor("steelblue", alpha.f = 0.6)
  pm <- function(x) if (x >= 0) "+" else "-"
  geo_mle_label <- sprintf("geometric MLE: p = 1/mean = %.4f", p_mle)
  xs_lin <- seq(1, max_len, length.out = 400)
  xs_log <- exp(seq(0, log(max_len), length.out = 400))

  png_path <- file.path(ELEN_DIR, sprintf("edge_length_pmf_%s_%03d.png", variant, experts))
  png(png_path, width = 3000, height = 1150, res = 200)
  par(mfrow = c(1, 2), mar = c(5, 6.5, 3, 1.5), oma = c(1.5, 0, 2.5, 0))

  # left: geometric check
  plot(
    d$length, d$p,
    log = "y", pch = 16, cex = 0.5, col = pt_col, las = 1,
    xlab = "edge length = position difference (tokens)", ylab = "",
    main = "log-linear: geometric is a straight line"
  )
  title(ylab = "P(length) (log scale)", line = 5)
  grid()
  lines(xs_lin, exp(a + b * xs_lin), col = "firebrick", lwd = 2)
  lines(xs_lin, p_mle * (1 - p_mle)^(xs_lin - 1), col = "darkgreen", lwd = 2, lty = 2)
  legend(
    "topright", bty = "n", cex = 0.8,
    col = c(pt_col, "firebrick", "darkgreen"), pch = c(16, NA, NA), lty = c(NA, 1, 2), lwd = c(NA, 2, 2),
    legend = c(
      "empirical P(length)",
      sprintf("fit: log P = %.3f %s %.4f l  (R² = %.3f, p = %.4f)", a, pm(b), abs(b), r2_geo, 1 - exp(b)),
      geo_mle_label
    )
  )

  # right: power-law check
  plot(
    d$length, d$p,
    log = "xy", pch = 16, cex = 0.5, col = pt_col, las = 1,
    xlab = "edge length = position difference (tokens, log scale)", ylab = "",
    main = "log-log: power law is a straight line"
  )
  title(ylab = "P(length) (log scale)", line = 5)
  grid(equilogs = FALSE)
  lines(xs_log, exp(c0 + gamma * log(xs_log)), col = "darkorange", lwd = 2)
  lines(xs_log, p_mle * (1 - p_mle)^(xs_log - 1), col = "darkgreen", lwd = 2, lty = 2)
  legend(
    "bottomleft", bty = "n", cex = 0.8,
    col = c(pt_col, "darkorange", "darkgreen"), pch = c(16, NA, NA), lty = c(NA, 1, 2), lwd = c(NA, 2, 2),
    legend = c(
      "empirical P(length)",
      sprintf("fit: log P = %.3f %s %.3f log l  (R² = %.3f)", c0, pm(gamma), abs(gamma), r2_pl),
      geo_mle_label
    )
  )

  mtext(
    sprintf("Edge length distribution: %d experts kept, %s", experts, VARIANTS[[variant]]),
    side = 3, outer = TRUE, line = 0.8, font = 2, cex = 1.3
  )
  mtext(
    sprintf(
      "disparity backbone, alpha = %g, first %d tokens; lengths <= %d (%g%% of edges); fits weighted by edge counts",
      ALPHA, CONTEXT_LIMIT, max_len, 100 * PMF_MAX_QUANTILE
    ),
    side = 1, outer = TRUE, line = 0.3, cex = 0.8
  )
  dev.off()
  cat("saved", png_path, "\n")

  data.frame(
    experts_kept = experts, variant = variant,
    max_length = max_len, quantile = PMF_MAX_QUANTILE,
    geo_intercept = a, geo_slope = b, geo_r_squared = r2_geo,
    p_from_slope = 1 - exp(b), p_mle = p_mle,
    pl_intercept = c0, pl_exponent = gamma, pl_r_squared = r2_pl
  )
}

analyze_model <- function(path, experts) {
  cat(sprintf("[%d experts] loading %s\n", experts, path))

  # edges point to earlier tokens, so dropping rows past the limit also drops
  # every edge touching those nodes
  nodes <- open_dataset(file.path(path, "attention"), format = "parquet") %>%
    filter(token_idx < CONTEXT_LIMIT) %>%
    select(token_idx, attended_idx, norm_scores) %>%
    collect()

  n <- nrow(nodes)
  stopifnot(all(nodes$token_idx < n)) # token_idx is 0..n-1

  # 1-based node ids for igraph
  from <- rep.int(as.integer(nodes$token_idx) + 1L, lengths(nodes$attended_idx))
  to <- as.integer(unlist(nodes$attended_idx, use.names = FALSE)) + 1L
  w <- unlist(nodes$norm_scores, use.names = FALSE)
  rm(nodes)
  gc(verbose = FALSE)

  res <- list()
  res$all <- backbone_stats(from, to, w, n, sprintf("%d experts, all", experts))
  gc(verbose = FALSE)

  # token 0 is node 1; it attends to nothing, so it only appears in `to`.
  # Remaining nodes are renumbered 1..n-1.
  stopifnot(all(from != 1L))
  drop <- to == 1L
  from <- from[!drop] - 1L
  to <- to[!drop] - 1L
  w <- w[!drop]
  rm(drop)
  gc(verbose = FALSE)
  res$no_token0 <- backbone_stats(from, to, w, n - 1L, sprintf("%d experts, no token 0", experts))

  for (variant in names(res)) {
    plot_distance_distribution(res[[variant]]$distr, res[[variant]]$stats$mean_distance, experts, variant)
    plot_edge_length_distribution(res[[variant]]$elen, res[[variant]]$stats$median_edge_length, experts, variant)
  }
  geo_fits <- do.call(rbind, lapply(names(res), function(v) {
    plot_edge_length_pmf(res[[v]]$elen_pmf, experts, v)
  }))
  list(
    stats = do.call(rbind, lapply(names(res), function(v) {
      data.frame(experts_kept = experts, variant = v, res[[v]]$stats)
    })),
    distr = do.call(rbind, lapply(names(res), function(v) {
      d <- res[[v]]$distr
      data.frame(experts_kept = experts, variant = v, d, frac_pairs = d$n_pairs / sum(d$n_pairs))
    })),
    elen = do.call(rbind, lapply(names(res), function(v) {
      e <- res[[v]]$elen
      data.frame(experts_kept = experts, variant = v, e, frac_edges = e$n_edges / sum(e$n_edges))
    })),
    elen_pmf = do.call(rbind, lapply(names(res), function(v) {
      e <- res[[v]]$elen_pmf
      data.frame(experts_kept = experts, variant = v, e, p = e$n_edges / sum(e$n_edges))
    })),
    geo_fits = geo_fits
  )
}

# ---------------------------------------------------------------------------
# run over all models
# ---------------------------------------------------------------------------

model_dirs <- list.dirs(DATA_DIR, recursive = FALSE)
model_dirs <- model_dirs[grepl("^rj_c4prob_[0-9]+$", basename(model_dirs))]
experts <- as.integer(sub("^rj_c4prob_", "", basename(model_dirs)))
if (dir.exists(UNPRUNED_DIR)) {
  model_dirs <- c(model_dirs, UNPRUNED_DIR)
  experts <- c(experts, 128L)
}
ord <- order(experts)
model_dirs <- model_dirs[ord]
experts <- experts[ord]

results <- vector("list", length(model_dirs))
for (i in seq_along(model_dirs)) {
  results[[i]] <- analyze_model(model_dirs[i], experts[i])
  gc(verbose = FALSE)
}
distributions <- do.call(rbind, lapply(results, `[[`, "distr"))
edge_lengths <- do.call(rbind, lapply(results, `[[`, "elen"))
edge_length_pmf <- do.call(rbind, lapply(results, `[[`, "elen_pmf"))
geo_fits <- do.call(rbind, lapply(results, `[[`, "geo_fits"))
results <- do.call(rbind, lapply(results, `[[`, "stats"))
results$alpha <- ALPHA
results$context_limit <- CONTEXT_LIMIT

# one row per (model, variant)
csv_path <- file.path(OUT_DIR, "prunings_disparity.csv")
write.csv(results, csv_path, row.names = FALSE)
cat("saved", csv_path, "\n")

# one row per (model, variant, distance)
distr_csv <- file.path(OUT_DIR, "distance_distributions.csv")
write.csv(distributions, distr_csv, row.names = FALSE)
cat("saved", distr_csv, "\n")

# one row per (model, variant, length bin); bin_hi is inclusive
elen_csv <- file.path(OUT_DIR, "edge_length_distributions.csv")
write.csv(edge_lengths, elen_csv, row.names = FALSE)
cat("saved", elen_csv, "\n")

# exact lengths (only those with at least one edge) and the geometric / power-law fits
pmf_csv <- file.path(OUT_DIR, "edge_length_pmf.csv")
write.csv(edge_length_pmf, pmf_csv, row.names = FALSE)
geo_csv <- file.path(OUT_DIR, "edge_length_fits.csv")
write.csv(geo_fits, geo_csv, row.names = FALSE)
cat("saved", pmf_csv, "and", geo_csv, "\n")

# file name suffix per variant: "" for the whole graph, "_no_token0" otherwise
variant_suffix <- function(variant) if (variant == "all") "" else paste0("_", variant)

# metrics compared across models: column in prunings_disparity.csv, axis label,
# file name stem and the symbol used in the fit formula
METRICS <- list(
  distance = list(col = "mean_distance", label = "mean shortest-path distance", symbol = "d"),
  clustering = list(col = "mean_clustering", label = "mean local clustering coefficient", symbol = "C")
)

# metric vs experts kept, one plot per variant
plot_metric_vs_experts <- function(results, metric, variant) {
  m <- METRICS[[metric]]
  res <- results[results$variant == variant, ]
  png_path <- file.path(OUT_DIR, sprintf("prunings_mean_%s%s.png", metric, variant_suffix(variant)))
  png(png_path, width = 1600, height = 1100, res = 200)
  plot(
    res$experts_kept, res[[m$col]],
    type = "b", pch = 19, xaxt = "n", las = 1,
    xlab = "experts kept (of 128)", ylab = m$label,
    main = sprintf("Disparity backbone (alpha = %g), first %d tokens, %s", ALPHA, CONTEXT_LIMIT, VARIANTS[[variant]])
  )
  axis(1, at = res$experts_kept)
  grid()
  dev.off()
  cat("saved", png_path, "\n")
}

for (metric in names(METRICS)) {
  for (variant in names(VARIANTS)) {
    plot_metric_vs_experts(results, metric, variant)
  }
}

# ---------------------------------------------------------------------------
# perplexity vs metric, log-log with an affine fit:
#   log(perplexity) = a + b * log(metric), i.e. ppl = e^a * metric^b
# Reads both CSVs from disk, so it can be rerun without the graph analysis.
# ---------------------------------------------------------------------------

plot_ppl_vs_metric <- function(stats_csv, ppl_csv, out_dir, metric, variant = "all") {
  m <- METRICS[[metric]]
  stats <- read.csv(stats_csv)
  if (!"variant" %in% names(stats)) stats$variant <- "all" # CSVs from before the variants
  stats <- stats[stats$variant == variant, ]
  stopifnot(nrow(stats) > 0, m$col %in% names(stats))
  ppl <- read.csv(ppl_csv)
  both <- merge(
    stats[, c("experts_kept", m$col)],
    ppl[, c("experts_kept", "perplexity")],
    by = "experts_kept"
  )
  names(both)[names(both) == m$col] <- "x"
  unmatched <- setdiff(union(stats$experts_kept, ppl$experts_kept), both$experts_kept)
  if (length(unmatched) > 0) {
    warning("[", metric, ", ", variant, "] no match in both CSVs for experts_kept = ",
            paste(unmatched, collapse = ", "))
  }
  bad <- !is.finite(both$x) | both$x <= 0
  if (any(bad)) {
    warning("[", metric, ", ", variant, "] dropping non-positive values for log scale at experts_kept = ",
            paste(both$experts_kept[bad], collapse = ", "))
    both <- both[!bad, ]
  }

  fit <- lm(log(perplexity) ~ log(x), data = both)
  a <- unname(coef(fit)[1])
  b <- unname(coef(fit)[2])
  r2 <- summary(fit)$r.squared
  cat(sprintf(
    "[%s, %s] fit: log(ppl) = %.4f + %.4f * log(%s), R^2 = %.4f, n = %d\n",
    metric, variant, a, b, m$col, r2, nrow(both)
  ))

  suffix <- variant_suffix(variant)
  out <- both
  names(out)[names(out) == "x"] <- m$col
  out$fitted_perplexity <- exp(fitted(fit))
  data_csv <- file.path(out_dir, sprintf("ppl_vs_%s%s.csv", metric, suffix))
  write.csv(out, data_csv, row.names = FALSE)
  fit_csv <- file.path(out_dir, sprintf("ppl_vs_%s_fit%s.csv", metric, suffix))
  write.csv(
    data.frame(metric = m$col, variant = variant, intercept = a, slope = b, r_squared = r2,
               n = nrow(both), alpha = ALPHA),
    fit_csv, row.names = FALSE
  )
  cat("saved", data_csv, "and", fit_csv, "\n")

  png_path <- file.path(out_dir, sprintf("ppl_vs_%s%s.png", metric, suffix))
  png(png_path, width = 1600, height = 1200, res = 200)
  plot(
    both$x, both$perplexity,
    log = "xy", pch = 19,
    xlab = sprintf("%s (log)", m$label), ylab = "C4 perplexity (log)",
    main = sprintf("Perplexity vs backbone %s\n(alpha = %g, %s)", m$label, ALPHA, VARIANTS[[variant]])
  )
  xs <- exp(seq(log(min(both$x)), log(max(both$x)), length.out = 200))
  lines(xs, exp(predict(fit, newdata = data.frame(x = xs))), col = "firebrick", lwd = 2)
  text(both$x, both$perplexity, labels = both$experts_kept, pos = 4, cex = 0.7, xpd = NA)
  legend(
    if (b >= 0) "topleft" else "topright",
    bty = "n", col = c("black", "firebrick"), pch = c(19, NA), lty = c(NA, 1), lwd = c(NA, 2),
    legend = c(
      "model (label: experts kept)",
      sprintf("log ppl = %.3f %s %.3f log %s  (R² = %.3f)", a, if (b >= 0) "+" else "-", abs(b), m$symbol, r2)
    )
  )
  grid(equilogs = FALSE)
  dev.off()
  cat("saved", png_path, "\n")
}

for (metric in names(METRICS)) {
  for (variant in names(VARIANTS)) {
    plot_ppl_vs_metric(csv_path, PPL_CSV, OUT_DIR, metric, variant)
  }
}
