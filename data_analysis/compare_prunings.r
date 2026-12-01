library(arrow)
library(dplyr)
library(igraph)

# Compares attention graphs of pruned models: data/rj_{experts kept}/attention.
# For each model: disparity-filter backbone, then mean shortest-path distance.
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

backbone_stats <- function(from, to, w, n, label) {
  n_edges <- length(w)
  keep <- disparity_keep(from, to, w, n, ALPHA)
  n_kept <- sum(keep)
  cat(sprintf(
    "[%s] %d nodes, kept %d / %d edges (%.3f%%)\n",
    label, n, n_kept, n_edges, 100 * n_kept / n_edges
  ))

  g <- make_graph(rbind(from[keep], to[keep]), n = n, directed = FALSE)
  rm(keep)
  comps <- components(g)
  md <- mean_distance(g, weights = NA, unconnected = TRUE, details = TRUE)
  cat(sprintf("[%s] mean distance %.4f, %d components\n", label, md$res, comps$no))

  data.frame(
    n_nodes = n,
    n_edges = n_edges,
    n_edges_kept = n_kept,
    frac_edges_kept = n_kept / n_edges,
    n_components = comps$no,
    largest_component_frac = max(comps$csize) / n,
    unconnected_pairs = md$unconnected,
    mean_distance = md$res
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

  res_all <- backbone_stats(from, to, w, n, sprintf("%d experts, all", experts))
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
  res_no0 <- backbone_stats(from, to, w, n - 1L, sprintf("%d experts, no token 0", experts))

  rbind(
    data.frame(experts_kept = experts, variant = "all", res_all),
    data.frame(experts_kept = experts, variant = "no_token0", res_no0)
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
results <- do.call(rbind, results)
results$alpha <- ALPHA
results$context_limit <- CONTEXT_LIMIT

# one row per (model, variant)
csv_path <- file.path(OUT_DIR, "prunings_disparity.csv")
write.csv(results, csv_path, row.names = FALSE)
cat("saved", csv_path, "\n")

# file name suffix per variant: "" for the whole graph, "_no_token0" otherwise
variant_suffix <- function(variant) if (variant == "all") "" else paste0("_", variant)

for (variant in names(VARIANTS)) {
  res <- results[results$variant == variant, ]
  png_path <- file.path(OUT_DIR, sprintf("prunings_mean_distance%s.png", variant_suffix(variant)))
  png(png_path, width = 1600, height = 1100, res = 200)
  plot(
    res$experts_kept, res$mean_distance,
    type = "b", pch = 19, xaxt = "n",
    xlab = "experts kept (of 128)", ylab = "mean shortest-path distance",
    main = sprintf("Disparity backbone (alpha = %g), first %d tokens, %s", ALPHA, CONTEXT_LIMIT, VARIANTS[[variant]])
  )
  axis(1, at = res$experts_kept)
  grid()
  dev.off()
  cat("saved", png_path, "\n")
}

# ---------------------------------------------------------------------------
# perplexity vs mean shortest-path distance, log-log with an affine fit:
#   log(perplexity) = a + b * log(mean_distance), i.e. ppl = e^a * d^b
# Reads both CSVs from disk, so it can be rerun without the graph analysis.
# ---------------------------------------------------------------------------

plot_ppl_vs_distance <- function(dist_csv, ppl_csv, out_dir, variant = "all") {
  dist <- read.csv(dist_csv)
  if (!"variant" %in% names(dist)) dist$variant <- "all" # CSVs from before the variants
  dist <- dist[dist$variant == variant, ]
  stopifnot(nrow(dist) > 0)
  ppl <- read.csv(ppl_csv)
  both <- merge(
    dist[, c("experts_kept", "mean_distance")],
    ppl[, c("experts_kept", "perplexity")],
    by = "experts_kept"
  )
  unmatched <- setdiff(union(dist$experts_kept, ppl$experts_kept), both$experts_kept)
  if (length(unmatched) > 0) {
    warning("[", variant, "] no match in both CSVs for experts_kept = ", paste(unmatched, collapse = ", "))
  }

  fit <- lm(log(perplexity) ~ log(mean_distance), data = both)
  a <- unname(coef(fit)[1])
  b <- unname(coef(fit)[2])
  r2 <- summary(fit)$r.squared
  cat(sprintf(
    "[%s] fit: log(ppl) = %.4f + %.4f * log(mean distance), R^2 = %.4f, n = %d\n",
    variant, a, b, r2, nrow(both)
  ))

  suffix <- variant_suffix(variant)
  both$fitted_perplexity <- exp(fitted(fit))
  data_csv <- file.path(out_dir, sprintf("ppl_vs_distance%s.csv", suffix))
  write.csv(both, data_csv, row.names = FALSE)
  fit_csv <- file.path(out_dir, sprintf("ppl_vs_distance_fit%s.csv", suffix))
  write.csv(
    data.frame(variant = variant, intercept = a, slope = b, r_squared = r2, n = nrow(both), alpha = ALPHA),
    fit_csv, row.names = FALSE
  )
  cat("saved", data_csv, "and", fit_csv, "\n")

  png_path <- file.path(out_dir, sprintf("ppl_vs_distance%s.png", suffix))
  png(png_path, width = 1600, height = 1200, res = 200)
  plot(
    both$mean_distance, both$perplexity,
    log = "xy", pch = 19,
    xlab = "mean shortest-path distance (log)", ylab = "C4 perplexity (log)",
    main = sprintf("Perplexity vs backbone mean distance (alpha = %g, %s)", ALPHA, VARIANTS[[variant]])
  )
  xs <- exp(seq(log(min(both$mean_distance)), log(max(both$mean_distance)), length.out = 200))
  lines(xs, exp(predict(fit, newdata = data.frame(mean_distance = xs))), col = "firebrick", lwd = 2)
  text(both$mean_distance, both$perplexity, labels = both$experts_kept, pos = 4, cex = 0.7, xpd = NA)
  legend(
    "topleft", bty = "n", col = c("black", "firebrick"), pch = c(19, NA), lty = c(NA, 1), lwd = c(NA, 2),
    legend = c(
      "model (label: experts kept)",
      sprintf("log ppl = %.3f + %.3f log d  (R² = %.3f)", a, b, r2)
    )
  )
  grid(equilogs = FALSE)
  dev.off()
  cat("saved", png_path, "\n")
}

for (variant in names(VARIANTS)) {
  plot_ppl_vs_distance(csv_path, PPL_CSV, OUT_DIR, variant)
}
