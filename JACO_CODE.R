# Settings
cartella <- "/Volumes/Hard Disk/PROGETTO  NCSC"   # folder with the Parquet files on the external disk
soglia_grafo <- 0.01                              # 1% threshold for the "Soglia" filter
righe_per_blocco <- 250L                          # how many source rows to read at a time
LIMITE <- 32768L                                  # use only the first 32768 tokens of each text
SEME <- 2026L                                     # NEW: seed of the "Casuale" filter

# Experiment table: one row per filter configuration.
filtri <- data.frame(
  metodo = c("Baseline", "Soglia", "Top-K", "Top-K", "Top-K",
             "Top-P", "Top-P", "Disparity out", "Grado minimo",
             "Casuale", "Casuale"),                         # NEW
  parametro = c(NA, soglia_grafo, 10, 20, 30, 0.50, 0.80, 0.05, 2,
                0.20, 0.50)                                 # NEW: fraction of edges kept
)


# Reading the Parquet files
# Finds the file starting from the short name (e.g. "att_en_1") and reads it.
leggi_file <- function(nome) {
  candidati <- file.path(cartella, paste0(nome, c("", ".parquet", "(1)", "(1).parquet")))
  presenti <- candidati[file.exists(candidati)]
  if (!length(presenti)) stop("File mancante: ", nome)
  if (length(presenti) > 1L)
    warning("Più copie di ", nome, ": uso ", basename(presenti[1L]))
  arrow::read_parquet(presenti[1L])
}


# Nodes: one row per position in the text
# Only the first LIMITE tokens are kept.
estrai_nodi <- function(token_df) {
  stopifnot(nrow(token_df) == 1L)
  ids <- token_df$input_ids[[1L]]
  txt <- token_df$tokens[[1L]]
  n <- min(length(ids), LIMITE)
  data.frame(
    token_idx  = seq_len(n) - 1L,              # positions 0, 1, 2, ...
    token_text = as.character(txt[seq_len(n)]),
    token_id   = as.integer(ids[seq_len(n)])
  )
}


# Block reader for the attention parts
# Reads the parts in blocks of 250 sources and, for each block, calls `visita`.
blocchi_attenzione <- function(parti, nodi, visita) {
  prossima <- 0L                               # next expected position
  for (att in parti) {
    if (!nrow(att)) next
    for (inizio in seq.int(1L, nrow(att), by = righe_per_blocco)) {
      righe <- seq.int(inizio, min(inizio + righe_per_blocco - 1L, nrow(att)))
      # discard the sources beyond the limit
      righe <- righe[as.integer(att$token_idx[righe]) < LIMITE]
      if (!length(righe)) next
      
      posizioni  <- as.integer(att$token_idx[righe])
      liste_dest <- att$attended_idx[righe]    # for each source: its destinations
      liste_pesi <- att$scores[righe]          # for each source: the matching weights
      quanti     <- lengths(liste_dest)        # how many destinations each source has
      
      # Checks: if one fails, the script stops and says why.
      stopifnot(
        identical(posizioni, prossima + seq_along(righe) - 1L),
        all(posizioni < nrow(nodi)),
        identical(as.integer(att$token_id[righe]), nodi$token_id[posizioni + 1L]),
        identical(quanti, lengths(liste_pesi))
      )
      prossima <- prossima + length(righe)
      
      # Turns the lists into three aligned vectors: from, to, weight.
      from      <- rep(posizioni, quanti)
      to        <- as.integer(unlist(liste_dest, use.names = FALSE))
      score_raw <- as.numeric(unlist(liste_pesi, use.names = FALSE))
      stopifnot(all(to >= 0L & to < from),
                all(is.finite(score_raw) & score_raw > 0))
      
      visita(from, to, score_raw)
    }
  }
  stopifnot(prossima == nrow(nodi))
}


# Incremental weak components
# Updates the component label of every node when new edges arrive.
aggiorna_componenti <- function(componenti, from, to) {
  a <- componenti[from]
  b <- componenti[to]
  diversi <- a != b                            # edges that join different groups
  if (!any(diversi)) return(componenti)
  
  g <- igraph::make_empty_graph(n = length(componenti), directed = FALSE)
  g <- igraph::add_edges(g, as.vector(rbind(a[diversi], b[diversi])))
  gruppi <- igraph::components(g)$membership
  rappresentanti <- match(gruppi, gruppi)      # first node of each group as label
  rappresentanti[componenti]
}


# Choosing the outgoing edges for a source
# pesi: raw weights of the outgoing edges; quote: normalized weights (they sum to 1).
# Returns the local indices of the edges to keep.
scegli_archi <- function(pesi, quote, metodo, parametro) {
  k <- length(pesi)
  switch(metodo,
         # Soglia: keeps the edges with share >= parametro
         "Soglia" = which(quote >= parametro),
         # Top-K: keeps the K heaviest edges
         "Top-K" = head(order(pesi, decreasing = TRUE), parametro),
         # Top-P: keeps the heaviest edges until they cover the mass P
         "Top-P" = {
           ordine <- order(pesi, decreasing = TRUE)
           cumulata <- cumsum(quote[ordine])
           ultimo <- match(TRUE, cumulata >= parametro, nomatch = k)
           ordine[seq_len(ultimo)]
         },
         # Disparity filter (outgoing): keeps the edges that, under the null model
         # of random allocation, have probability < alpha
         "Disparity out" = {
           if (k == 1L) 1L else which((1 - quote)^(k - 1L) < parametro)
         },
         # NEW: null reference. Keeps a random fraction of the edges
         # (at least one). sample.int is explicit: sample(x, 1) with a single
         # number x would sample from 1:x, as in the bug of lab 2.
         "Casuale" = sample.int(k, max(1L, round(parametro * k))),
         stop("Metodo sconosciuto: ", metodo)
  )
}


# Full analysis of one language
analizza_lingua <- function(parti, token_df, lingua) {
  set.seed(SEME)                               # NEW: reproducibility of the "Casuale" filter
  nodi <- estrai_nodi(token_df)
  message(lingua, " | token usati: ", nrow(nodi), " su ",
          length(token_df$input_ids[[1L]]))
  n <- nrow(nodi)
  nodi_baseline <- nodi$token_idx != 0L        # all nodes except the sink (position 0)
  configurazioni <- nrow(filtri)
  
  # Accumulators, one column per configuration
  grado <- matrix(0L, nrow = n, ncol = configurazioni)
  componenti <- rep(list(seq_len(n)), configurazioni)
  archi <- numeric(configurazioni)
  massa <- numeric(configurazioni)
  # Sink diagnostics
  peso_ricevuto <- numeric(n)
  archi_ricevuti <- integer(n)
  sorgenti_con_archi <- 0L
  blocchi_grafo <- list()
  
  righe_baseline <- which(filtri$metodo == "Baseline")
  righe_grado <- which(filtri$metodo == "Grado minimo")
  righe_filtri <- which(!(filtri$metodo %in% c("Baseline", "Grado minimo")))
  riga_grafo <- which(filtri$metodo == "Soglia")
  
  # Updates the statistics of configuration i with the edges of a block
  conta_blocco <- function(i, from, to, score_raw) {
    if (!length(from)) return(invisible(NULL))
    archi[i] <<- archi[i] + length(from)
    massa[i] <<- massa[i] + sum(score_raw)
    grado[, i] <<- grado[, i] +
      tabulate(from + 1L, nbins = n) + tabulate(to + 1L, nbins = n)
    componenti[[i]] <<- aggiorna_componenti(componenti[[i]], from + 1L, to + 1L)
  }
  
  # First pass: sink diagnostics, baseline, shares, filters
  message(lingua, " | controllo dati e confronto dei filtri")
  blocchi_attenzione(parti, nodi, function(from, to, score_raw) {
    # Sink diagnostics, before removing it
    archi_ricevuti <<- archi_ricevuti + tabulate(to + 1L, nbins = n)
    sorgenti_con_archi <<- sorgenti_con_archi + length(unique(from))
    if (!length(from)) return(invisible(NULL))
    
    somme <- rowsum(matrix(score_raw, ncol = 1L), to + 1L)
    pos <- as.integer(rownames(somme))
    peso_ricevuto[pos] <<- peso_ricevuto[pos] + somme[, 1L]
    
    # Removes the edges touching the sink (position 0)
    validi <- from != 0L & to != 0L
    from <- from[validi]
    to <- to[validi]
    score_raw <- score_raw[validi]
    conta_blocco(righe_baseline, from, to, score_raw)
    if (!length(from)) return(invisible(NULL))
    
    # Share of each edge: weight / sum of the outgoing weights of the same source
    per_sorgente <- split(seq_along(from), from)
    quote <- numeric(length(score_raw))
    for (indici in per_sorgente) {
      quote[indici] <- score_raw[indici] / sum(score_raw[indici])
    }
    
    # Applies every filter to the same baseline
    for (i in righe_filtri) {
      selezioni <- lapply(per_sorgente, function(indici) {
        indici[scegli_archi(score_raw[indici], quote[indici],
                            filtri$metodo[i], filtri$parametro[i])]
      })
      tieni <- as.integer(unlist(selezioni, use.names = FALSE))
      conta_blocco(i, from[tieni], to[tieni], score_raw[tieni])
      
      # Only for Soglia do we save the edges to build the final graph
      if (i == riga_grafo && length(tieni)) {
        blocchi_grafo[[length(blocchi_grafo) + 1L]] <<- data.frame(
          from = from[tieni], to = to[tieni],
          weight = quote[tieni], score_raw = score_raw[tieni]
        )
      }
    }
  })
  
  # Second pass: minimum degree
  # The minimum degree depends on the degrees computed over the whole baseline,
  # so a second pass over the blocks is needed.
  presenti_grado <- nodi_baseline & grado[, righe_baseline] >= filtri$parametro[righe_grado]
  message(lingua, " | filtro per grado minimo")
  blocchi_attenzione(parti, nodi, function(from, to, score_raw) {
    tieni <- presenti_grado[from + 1L] & presenti_grado[to + 1L]
    conta_blocco(righe_grado, from[tieni], to[tieni], score_raw[tieni])
  })
  
  if (massa[righe_baseline] <= 0) stop("Baseline senza peso per ", lingua)
  
  # Candidate sinks: ranking before pruning
  sinks <- data.frame(
    attended_idx = nodi$token_idx,
    token_text = nodi$token_text,
    token_id = nodi$token_id,
    quanti_lo_guardano = archi_ricevuti,
    perc_copertura = 100 * archi_ricevuti / sorgenti_con_archi,
    peso_totale = peso_ricevuto,
    peso_medio = ifelse(archi_ricevuti > 0, peso_ricevuto / archi_ricevuti, NA_real_),
    peso_esportato_pct = 100 * peso_ricevuto / sum(peso_ricevuto)
  )
  sinks <- sinks[order(-sinks$peso_totale), ]
  cat("\n", lingua, " | top 15 per peso ricevuto prima del pruning\n", sep = "")
  print(head(sinks, 15L), row.names = FALSE)
  cat("\n", lingua, " | distribuzione di candidate_mass\n", sep = "")
  print(summary(unlist(lapply(parti, function(att) {
    att$candidate_mass[att$token_idx < LIMITE]
  }))))
  
  # Comparison of the configurations
  confronto <- do.call(rbind, lapply(seq_len(configurazioni), function(i) {
    presenti <- if (i == righe_grado) presenti_grado else nodi_baseline
    n_presenti <- sum(presenti)
    isolati <- sum(presenti & grado[, i] == 0L)
    dimensioni <- tabulate(componenti[[i]][presenti], nbins = n)
    data.frame(
      lingua = lingua,
      metodo = filtri$metodo[i],
      parametro = filtri$parametro[i],
      nodi = n_presenti,
      archi = archi[i],
      archi_rimossi_pct = 100 * (1 - archi[i] / archi[righe_baseline]),
      peso_mantenuto_pct = 100 * massa[i] / massa[righe_baseline],
      grado_uscente_medio = if (n_presenti > 0L) archi[i] / n_presenti else NA_real_,
      grado_totale_medio = if (n_presenti > 0L) 2 * archi[i] / n_presenti else NA_real_,
      isolati = isolati,
      isolati_pct = if (n_presenti > 0L) 100 * isolati / n_presenti else NA_real_,
      gigante_pct_nodi_baseline = 100 * max(dimensioni) / sum(nodi_baseline)
    )
  }))
  
  # Threshold graph and ranking of the hubs
  nodi_grafo <- nodi[nodi_baseline, ]
  archi_grafo <- if (length(blocchi_grafo)) do.call(rbind, blocchi_grafo) else {
    data.frame(from = integer(), to = integer(), weight = numeric(), score_raw = numeric())
  }
  g <- igraph::graph_from_data_frame(archi_grafo, directed = TRUE, vertices = nodi_grafo)
  
  hub <- data.frame(
    token_idx = igraph::vertex_attr(g, "name"),
    token_text = igraph::vertex_attr(g, "token_text"),
    in_degree = igraph::degree(g, mode = "in"),
    in_strength = igraph::strength(g, mode = "in", weights = archi_grafo$weight),
    in_strength_raw = igraph::strength(g, mode = "in", weights = archi_grafo$score_raw),
    row.names = NULL
  )
  hub <- hub[order(-hub$in_strength), ]
  cat("\n", lingua, " | top 10 hub del grafo con soglia dell'1%\n", sep = "")
  print(head(hub, 10L), row.names = FALSE)
  
  # Comparison of the rankings on the threshold graph (NEW, lab 2)
  # In-strength (the one above), PageRank and HITS authority.
  ranking <- NULL
  if (igraph::ecount(g) > 0L) {
    w <- igraph::E(g)$weight
    ranking <- data.frame(
      token_idx = as.integer(igraph::vertex_attr(g, "name")),
      token_text = igraph::vertex_attr(g, "token_text"),
      in_strength = igraph::strength(g, mode = "in", weights = w),
      pagerank = igraph::page_rank(g, weights = w)$vector,
      hits_autorita = igraph::hits_scores(g, weights = w)$authority,
      row.names = NULL
    )
    colonne <- c("in_strength", "pagerank", "hits_autorita")
    cat("\n", lingua, " | accordo tra ranking (Spearman)\n", sep = "")
    print(round(cor(ranking[, colonne], method = "spearman"), 3))
    
    # DAG diagnostics: how much the in-strength follows the token position
    cat(lingua, " | Spearman tra forza entrante e posizione:",
        round(cor(ranking$in_strength, ranking$token_idx, method = "spearman"), 3), "\n")
    
    top10 <- function(x) head(order(-x), 10L)
    cat(lingua, " | token in comune nella top 10\n", sep = "")
    print(c(in_strength_pagerank = length(intersect(top10(ranking$in_strength), top10(ranking$pagerank))),
            in_strength_hits = length(intersect(top10(ranking$in_strength), top10(ranking$hits_autorita))),
            pagerank_hits = length(intersect(top10(ranking$pagerank), top10(ranking$hits_autorita)))))
    
    cat(lingua, " | top 10 per PageRank\n", sep = "")
    print(head(ranking[order(-ranking$pagerank), c("token_idx", "token_text", "pagerank")], 10L),
          row.names = FALSE)
  }
  
  list(confronto = confronto, sinks = sinks, nodi = nodi_grafo,
       archi = archi_grafo, grafo = g, hub = hub, ranking = ranking)
}


# Entry point: loads and analyzes the two languages
esegui_progetto <- function() {
  pacchetti <- c("arrow", "igraph")
  mancanti <- pacchetti[!vapply(pacchetti, requireNamespace, logical(1), quietly = TRUE)]
  if (length(mancanti)) install.packages(mancanti, repos = "https://cloud.r-project.org")
  stopifnot(dir.exists(cartella))
  
  en <- analizza_lingua(
    lapply(paste0("att_en_", 1:2), leggi_file), leggi_file("tokens_en"), "EN"
  )
  it <- analizza_lingua(
    lapply(paste0("att_it_", 1:3), leggi_file), leggi_file("tokens_it"), "IT"
  )
  list(en = en, it = it)
}


# Execution and export
risultati <- esegui_progetto()

sinks_en <- risultati$en$sinks
sinks_it <- risultati$it$sinks
nodes_en <- risultati$en$nodi
nodes_it <- risultati$it$nodi
edges_en <- risultati$en$archi
edges_it <- risultati$it$archi
g_en <- risultati$en$grafo
g_it <- risultati$it$grafo
top_hubs_en <- risultati$en$hub
top_hubs_it <- risultati$it$hub

confronto <- rbind(risultati$en$confronto, risultati$it$confronto)
print(confronto, digits = 4, row.names = FALSE)

# Name with _32k_lab, so it does not overwrite the CSVs of ncsc_32k.R
file_out <- file.path(cartella, "confronto_filtraggi_32k_lab.csv")
write.csv(confronto, file_out, row.names = FALSE)
message("Tabella salvata in: ", file_out)

# NEW: token ranking per language
rk <- Filter(Negate(is.null), list(
  if (!is.null(risultati$en$ranking)) data.frame(lingua = "EN", risultati$en$ranking),
  if (!is.null(risultati$it$ranking)) data.frame(lingua = "IT", risultati$it$ranking)
))
if (length(rk)) {
  ranking_tot <- do.call(rbind, rk)
  file_rk <- file.path(cartella, "ranking_32k_lab.csv")
  write.csv(ranking_tot, file_rk, row.names = FALSE)
  message("Ranking salvato in: ", file_rk)
}

if (interactive()) View(confronto)


# ============================================================
# PLOT SECTION: efficiency of the filters, EN and IT
# Reads confronto_filtraggi_32k_lab.csv (written above) and saves a PNG.
# It can also run on its own, after the CSV exists.
# ============================================================
conf <- read.csv(file.path(cartella, "confronto_filtraggi_32k_lab.csv"))

# Edges kept (%) = 100 - edges removed (%)
conf$archi_tenuti_pct <- 100 - conf$archi_rimossi_pct

# One color and one shape per method (Okabe-Ito palette, distinguishable also with red-green colour deficiency)
metodi <- c("Baseline", "Soglia", "Top-K", "Top-P", "Disparity out", "Grado minimo", "Casuale")
colori <- c("black", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "grey55")
forme  <- c(15, 16, 17, 18, 25, 3, 1)
names(colori) <- names(forme) <- metodi

# Label: as.character formats each value on its own (10 stays "10", 0.01 stays "0.01")
conf$etichetta <- ifelse(is.na(conf$parametro), "", as.character(conf$parametro))

# Same limits on both axes, so the diagonal stays a straight line
lim <- c(0.5, 120)
tacche <- c(0.5, 1, 2, 5, 10, 20, 50, 100)

png(file.path(cartella, "confronto_filtri_EN_IT.png"),
    width = 7.2, height = 3.9, units = "in", res = 400)
layout(matrix(c(1, 2, 3, 3), nrow = 2, byrow = TRUE), heights = c(4, 1))

for (lg in c("EN", "IT")) {
  d <- conf[conf$lingua == lg, ]
  par(mar = c(4, 4, 2.2, 0.8), cex.axis = 0.85)
  plot(d$archi_tenuti_pct, d$peso_mantenuto_pct, log = "xy",
       xlim = lim, ylim = lim, type = "n", axes = FALSE,
       xlab = "Archi mantenuti (%)", ylab = "Attenzione mantenuta (%)",
       main = paste0(lg, ": sopra la diagonale = meglio del caso"),
       cex.main = 0.85)
  axis(1, at = tacche, labels = as.character(tacche))
  axis(2, at = tacche, labels = as.character(tacche))
  box()
  abline(0, 1, lty = 2, col = "grey40")   # diagonal = random chance
  
  # Minimum degree coincides with the baseline: the larger symbol makes it visible
  points(d$archi_tenuti_pct, d$peso_mantenuto_pct,
         pch = forme[d$metodo], col = colori[d$metodo],
         cex = ifelse(d$metodo == "Grado minimo", 1.6, 1.1))
  
  # Labels: position chosen to avoid overlaps
  for (i in seq_len(nrow(d))) {
    if (d$etichetta[i] == "") next
    p <- 4                                                        # default: right
    if (d$metodo[i] == "Grado minimo") p <- 2                     # left
    if (d$metodo[i] == "Soglia") p <- 3                           # above
    if (d$metodo[i] == "Top-P" && d$parametro[i] == 0.5) p <- 1   # below
    if (d$metodo[i] == "Top-K" && d$parametro[i] == 20) p <- 3    # above: in IT the Top-P diamond covers "20"
    text(d$archi_tenuti_pct[i], d$peso_mantenuto_pct[i], labels = d$etichetta[i],
         pos = p, cex = 0.7, col = colori[d$metodo[i]], offset = 0.4)
  }
}

# Legend in its own box below the panels: it does not cover data
par(mar = c(0, 0, 0, 0))
plot.new()
legend("center", legend = metodi, pch = forme, col = colori,
       ncol = 4, bty = "n", cex = 0.85, pt.cex = 1.1)
dev.off()
message("Grafico salvato in: ", file.path(cartella, "confronto_filtri_EN_IT.png"))