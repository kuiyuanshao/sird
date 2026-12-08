z <- qnorm(0.975)

methods_order <- c("CC", "UNVAL", "MICE-PMM", "MICE-RF", "MIXGB",
                   "TABCSDI", "GAIN", "RAKING", "SIRD", "SIRD_LAPLACE")
display_method <- c(CC = "CC", UNVAL = "UNVAL", "MICE-PMM" = "MICE-PMM", "MICE-RF" = "MICE-RF",
                    MIXGB = "MIXGB", TABCSDI = "TabCSDI", GAIN = "GAIN", RAKING = "RAKING",
                     SIRD = "\\textbf{SIRD}", SIRD_LAPLACE = "\\textbf{SIRD-Laplace}")

metric_labels <- c(
  MeanAbsBias          = "Mean $|$Bias$|$ (\\%)",
  Rel_RMSE             = "Rel.\\ RMSE (\\%)",
  Empirical_SE         = "Emp.\\ SE",
  Mean_SE              = "Mean SE",
  SE_ratio             = "SE ratio",
  Nominal_Coverage     = "Nom.\\ Cov.",
  Oracle_Coverage      = "Orc.\\ Cov.\\ (Emp)",
  Oracle_Coverage_Bias = "Orc.\\ Cov.\\ (BC)")
rank_metrics <- c("MeanAbsBias", "Rel_RMSE", "SE_ratio",
                  "Nominal_Coverage", "Oracle_Coverage", "Oracle_Coverage_Bias")
appc_metrics <- c("MeanAbsBias", "Rel_RMSE", "Empirical_SE", "Mean_SE", "SE_ratio",
                  "Nominal_Coverage", "Oracle_Coverage", "Oracle_Coverage_Bias")

coverage_metrics <- c("Nominal_Coverage", "Oracle_Coverage", "Oracle_Coverage_Bias")
ratio_metrics    <- c("SE_ratio")
unshaded_metrics <- c("Empirical_SE", "Mean_SE")
metric_target <- function(m) if (m %in% coverage_metrics) 0.95 else if (m %in% ratio_metrics) 1 else 0
metric_digits <- function(m) if (m %in% c("MeanAbsBias", "Rel_RMSE")) 1 else if (m %in% c("Empirical_SE", "Mean_SE")) 3 else 2

DEFCOLORS <- paste0("\\definecolor{rankone}{RGB}{33,113,181}",
                    "\\definecolor{ranktwo}{RGB}{107,174,214}",
                    "\\definecolor{rankthree}{RGB}{198,219,239}")

finite_or_na <- function(x) { x <- suppressWarnings(as.numeric(x)); x[is.infinite(x)] <- NA_real_; x }
mean_na   <- function(x) { x <- finite_or_na(x); if (!any(!is.na(x))) NA_real_ else mean(x, na.rm = TRUE) }
median_na <- function(x) { x <- finite_or_na(x); if (!any(!is.na(x))) NA_real_ else median(x, na.rm = TRUE) }
FLOOR_PCT <- 0.05
logmean_na <- function(x) { x <- finite_or_na(x); x <- x[!is.na(x)]
  if (!length(x)) NA_real_ else exp(mean(log(pmax(x, FLOOR_PCT)))) }
geom_ratio_na <- function(num, den) {
  r <- finite_or_na(num) / finite_or_na(den)
  r <- r[!is.na(r) & is.finite(r) & r > 0]
  if (!length(r)) NA_real_ else exp(mean(log(r)))
}

normalise_method <- function(x) { y <- toupper(as.character(x))
  y[y == "MICE"] <- "MICE-PMM"; y[y == "RF"] <- "MICE-RF"; y[y == "TAB CSDI"] <- "TABCSDI"; y }
ci_col <- function(cov, bound) paste0(cov, ".", bound)

summarise_wide <- function(coeff, se, ci, vars, truth_map, combo_name, designs_keep,
                           unval_design = "UNVAL", cox = FALSE) {
  design <- as.character(coeff$Design); method <- normalise_method(coeff$Method)
  id <- as.character(coeff$ID)
  keep <- ((design %in% designs_keep) | (method == "UNVAL" & design == unval_design)) &
          method %in% methods_order & method != "VAL"
  out <- list(); k <- 0
  for (cov in vars) {
    est <- finite_or_na(coeff[[cov]])
    lo  <- finite_or_na(ci[[ci_col(cov, "lower")]])
    hi  <- finite_or_na(ci[[ci_col(cov, "upper")]])
    if (cox) {
      est <- ifelse(est > 0, log(est), NA_real_)
      lo  <- ifelse(lo  > 0, log(lo),  NA_real_)
      hi  <- ifelse(hi  > 0, log(hi),  NA_real_)
    }
    dat <- data.frame(Design = design, Method = method, ID = id, Covariate = cov,
                      Estimate = est, ModelSE = finite_or_na(se[[cov]]),
                      Lower = lo, Upper = hi,
                      Truth = truth_map[[cov]], stringsAsFactors = FALSE)[keep, , drop = FALSE]
    if (!nrow(dat)) next
    for (key in unique(paste(dat$Design, dat$Method, sep = "\r"))) {
      dd <- dat[paste(dat$Design, dat$Method, sep = "\r") == key, , drop = FALSE]
      dd <- dd[!is.na(dd$Estimate) & !is.na(dd$Truth), , drop = FALSE]
      if (!nrow(dd)) next
      emp_se <- sd(dd$Estimate, na.rm = TRUE)
      raw_bias <- dd$Estimate - dd$Truth; mean_bias <- mean(raw_bias, na.rm = TRUE)
      okb <- !is.na(dd$ModelSE)
      orc_bc <- mean(dd$Truth[okb] >= (dd$Estimate[okb] - mean_bias) - z * dd$ModelSE[okb] &
                     dd$Truth[okb] <= (dd$Estimate[okb] - mean_bias) + z * dd$ModelSE[okb], na.rm = TRUE)
      k <- k + 1
      out[[k]] <- data.frame(Combo = combo_name, Design = dd$Design[1], Method = dd$Method[1],
        Covariate = cov,
        Mean_Percent_Bias = mean(raw_bias / dd$Truth * 100, na.rm = TRUE),
        Rel_RMSE = sqrt(mean(raw_bias^2, na.rm = TRUE)) / abs(dd$Truth[1]) * 100,
        Empirical_SE = emp_se, Mean_SE = mean(dd$ModelSE, na.rm = TRUE),
        Empirical_SE_ratio = emp_se,
        Nominal_Coverage = mean(dd$Truth >= dd$Lower & dd$Truth <= dd$Upper, na.rm = TRUE),
        Oracle_Coverage = mean(dd$Truth >= dd$Estimate - z * emp_se &
                               dd$Truth <= dd$Estimate + z * emp_se, na.rm = TRUE),
        Oracle_Coverage_Bias = orc_bc, stringsAsFactors = FALSE)
    }
  }
  if (!length(out)) data.frame() else do.call(rbind, out)
}

pool_cells <- function(dd) c(
  MeanAbsBias          = logmean_na(abs(dd$Mean_Percent_Bias)),
  Rel_RMSE             = logmean_na(dd$Rel_RMSE),
  Empirical_SE         = mean_na(dd$Empirical_SE_ratio),
  Mean_SE              = mean_na(dd$Mean_SE),
  SE_ratio             = geom_ratio_na(dd$Mean_SE, dd$Empirical_SE_ratio),
  Nominal_Coverage     = mean_na(dd$Nominal_Coverage),
  Oracle_Coverage      = mean_na(dd$Oracle_Coverage),
  Oracle_Coverage_Bias = mean_na(dd$Oracle_Coverage_Bias))

readable_se_ratio <- function(pc) pc[["SE_ratio"]]
metric_value <- function(pc, metric) pc[[metric]]

format_value <- function(v, m, na_str = "--") if (is.na(v) || !is.finite(v)) na_str else formatC(v, format = "f", digits = metric_digits(m))

rank_classes <- function(values, metric) {
  if (metric %in% unshaded_metrics) return(setNames(rep("", length(values)), names(values)))
  tgt <- metric_target(metric)
  cls <- setNames(rep("", length(values)), names(values))
  digits <- metric_digits(metric)
  shown <- round(values, digits)
  score <- round(abs(shown - tgt), digits)
  score[names(values) %in% c("CC", "UNVAL", "VAL")] <- NA_real_
  best <- head(sort(unique(score[is.finite(score)])), 3L)
  if (!length(best)) return(cls)
  ranks <- c("\\cellcolor{rankone}", "\\cellcolor{ranktwo}", "\\cellcolor{rankthree}")
  for (i in seq_along(values)) {
    r <- match(score[[i]], best)
    if (!is.na(r)) cls[[i]] <- ranks[[r]]
  }
  cls
}

metric_row <- function(vals, metric, lead, na_str = "--") {
  cls <- rank_classes(vals, metric)
  cells <- vapply(names(vals), function(m) paste0(cls[[m]], format_value(vals[[m]], metric, na_str)), character(1))
  paste0(lead, metric_labels[[metric]], " & ", paste(cells, collapse = " & "), " \\\\")
}

table_methods <- function(cells, methods = methods_order) {
  if ("SIRD_LAPLACE" %in% cells$Method) methods else setdiff(methods, "SIRD_LAPLACE")
}

rank_table <- function(cells, groups, label, caption, methods = methods_order) {
  methods <- table_methods(cells, methods)
  disp <- display_method[methods]
  hdr <- paste0(" & ", paste(paste0("\\multicolumn{1}{c}{", disp, "}"), collapse = " & "), " \\\\")
  lines <- c("\\begin{table}[!htbp]\\centering", DEFCOLORS,
             paste0("\\caption{", caption, "}"), paste0("\\label{", label, "}"),
             "\\scriptsize", "\\setlength{\\tabcolsep}{3.5pt}", "\\adjustbox{max width=\\linewidth}{%",
             paste0("\\begin{tabular}{l", paste(rep("r", length(methods)), collapse = ""), "}"),
             "\\toprule", hdr, "\\midrule")
  for (i in seq_along(groups)) {
    g <- groups[[i]]; gc <- cells[cells$Covariate %in% names(g), , drop = FALSE]
    grp <- unname(g[gc$Covariate]); gname <- unique(unname(g))[1]
    if (i > 1) lines <- c(lines, "\\midrule")
    lines <- c(lines, paste0("\\multicolumn{", length(methods) + 1, "}{l}{\\textit{", gname, "}} \\\\[2pt]"))
    for (metric in rank_metrics) {
      vals <- setNames(vapply(methods, function(m) {
        dd <- gc[grp == gname & gc$Method == m, , drop = FALSE]
        if (!nrow(dd)) NA_real_ else metric_value(pool_cells(dd), metric)
      }, numeric(1)), methods)
      lines <- c(lines, metric_row(vals, metric, "\\quad "))
    }
  }
  c(lines, "\\bottomrule", "\\end{tabular}}", "\\end{table}")
}

appc_table <- function(cells, gmap, gorder, designs, design_disp, label, caption) {
  methods <- table_methods(cells)
  disp <- display_method[methods]
  hdr <- paste0("Design & Metric & ", paste(paste0("\\multicolumn{1}{c}{", disp, "}"), collapse = " & "), " \\\\")
  ncol <- length(methods) + 2
  head <- c("\\begin{landscape}", DEFCOLORS, "\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
            paste0("\\begin{longtable}{ll", paste(rep("r", length(methods)), collapse = ""), "}"),
            paste0("\\caption{", caption, "}"), paste0("\\label{", label, "} \\\\"),
            "\\toprule", hdr, "\\midrule \\endfirsthead",
            paste0("\\multicolumn{", ncol, "}{l}{\\footnotesize\\itshape Table~\\ref{", label, "} (continued)} \\\\"),
            "\\toprule", hdr, "\\midrule \\endhead",
            paste0("\\midrule \\multicolumn{", ncol, "}{r}{\\footnotesize\\itshape continued on next page} \\\\"),
            "\\endfoot", "\\bottomrule \\endlastfoot")
  present <- unique(cells$Covariate); body <- character(0)
  for (group in gorder) {
    covs <- intersect(gmap[[group]], present); if (!length(covs)) next
    body <- c(body, paste0("\\multicolumn{", ncol, "}{l}{\\textbf{", group, "}} \\\\"), "\\addlinespace[2pt]")
    for (d in designs) {
      dd <- cells[toupper(cells$Design) == toupper(d) & cells$Covariate %in% covs, , drop = FALSE]
      un <- cells[cells$Method == "UNVAL" & cells$Covariate %in% covs, , drop = FALSE]
      for (mi in seq_along(appc_metrics)) {
        metric <- appc_metrics[mi]
        vals <- setNames(vapply(methods, function(m) {
          src <- if (m == "UNVAL") un else dd[dd$Method == m, , drop = FALSE]
          if (!nrow(src)) NA_real_ else metric_value(pool_cells(src), metric)
        }, numeric(1)), methods)
        lead <- if (mi == 1) paste0("\\quad \\texttt{", design_disp[[d]], "} & ") else " & "
        body <- c(body, metric_row(vals, metric, lead, na_str = ""))
      }
      body <- c(body, "\\addlinespace[2pt]")
    }
  }
  c(head, body, "\\end{longtable}", "\\end{landscape}")
}

write_table <- function(lines, dir, file) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, file.path(dir, file)); cat("  wrote", file.path(dir, file), "\n")
}
