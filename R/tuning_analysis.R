add_pareto_flag <- function(df, acc = "acc_loss", dist = "dist_loss") {
  a <- df[[acc]]; d <- df[[dist]]
  df$is_pareto <- !vapply(seq_along(a), function(i)
    any(a <= a[i] & d <= d[i] & (a < a[i] | d < d[i])), logical(1))
  df
}

read_tuning <- function(results_csv) {
  res <- read.csv(results_csv)
  if (!"acc_loss" %in% names(res)) {
    res$acc_loss  <- res$avg_mse + res$avg_ce
    res$dist_loss <- res$avg_ed
  }
  if (!"trial_number" %in% names(res)) res$trial_number <- res$X
  # Failed and stopped trials are stored with a loss of 1e9.
  res <- res[which(res$acc_loss < 1e8 & res$dist_loss < 1e8), , drop = FALSE]
  add_pareto_flag(res)
}

record_selection <- function(file_prefix, cat_params = c(), cont_params = c(), final = c(),
                             fixed = c(), note = c(), rule = c("front", "top5")) {
  # "top5" is for the survival random forest, whose Pareto front is a single trial.
  rule   <- match.arg(rule)
  params <- c(cat_params, cont_params)
  res    <- read_tuning(paste0(file_prefix, "_tuning_results.csv"))
  stopifnot(all(params %in% names(res)), all(names(final) %in% params),
            all(names(note) %in% c(params, names(fixed))))

  importance <- setNames(rep(NA_real_, length(params)), params)
  importance_file <- paste0(file_prefix, "_tuning_results_importance.csv")
  if (file.exists(importance_file)) {
    saved <- read.csv(importance_file)
    importance[] <- saved$importance[match(params, trimws(saved$parameter))]
    params <- params[order(-importance)]
  }

  scale01 <- function(x) (x - min(x)) / max(max(x) - min(x), 1e-9)
  res <- res[order(scale01(res$acc_loss) + scale01(res$dist_loss)), , drop = FALSE]
  res$top5 <- seq_len(nrow(res)) <= 5
  res$total_combined_loss <- res$acc_loss + res$dist_loss
  chosen <- if (rule == "front") res[res$is_pareto, , drop = FALSE] else res[res$top5, , drop = FALSE]

  value_of <- function(values, p) if (p %in% names(values)) values[[p]] else NA
  listed   <- function(x) paste(signif(sort(x), 4), collapse = "; ")

  selection <- do.call(rbind, lapply(params, function(p) {
    x <- res[[p]]
    groups <- factor(x)
    if (p %in% cont_params) {
      b <- unique(quantile(x, 0:4 / 4))
      groups <- cut(x, b, include.lowest = TRUE,
                    labels = paste(signif(head(b, -1), 3), "to", signif(tail(b, -1), 3)))
    }
    loss  <- tapply(res$total_combined_loss, groups, mean)
    value <- median(chosen[[p]])
    # The median of an even number of trials can fall off the search grid.
    off_grid <- p %in% cat_params && !value %in% x

    data.frame(
      parameter    = p,
      importance   = importance[[p]],
      pareto_front = listed(x[res$is_pareto]),
      top5         = listed(x[res$top5]),
      average_loss = paste0(names(loss), ": ", sprintf("%.3f", loss), " (", table(groups), ")",
                            collapse = "; "),
      start        = NA,
      rule         = paste0(if (rule == "front") "median of the Pareto front" else "median of the top 5",
                            if (off_grid) ", not a searched value"),
      rule_value   = signif(value, 4),
      final        = value_of(final, p),
      note         = as.character(value_of(note, p))
    )
  }))
  if (length(fixed) > 0) {
    selection <- rbind(selection, data.frame(
      parameter = names(fixed), importance = NA, pareto_front = NA, top5 = NA, average_loss = NA,
      start = NA, rule = "fixed", rule_value = NA, final = unname(fixed),
      note = vapply(names(fixed), function(p) as.character(value_of(note, p)), character(1))
    ))
  }
  rownames(selection) <- NULL

  candidates <- res[res$is_pareto | res$top5,
                    c("trial_number", "is_pareto", "top5", "acc_loss", "dist_loss",
                      "total_combined_loss", params)]

  write.csv(candidates, paste0(file_prefix, "_tuning_results_candidates.csv"), row.names = FALSE)
  write.csv(selection, paste0(file_prefix, "_tuning_results_selection.csv"), row.names = FALSE, na = "")

  print(selection[, c("parameter", "importance", "rule", "rule_value", "final", "note")],
        row.names = FALSE)
  invisible(selection)
}
