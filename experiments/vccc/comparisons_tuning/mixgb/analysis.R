source("../../../../R/tuning_analysis.R")

mixgb_final <- c(gamma = 0.167, min_child_weight = 4, eta = 0.072, subsample = 0.687, max_depth = 6,
                 colsample_bytree = 0.552)

record_selection(
  "mixgb",
  cat_params  = c("min_child_weight", "max_depth"),
  cont_params = c("gamma", "eta", "subsample", "colsample_bytree"),
  final = mixgb_final,
  fixed = c(nrounds = 105),
  note  = c(nrounds = "median of 20 mixgb_cv() runs, see tuning_mixgb.R")
)
