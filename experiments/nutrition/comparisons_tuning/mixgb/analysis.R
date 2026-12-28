source("../../../../R/tuning_analysis.R")

mixgb_final <- c(gamma = 0.337, min_child_weight = 5, eta = 0.134, subsample = 0.65, max_depth = 4,
                 colsample_bytree = 0.689)

record_selection(
  "mixgb",
  cat_params  = c("min_child_weight", "max_depth"),
  cont_params = c("gamma", "eta", "subsample", "colsample_bytree"),
  final = mixgb_final,
  fixed = c(nrounds = 49),
  note  = c(nrounds = "median of 20 mixgb_cv() runs, see tuning_mixgb.R")
)
