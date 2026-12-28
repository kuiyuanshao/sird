source("../../../../R/tuning_analysis.R")

mixgb_final <- c(gamma = 0.334, min_child_weight = 3, eta = 0.093, subsample = 0.725, max_depth = 2,
                 colsample_bytree = 0.625)

record_selection(
  "mixgb",
  cat_params  = c("min_child_weight", "max_depth"),
  cont_params = c("gamma", "eta", "subsample", "colsample_bytree"),
  final = mixgb_final,
  fixed = c(nrounds = 133),
  note  = c(nrounds = "median of 20 mixgb_cv() runs, see tuning_mixgb.R",
            max_depth = "rounded")
)
