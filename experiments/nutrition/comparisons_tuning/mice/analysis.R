source("../../../../R/tuning_analysis.R")

rf_final <- c(ntree = 44, mtry = 13, nodesize = 8, sampsize_ratio = 0.759)

record_selection(
  "rf",
  cont_params = c("ntree", "mtry", "nodesize", "sampsize_ratio"),
  final = rf_final
)
