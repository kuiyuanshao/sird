source("../../../../R/tuning_analysis.R")

rf_final <- c(ntree = 118, mtry = 23, nodesize = 20, sampsize_ratio = 0.223)

record_selection(
  "rf",
  cont_params = c("ntree", "mtry", "nodesize", "sampsize_ratio"),
  final = rf_final
)
