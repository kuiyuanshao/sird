source("../../../../R/tuning_analysis.R")

rf_final <- c(ntree = 10, mtry = 63, nodesize = 8, sampsize_ratio = 0.768)

record_selection(
  "rf",
  cont_params = c("ntree", "mtry", "nodesize", "sampsize_ratio"),
  final = rf_final,
  note  = c(ntree = "reduced to limit computation", mtry = "reduced to limit computation"),
  rule  = "top5"
)
