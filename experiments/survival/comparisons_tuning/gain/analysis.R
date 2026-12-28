source("../../../../R/tuning_analysis.R")

record_selection(
  "gain",
  cat_params  = c("batch_size"),
  cont_params = c("lr", "alpha", "beta", "hint_rate"),
  final = c(lr = 0.005, alpha = 200, beta = 30, hint_rate = 0.65, batch_size = 128),
  note  = c(lr = "rounded", alpha = "front mean 202, rounded", beta = "rounded",
            hint_rate = "front mean 0.644, rounded")
)

record_selection(
  "gain_epoch",
  cont_params = c("epochs"),
  final = c(epochs = 15000),
  note  = c(epochs = "rounded")
)
