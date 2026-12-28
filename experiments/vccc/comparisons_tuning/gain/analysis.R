source("../../../../R/tuning_analysis.R")

gain_final <- c(lr = 0.01, alpha = 350, batch_size = 32, beta = 60, hint_rate = 0.9)

record_selection(
  "gain",
  cat_params  = c("batch_size"),
  cont_params = c("lr", "alpha", "beta", "hint_rate"),
  final = gain_final,
  note  = setNames(rep("trial 9, rounded; the other front trial has MSE + CE 1.19 against 0.45",
                       length(gain_final)), names(gain_final))
)

record_selection(
  "gain_epoch",
  cont_params = c("epochs"),
  final = c(epochs = 37000),
  note  = c(epochs = "rounded")
)
