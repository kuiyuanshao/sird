source("../../../../R/tuning_analysis.R")

record_selection(
  "gain",
  cat_params  = c("batch_size"),
  cont_params = c("lr", "alpha", "beta", "hint_rate"),
  final = c(lr = 0.01, alpha = 100, beta = 80, hint_rate = 0.6, batch_size = 64),
  note  = c(lr = "rounded", alpha = "rounded", beta = "rounded", hint_rate = "rounded",
            batch_size = "the front has 32 and 64; 64 has the lower total loss")
)

record_selection(
  "gain_epoch",
  cont_params = c("epochs"),
  final = c(epochs = 10000),
  note  = c(epochs = "the front has 10024 and 47990 epochs with total losses 0.966 and 0.965")
)

library(ggplot2)
ggplot(read_tuning("gain_epoch_tuning_results.csv")) +
  geom_line(aes(x = epochs, y = avg_ed))
