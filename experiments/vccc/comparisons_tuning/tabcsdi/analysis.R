source("../../../../R/tuning_analysis.R")

low_importance <- c("channels", "nheads", "layers", "num_steps", "diffusion_embedding_dim")

record_selection(
  "tabcsdi",
  cat_params  = c("batch_size", "featureemb", "channels", "nheads", "layers",
                  "diffusion_embedding_dim"),
  cont_params = c("lr", "num_steps"),
  final = c(lr = 5e-4, batch_size = 128, featureemb = 7, channels = 128, nheads = 2, layers = 2,
            num_steps = 60, diffusion_embedding_dim = 128),
  note  = c(lr = "rounded",
            setNames(rep("importance below 0.04, fixed in all settings", length(low_importance)),
                     low_importance))
)

record_selection(
  "tabcsdi_epoch",
  cont_params = c("epochs"),
  final = c(epochs = 3000),
  note  = c(epochs = "reduced to limit computation; losses in this search are means over 20 imputations")
)

library(ggplot2)
ggplot(read_tuning("tabcsdi_epoch_tuning_results.csv")) +
  geom_line(aes(x = epochs, y = avg_ed))
