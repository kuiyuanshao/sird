source("../../../../R/tuning_analysis.R")

tabcsdi_fixed <- c(channels = 128, nheads = 2, layers = 2, num_steps = 60,
                   diffusion_embedding_dim = 128)

record_selection(
  "tabcsdi",
  cat_params  = c("batch_size", "featureemb"),
  cont_params = c("lr"),
  final = c(lr = 2e-4, batch_size = 32, featureemb = 15),
  fixed = tabcsdi_fixed,
  note  = c(lr = "rounded",
            setNames(rep("fixed after the VCCC importance analysis", length(tabcsdi_fixed)),
                     names(tabcsdi_fixed)))
)

record_selection(
  "tabcsdi_epoch",
  cont_params = c("epochs"),
  final = c(epochs = 3000),
  note  = c(epochs = "reduced to limit computation")
)
