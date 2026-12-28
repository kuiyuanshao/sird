source("../../R/ablation_analysis.R")

sird_ablation <- list(
  list(phase = 1, group = "Diffusion backbone (parallel)", parallel = TRUE,  method = "MULTINOMIAL", outcome = "kept",    note = "winner"),
  list(phase = 1, group = "Diffusion backbone (parallel)", parallel = TRUE,  method = "ANALOGBITS",  outcome = "dropped"),
  list(phase = 2, group = "MI approximations (parallel)",  parallel = TRUE,  method = "BOOTSTRAP",   outcome = "kept"),
  list(phase = 2, group = "MI approximations (parallel)",  parallel = TRUE,  method = "LAPLACE",     outcome = "kept",    note = "Subnetwork Laplace"),
  list(phase = 2, group = "MI approximations (parallel)",  parallel = TRUE,  method = "DROPOUT",     outcome = "kept",    note = "MC-Dropout"),
  list(phase = 2, group = "MI approximations (parallel)",  parallel = TRUE,  method = "SWAG",        outcome = "kept")
)

cat("\n=== SIRD ablation chain ===\n")
print(ablation_table(sird_ablation), row.names = FALSE)

sird_tuning <- list(
  multinomial = list(
    prefix = "./tuning_results/multinomial",
    cat  = c("batch_size", "layers", "channels", "diffusion_embedding_dim"),
    cont = c("lr", "loss_num", "loss_cat", "num_steps", "sum_scale", "weight_decay"),
    important = "sum_scale",
    final = c(sum_scale = 0.01, lr = 2e-4, layers = 6, loss_cat = 1, batch_size = 128,
              num_steps = 25, loss_num = 1, channels = 256, weight_decay = 5e-4,
              diffusion_embedding_dim = 256),
    fixed = c(dropout = 0),
    note  = c(sum_scale = "low end of the front (0.014, 0.027, 0.041), set to the lower search limit",
              lr = "loss nearly flat below 1e-3, rounded",
              layers = "mean loss 0.301; 7 layers has 0.270",
              loss_cat = "negligible importance, held at 1",
              batch_size = "lowest mean loss",
              num_steps = "low end of the range, where the mean loss is lowest, rounded",
              loss_num = "negligible importance, held at 1",
              channels = "lowest mean loss",
              weight_decay = "mean loss 0.298 to 0.325 over the range, rounded",
              diffusion_embedding_dim = "lowest mean loss",
              dropout = "0.5 for MC-dropout")
  ),
  multinomial_epochs = list(
    prefix = "./tuning_results/multinomial_epochs",
    cat  = c("epochs"), cont = c(),
    final = c(epochs = 5000),
    note  = c(epochs = "lowest mean loss")
  ),
  # Shares the multinomial network, so only the epochs are searched.
  analogbits = list(
    prefix = "./tuning_results/analogbits",
    cat  = c("epochs"), cont = c(),
    final = c(epochs = 2500),
    note  = c(epochs = "lowest mean loss")
  ),
  multinomial_swag = list(
    prefix = "./tuning_results/multinomial_swag",
    cat  = c(), cont = c("lr"),
    final = c()
  ),
  multinomial_swag_epochs = list(
    prefix = "./tuning_results/multinomial_swag_epochs",
    cat  = c("epochs"), cont = c(),
    final = c()
  )
)

# These results predate the SWAG sampler fix; remove a name once its round has been rerun.
outdated <- c("multinomial_swag", "multinomial_swag_epochs")
tuning_results <- analyze_tuning_set(sird_tuning[setdiff(names(sird_tuning), outdated)])

study <- run_ablation_study("SIRD", sird_ablation, track_bm = TRUE)

res <- summarise_study("SIRD", study$combined_file, study$active, ablation = sird_ablation)
print(as.data.frame(res$summary))
