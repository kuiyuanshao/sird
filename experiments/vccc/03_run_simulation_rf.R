lapply(c("mice", "dplyr", "stringr", "parallel"), require, character.only = TRUE)
source("00_utils_functions.R")

is_nesi <- grepl("nesi.org.nz", Sys.info()["nodename"]) || dir.exists("/opt/nesi")

sim_root <- "./simulations"
sub_dirs <- c(
  "SRS/rf",
  "RS/rf",
  "WRS/rf",
  "SFS/rf",
  "ODS_TAIL/rf",
  "Neyman_ODS/rf",
  "Neyman_INF/rf"
)

for (d in sub_dirs) {
  full_dir <- file.path(sim_root, d)
  if (!dir.exists(full_dir)) {
    dir.create(full_dir, recursive = TRUE)
  }
}

args <- commandArgs(trailingOnly = TRUE)
task_id_env <- Sys.getenv("SLURM_ARRAY_TASK_ID")
task_id <- if (length(args) >= 1) {
  as.integer(args[1])
} else if (nzchar(task_id_env)) {
  as.integer(task_id_env)
} else {
  1L
}

samp_env <- Sys.getenv("SAMP")
sampling_design <- if (length(args) >= 2) {
  args[2]
} else if (nzchar(samp_env)) {
  samp_env
} else {
  "All"
}

replicate <- 500
n_chunks <- if (length(args) >= 3) {
  as.integer(args[3])
} else {
  100L
}
n_threads <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "4"))
if (is.na(n_threads) || n_threads < 1L) n_threads <- 4L
chunk_size <- ceiling(replicate / n_chunks)
first_rep <- (task_id - 1) * chunk_size + 1
last_rep <- min(task_id * chunk_size, replicate)

cat(sprintf("Environment: %s\n", ifelse(is_nesi, "VM", "Local")))
cat(sprintf("Simulation root: %s\n", sim_root))
cat(sprintf("Task %d handling replicates %d to %d for sampling design: %s\n",
            task_id, first_rep, last_rep, sampling_design))

configs <- readRDS("./data/Config/best_config_rf.rds")

do_mice <- function(dat, nm, digit, best_config) {
current_sampsize <- ceiling(best_config$sampsize_ratio * nrow(dat))
  mice_imp <- tryCatch(
      mice(
        data = dat,
        m = 20,
        method = "rf",
        ntree = best_config$ntree,
        mtry = best_config$mtry,
        min.node.size = best_config$nodesize,
        sample.fraction = best_config$sampsize_ratio,
        num.threads = n_threads,
        maxit = 5,
        printFlag = TRUE,
        remove.collinear = FALSE
      ),
      error = identity
    )

  save_file <- file.path(sim_root, nm, "rf", paste0(digit, ".RData"))
  save(mice_imp, file = save_file, compress = "xz", compression_level = 6)
}

process_design <- function(design_name, digit, complete_data) {
  out_path <- file.path(sim_root, design_name, "rf", paste0(digit, ".RData"))

  if (!file.exists(out_path)) {
    info_key <- tolower(design_name)
    data_info <- DATA_INFOS[[info_key]]

    samp <- read.csv(file.path("./data/Sample", design_name, paste0(digit, ".csv"))) %>%
      match_types(complete_data) %>%
      mutate(across(all_of(data_info$cat_vars), as.factor),
             across(all_of(data_info$num_vars), safe_numeric))

    do_mice(samp, design_name, digit, configs)
  }
  return(NULL)
}

for (i in first_rep:last_rep) {
  digit <- stringr::str_pad(i, 4, pad = "0")
  cat(sprintf("Replicate %s\n", digit))

  data <- read.csv("./data/data.csv")

  if (sampling_design %in% c("SRS", "All")) {
    process_design("SRS", digit, data)
  }
  if (sampling_design %in% c("RS", "All")) {
    process_design("RS", digit, data)
  }
  if (sampling_design %in% c("WRS", "All")) {
    process_design("WRS", digit, data)
  }
  if (sampling_design %in% c("SFS", "All")) {
    process_design("SFS", digit, data)
  }
  if (sampling_design %in% c("ODS_TAIL", "All")) {
    process_design("ODS_TAIL", digit, data)
  }
  if (sampling_design %in% c("Neyman_ODS", "All")) {
    process_design("Neyman_ODS", digit, data)
  }
  if (sampling_design %in% c("Neyman_INF", "All")) {
    process_design("Neyman_INF", digit, data)
  }
}
