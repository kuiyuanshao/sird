lapply(c("survey", "svyVGAM", "survival", "dplyr", "stringr"), require, character.only = TRUE)
source("00_utils_functions.R")
source("./comparisons_tuning/raking/raking.R")
options(survey.lonely.psu = "certainty")

is_nesi <- grepl("nesi.org.nz", Sys.info()["nodename"]) || dir.exists("/opt/nesi")

sim_root <- "./simulations"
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

sub_dirs <- c(
  "SRS/raking",
  "RS/raking",
  "WRS/raking",
  "SFS/raking",
  "ODS_TAIL/raking",
  "Neyman_ODS/raking",
  "Neyman_INF/raking"
)

for (d in sub_dirs) {
  full_dir <- file.path(sim_root, d)
  if (!dir.exists(full_dir)) {
    dir.create(full_dir, recursive = TRUE)
  }
}

replicate <- 500
n_chunks <- 20
chunk_size <- ceiling(replicate / n_chunks)
first_rep <- (task_id - 1) * chunk_size + 1
last_rep <- min(task_id * chunk_size, replicate)

cat(sprintf("Environment: %s\n", ifelse(is_nesi, "VM", "Local")))
cat(sprintf("Simulation root: %s\n", sim_root))
cat(sprintf("Task %d handling replicates %d to %d for design: %s\n",
            task_id, first_rep, last_rep, sampling_design))

process_design <- function(design_name, digit, data) {
  out_path <- file.path(sim_root, design_name, "raking", paste0(digit, ".RData"))
  if (!file.exists(out_path)) {
    samp <- read.csv(file.path("./data/Sample", design_name, paste0(digit, ".csv")))
    samp <- match_types(samp, data)

    rakingest <- list(
      gauss = calibrateFun(samp, design = design_name, outcome = "gauss"),
      bin   = calibrateFun(samp, design = design_name, outcome = "bin"),
      cox   = calibrateFun(samp, design = design_name, outcome = "cox")
    )

    save(rakingest, file = out_path, compress = "xz", compression_level = 6)
  }
  return(NULL)
}

for (i in first_rep:last_rep) {
  digit <- stringr::str_pad(i, 4, pad = "0")
  cat("Current:", digit, "\n")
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
