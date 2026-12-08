lapply(c("mice", "dplyr", "stringr"), require, character.only = TRUE)
source("00_utils_functions.R")

is_nesi <- grepl("nesi.org.nz", Sys.info()["nodename"]) || dir.exists("/opt/nesi")

sim_root <- "./simulations"
sub_dirs <- c(
  "SRS/mice",
  "RS/mice",
  "WRS/mice",
  "SFS/mice",
  "ODS_TAIL/mice",
  "Neyman_ODS/mice",
  "Neyman_INF/mice"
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
chunk_size <- ceiling(replicate / n_chunks)
first_rep <- (task_id - 1) * chunk_size + 1
last_rep <- min(task_id * chunk_size, replicate)

cat(sprintf("Environment: %s\n", ifelse(is_nesi, "VM", "Local")))
cat(sprintf("Simulation root: %s\n", sim_root))
cat(sprintf("Task %d handling replicates %d to %d for sampling design: %s\n",
            task_id, first_rep, last_rep, sampling_design))

MICE_MINCOR_START <- 0.1
MICE_RIDGE <- 1e-5
mincor_cache <- new.env(parent = emptyenv())

build_mice_qp <- function(dat, mincor, data_info) {
  qp <- quickpred(dat, mincor = mincor)
  id_cols <- intersect(c("X", "id", "idx", "R"), colnames(qp))
  const_cols <- colnames(dat)[vapply(dat, function(x) length(unique(x[!is.na(x)])) <= 1L, logical(1))]
  drop_cols <- unique(c(id_cols, const_cols))

  p1 <- data_info$phase1_vars
  p2 <- data_info$phase2_vars
  for (k in seq_len(min(length(p1), length(p2)))) {
    if (p2[k] %in% rownames(qp) && p1[k] %in% colnames(qp)) {
      qp[p2[k], p1[k]] <- 1
    }
  }

  locked_na <- c("ln_na_avg", "sbp", "hypertension", "c_age", "c_bmi",
                 "high_chol", "usborn", "female", "bkg_pr", "bkg_o",
                 "sbp_c_age", "htn_c_age")
  if ("ln_na_true" %in% rownames(qp)) {
    qp["ln_na_true", intersect(locked_na, colnames(qp))] <- 1
  }

  qp[, drop_cols] <- 0
  diag(qp) <- 0
  qp
}

do_mice <- function(dat, nm, digit, data_info) {
  mincor <- if (exists(nm, envir = mincor_cache, inherits = FALSE)) {
    get(nm, envir = mincor_cache, inherits = FALSE)
  } else {
    MICE_MINCOR_START
  }

  dat$sbp_c_age <- as.numeric(dat$sbp) * as.numeric(dat$c_age)
  dat$htn_c_age <- as.numeric(as.character(dat$hypertension)) * as.numeric(dat$c_age)

  repeat {
    cat(sprintf("Trying mincor = %.2f (ridge = %.0e)\n", mincor, MICE_RIDGE))
    qp <- build_mice_qp(dat, mincor, data_info)

    mice_imp <- tryCatch(
      mice(dat, m = 20, print = TRUE, maxit = 25,
           predictorMatrix = qp,
           ls.meth = "ridge", ridge = MICE_RIDGE,
           remove.collinear = FALSE),
      error = identity
    )

    if (!inherits(mice_imp, "error")) {
      assign(nm, mincor, envir = mincor_cache)

      save_file <- file.path(sim_root, nm, "mice", paste0(digit, ".RData"))
      save(mice_imp, file = save_file, compress = "xz", compression_level = 6)
      return(invisible(NULL))
    }
    message(sprintf("Mice failed (%s)", mice_imp$message))
    mincor <- mincor + 0.05
    if (mincor > 0.95) stop("MICE failed up to mincor = 0.95")
  }
}

process_design <- function(design_name, digit, complete_data) {
  out_path <- file.path(sim_root, design_name, "mice", paste0(digit, ".RData"))

  if (!file.exists(out_path)) {
    info_key <- tolower(design_name)
    data_info <- DATA_INFOS[[info_key]]

    samp <- read.csv(file.path("./data/Sample", design_name, paste0(digit, ".csv"))) %>%
      match_types(complete_data) %>%
      mutate(across(all_of(data_info$cat_vars), as.factor),
             across(all_of(data_info$num_vars), safe_numeric))

    do_mice(samp, design_name, digit, data_info)
  }
  return(NULL)
}

for (i in first_rep:last_rep) {
  digit <- stringr::str_pad(i, 4, pad = "0")
  cat(sprintf("Replicate %s\n", digit))

  load(file.path("./data/True", paste0(digit, ".RData")))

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
