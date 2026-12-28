lapply(c("mice", "dplyr", "stringr"), require, character.only = TRUE)
source("00_utils_functions.R")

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

type_env <- Sys.getenv("TYPE")
type <- if (length(args) >= 2) {
  args[2]
} else if (nzchar(type_env)) {
  type_env
} else {
  "SampleOE"
}

samp_env <- Sys.getenv("SAMP")
sampling_design <- if (length(args) >= 3) {
  args[3]
} else if (nzchar(samp_env)) {
  samp_env
} else {
  "All"
}

n_chunks <- if (length(args) >= 4) {
  as.integer(args[4])
} else {
  25L
}

sub_dirs <- c(
  "SRS/mice",
  "Balance/mice",
  "Neyman/mice"
)

for (d in sub_dirs) {
  full_dir <- file.path(sim_root, type, d)
  if (!dir.exists(full_dir)) {
    dir.create(full_dir, recursive = TRUE)
  }
}

replicate <- 500
chunk_size <- ceiling(replicate / n_chunks)
first_rep <- (task_id - 1) * chunk_size + 1
last_rep <- min(task_id * chunk_size, replicate)

cat(sprintf("Environment: %s\n", ifelse(is_nesi, "VM", "Local")))
cat(sprintf("Simulation root: %s\n", sim_root))
cat(sprintf("Task %d handling replicates %d to %d for type: %s, design: %s\n",
            task_id, first_rep, last_rep, type, sampling_design))

MICE_MINCOR_START <- 0.1
MICE_RIDGE <- 1e-5
mincor_cache <- new.env(parent = emptyenv())

build_mice_qp <- function(dat, mincor, data_info, type) {
  qp <- quickpred(dat, mincor = mincor)
  id_cols <- intersect(c("X", "id", "ID", "idx", "R"), colnames(qp))
  const_cols <- colnames(dat)[vapply(dat, function(x) length(unique(x[!is.na(x)])) <= 1L, logical(1))]
  drop_cols <- unique(c(id_cols, const_cols))

  p1 <- data_info$phase1_vars
  p2 <- data_info$phase2_vars
  for (k in seq_len(min(length(p1), length(p2)))) {
    if (p2[k] %in% rownames(qp) && p1[k] %in% colnames(qp)) {
      qp[p2[k], p1[k]] <- 1
    }
  }

  cox_main <- intersect(c("HbA1c", "rs4506565", "AGE", "eGFR", "Insulin", "BMI",
                          "SEX", "INSURANCE", "RACE", "SMOKE", "T_I", "EVENT"), colnames(qp))
  for (v in intersect(p2, cox_main)) {
    qp[v, cox_main] <- 1
  }

  if (type == "SampleOE") {
    if ("Insulin" %in% rownames(qp)) qp["Insulin", intersect(c("AGE_TI", "AGE_EVENT"), colnames(qp))] <- 1
    if ("T_I" %in% rownames(qp))     qp["T_I", intersect("AGE_INS", colnames(qp))] <- 1
    if ("EVENT" %in% rownames(qp))   qp["EVENT", intersect("AGE_INS", colnames(qp))] <- 1
  } else {
    qp[setdiff(intersect(p2, cox_main), "Insulin"), "AGE_INS"] <- 1
    qp["Insulin", "AGE_INS"] <- 0
    if ("Insulin" %in% rownames(qp)) qp["Insulin", intersect(c("AGE_TI", "AGE_EVENT"), colnames(qp))] <- 1
  }

  qp[, drop_cols] <- 0
  diag(qp) <- 0
  qp
}

do_mice <- function(dat, nm, digit, data_info) {
  dat$AGE_INS <- as.numeric(dat$AGE) * as.numeric(dat$Insulin)
  dat$AGE_TI <- as.numeric(dat$AGE) * as.numeric(dat$T_I)
  dat$AGE_EVENT <- as.numeric(dat$AGE) * as.numeric(as.character(dat$EVENT))
  mincor <- if (exists(nm, envir = mincor_cache, inherits = FALSE)) {
    get(nm, envir = mincor_cache, inherits = FALSE)
  } else {
    MICE_MINCOR_START
  }
  repeat {
    cat(sprintf("Trying mincor = %.2f (ridge = %.0e)\n", mincor, MICE_RIDGE))
    qp <- build_mice_qp(dat, mincor, data_info, type)

    mice_imp <- tryCatch(
      mice(dat, m = 20, print = TRUE, maxit = 25,
           ls.meth = "ridge", ridge = MICE_RIDGE,
           predictorMatrix = qp, remove.collinear = FALSE),
      error = identity
    )

    if (!inherits(mice_imp, "error")) {
      assign(nm, mincor, envir = mincor_cache)

      save_file <- file.path(sim_root, type, nm, "mice", paste0(digit, ".RData"))
      save(mice_imp, file = save_file, compress = "xz", compression_level = 6)
      return(invisible(NULL))
    }

    message(sprintf("Mice failed (%s)", mice_imp$message))
    mincor <- mincor + 0.05
    if (mincor > 0.95) stop("MICE failed up to mincor = 0.95")
  }
}

process_design <- function(design_name, digit, data) {
  out_path <- file.path(sim_root, type, design_name, "mice", paste0(digit, ".RData"))

  if (!file.exists(out_path)) {
    info_key <- tolower(design_name)
    data_info <- DATA_INFOS[[type]][[info_key]]

    samp <- read.csv(file.path("./data", type, design_name, paste0(digit, ".csv"))) %>%
      match_types(data) %>%
      mutate(across(all_of(data_info$cat_vars), as.factor),
             across(all_of(data_info$num_vars), safe_numeric))

    do_mice(samp, design_name, digit, data_info)
  }
  return(NULL)
}

if (first_rep <= last_rep) {
  for (i in first_rep:last_rep) {
    digit <- stringr::str_pad(i, 4, pad = "0")
    cat(sprintf("Replicate %s\n", digit))

    load(file.path("./data/True", paste0(digit, ".RData")))

    if (sampling_design %in% c("SRS", "All")) {
      process_design("SRS", digit, data)
    }
    if (sampling_design %in% c("Balance", "All")) {
      process_design("Balance", digit, data)
    }
    if (sampling_design %in% c("Neyman", "All")) {
      process_design("Neyman", digit, data)
    }
  }
}
