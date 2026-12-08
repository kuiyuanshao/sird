#!/usr/bin/env Rscript
# Unified R runner for the 50%-validation Neyman-INF interaction experiment.
# Modes:
#   --mode run --task_id <1..160>          Run 1 model x 1 replicate (Slurm array mode)
#   --mode run --study <nutrition|survival_e> --method <raking|mice|rf|mixgb> --rep <1..20>
#   --mode sample                          Generate 50% Neyman_INF / Neyman CSVs (skips existing)
#   --mode retrieve                        Extract all R + Python estimates and compare 5% vs 50%
#   --dry_run                              Print resolved task mapping and verify input file only

get_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    return(normalizePath(dirname(sub("^--file=", "", file_arg[1])), winslash = "/", mustWork = FALSE))
  }
  normalizePath(getwd(), winslash = "/", mustWork = FALSE)
}

BASE_DIR <- get_script_dir()

if (dir.exists("/nesi/nobackup/uoa04264/R_libs_4.3.2")) {
  .libPaths(c("/nesi/nobackup/uoa04264/R_libs_4.3.2", .libPaths()))
}

# Source shared repo utilities (safe_numeric, expit, etc.)
.core_path <- BASE_DIR
while (!file.exists(file.path(.core_path, "R", "core_functions.R")) && dirname(.core_path) != .core_path) {
  .core_path <- dirname(.core_path)
}
source(file.path(.core_path, "R", "core_functions.R"), local = TRUE)
rm(.core_path)

N_REPLICATES <- 20L
M_IMP <- 5L
PROPORTION <- 0.50

STUDIES <- c("nutrition", "survival_e")
R_METHODS <- c("raking", "mice", "rf", "mixgb")

# Contiguous task grid (1..160):
#   1-80:    nutrition   (1-20 raking, 21-40 mice, 41-60 rf, 61-80 mixgb)
#   81-160:  survival_e  (81-100 raking, 101-120 mice, 121-140 rf, 141-160 mixgb)
decode_task_id <- function(task_id) {
  total <- length(STUDIES) * length(R_METHODS) * N_REPLICATES
  if (is.na(task_id) || task_id < 1L || task_id > total) {
    stop(sprintf("task_id must be in 1..%d (got %s).", total, as.character(task_id)))
  }
  idx0 <- task_id - 1L
  per_study <- length(R_METHODS) * N_REPLICATES
  study_idx <- (idx0 %/% per_study) + 1L
  rem <- idx0 %% per_study
  method_idx <- (rem %/% N_REPLICATES) + 1L
  rep_id <- (rem %% N_REPLICATES) + 1L
  list(study = STUDIES[[study_idx]], method = R_METHODS[[method_idx]], rep = as.integer(rep_id))
}

parse_cli <- function(args) {
  opts <- list(
    mode = "run",
    task_id = NA_integer_,
    study = NA_character_,
    method = NA_character_,
    rep = NA_integer_,
    dry_run = FALSE
  )
  i <- 1L
  while (i <= length(args)) {
    a <- args[[i]]
    if (a == "--dry_run") {
      opts$dry_run <- TRUE
      i <- i + 1L
    } else if (a %in% c("--mode", "--task_id", "--study", "--method", "--rep")) {
      if (i + 1L > length(args)) stop(sprintf("Missing value after %s", a))
      val <- args[[i + 1L]]
      key <- sub("^--", "", a)
      if (key %in% c("task_id", "rep")) val <- as.integer(val)
      opts[[key]] <- val
      i <- i + 2L
    } else {
      stop(sprintf("Unknown argument: %s", a))
    }
  }
  if (opts$mode == "run" && is.na(opts$task_id) && is.na(opts$study)) {
    env_tid <- Sys.getenv("SLURM_ARRAY_TASK_ID", unset = "")
    if (nzchar(env_tid)) opts$task_id <- as.integer(env_tid)
  }
  opts
}

# Superset match_types handling both numeric 0/1 and character TRUE/FALSE logicals
match_types <- function(new_df, orig_df) {
  common <- intersect(names(orig_df), names(new_df))
  out <- new_df
  for (nm in common) {
    tmpl <- orig_df[[nm]]
    col <- out[[nm]]
    if (is.integer(tmpl)) {
      out[[nm]] <- as.integer(col)
    } else if (is.numeric(tmpl)) {
      out[[nm]] <- as.numeric(col)
    } else if (is.logical(tmpl)) {
      x <- if (is.factor(col)) as.character(col) else col
      if (is.character(x)) {
        res <- as.logical(x)
        failed_idx <- is.na(res) & !is.na(x)
        if (any(failed_idx)) res[failed_idx] <- as.logical(suppressWarnings(as.numeric(x[failed_idx])))
        out[[nm]] <- res
      } else {
        out[[nm]] <- as.logical(col)
      }
    } else if (is.factor(tmpl)) {
      out[[nm]] <- factor(col, levels = levels(tmpl), ordered = is.ordered(tmpl))
    } else if (inherits(tmpl, "Date")) {
      out[[nm]] <- as.Date(col)
    } else if (inherits(tmpl, "POSIXct")) {
      tz <- attr(tmpl, "tzone")
      if (is.null(tz)) tz <- ""
      out[[nm]] <- as.POSIXct(col, tz = tz)
    } else {
      out[[nm]] <- as.character(col)
    }
  }
  out
}

# Bounded Wright Algorithm II exact Neyman allocation guaranteeing min(2, N_h) <= n_h <= N_h
exactAllocation <- function(data, stratum_variable, target_variable, sample_size) {
  tab <- table(data[[stratum_variable]])
  strata_names <- names(tab)
  N_h <- as.integer(tab)
  names(N_h) <- strata_names

  sample_size <- as.integer(round(sample_size))
  if (sample_size > sum(N_h)) {
    stop(sprintf("sample_size (%d) exceeds total population (%d).", sample_size, sum(N_h)))
  }
  S_h <- vapply(strata_names, function(h) {
    vals <- data[[target_variable]][as.character(data[[stratum_variable]]) == h]
    if (length(vals) < 2L) return(0)
    s <- stats::sd(vals)
    if (is.na(s) || !is.finite(s)) 0 else s
  }, numeric(1))
  NS <- N_h * S_h

  base_alloc <- pmin(2L, N_h)
  names(base_alloc) <- strata_names
  rem <- sample_size - sum(base_alloc)
  if (rem < 0L) stop("sample_size smaller than minimum stratum floor.")

  alloc <- base_alloc
  if (rem > 0L) {
    cand_list <- lapply(strata_names, function(h) {
      if (N_h[[h]] <= base_alloc[[h]]) return(NULL)
      ks <- seq.int(base_alloc[[h]], N_h[[h]] - 1L)
      data.frame(stratum = rep(h, length(ks)), priority = NS[[h]] / sqrt(ks * (ks + 1)), stringsAsFactors = FALSE)
    })
    cand <- do.call(rbind, cand_list)
    ord <- order(cand$priority, decreasing = TRUE)
    add_tab <- table(cand$stratum[ord[seq_len(rem)]])
    alloc[names(add_tab)] <- alloc[names(add_tab)] + as.integer(add_tab)
  }
  if (any(alloc > N_h) || sum(alloc) != sample_size) stop("Bounded exactAllocation invariant violated.")
  alloc[strata_names]
}

# Data metadata for each study
get_data_info <- function(study) {
  if (study == "nutrition") {
    return(list(
      cat_vars = c("idx", "usborn", "high_chol", "female", "bkg_pr", "bkg_o", "hypertension", "R", "W", "outcome_strata"),
      num_vars = c("id", "c_age", "c_bmi", "sbp", "ln_na_avg", "ln_k_avg", "ln_kcal_avg", "ln_protein_avg",
                   "ln_na_true", "ln_k_true", "ln_kcal_true", "ln_protein_true", "inf"),
      phase2_vars = c("ln_na_true", "ln_k_true", "ln_kcal_true", "ln_protein_true"),
      phase1_vars = c("ln_na_avg", "ln_k_avg", "ln_kcal_avg", "ln_protein_avg")
    ))
  }
  oe_cat <- c(
    "SEX", "RACE", "SMOKE", "EXER", "ALC", "INSURANCE", "REGION",
    "URBAN", "INCOME", "MARRIAGE", "HYPERTENSION", "EVENT", "EVENT_STAR",
    "rs10811661", "rs17584499", "rs7754840", "rs7756992", "rs9465871",
    "rs11708067", "rs17036101", "rs358806", "rs4402960", "rs4607103",
    "rs1111875", "rs4506565", "rs5015480", "rs5219", "rs9300039",
    "rs10811661_STAR", "rs7756992_STAR", "rs11708067_STAR", "rs17036101_STAR",
    "rs17584499_STAR", "rs1111875_STAR", "rs4402960_STAR", "rs4607103_STAR",
    "rs7754840_STAR", "rs9300039_STAR", "rs5015480_STAR", "rs9465871_STAR",
    "rs4506565_STAR", "rs5219_STAR", "rs358806_STAR",
    "SMOKE_STAR", "INCOME_STAR", "ALC_STAR", "EXER_STAR",
    "R", "W", "STRATA"
  )
  oe_num <- c(
    "ID", "AGE", "EDU", "HEIGHT", "BMI", "MED_Count",
    "Creatinine", "Urea", "Potassium", "Sodium", "Chloride",
    "Bicarbonate", "Calcium", "Magnesium", "Phosphate", "Triglyceride",
    "HDL", "LDL", "Hb", "HCT", "RBC", "WBC", "Platelet", "MCV", "RDW",
    "Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils", "Basophils",
    "Na_INTAKE", "K_INTAKE", "KCAL_INTAKE", "PROTEIN_INTAKE", "AST",
    "ALT", "ALP", "GGT", "Bilirubin", "Albumin", "Globulin", "Protein",
    "Glucose", "F_Glucose", "HbA1c", "Insulin", "Ferritin", "SBP",
    "Temperature", "HR", "SpO2", "WEIGHT", "eGFR", "T_I", "C",
    "HbA1c_STAR", "Creatinine_STAR", "eGFR_STAR", "WEIGHT_STAR",
    "BMI_STAR", "EDU_STAR", "C_STAR", "T_I_STAR",
    "Glucose_STAR", "F_Glucose_STAR", "Insulin_STAR",
    "Na_INTAKE_STAR", "K_INTAKE_STAR", "KCAL_INTAKE_STAR", "PROTEIN_INTAKE_STAR"
  )
  oe_p2 <- c(
    "rs10811661", "rs7756992", "rs11708067", "rs17036101", "rs17584499", "rs1111875",
    "rs4402960", "rs4607103", "rs7754840", "rs9300039", "rs5015480", "rs9465871",
    "rs4506565", "rs5219", "rs358806",
    "HbA1c", "Creatinine", "eGFR", "WEIGHT", "BMI",
    "SMOKE", "INCOME", "ALC", "EXER", "EDU",
    "Glucose", "F_Glucose", "Insulin", "Na_INTAKE", "K_INTAKE",
    "KCAL_INTAKE", "PROTEIN_INTAKE", "C", "EVENT", "T_I"
  )
  oe_p1 <- c(
    "rs10811661_STAR", "rs7756992_STAR", "rs11708067_STAR", "rs17036101_STAR", "rs17584499_STAR", "rs1111875_STAR",
    "rs4402960_STAR", "rs4607103_STAR", "rs7754840_STAR", "rs9300039_STAR", "rs5015480_STAR", "rs9465871_STAR",
    "rs4506565_STAR", "rs5219_STAR", "rs358806_STAR",
    "HbA1c_STAR", "Creatinine_STAR", "eGFR_STAR", "WEIGHT_STAR", "BMI_STAR",
    "SMOKE_STAR", "INCOME_STAR", "ALC_STAR", "EXER_STAR", "EDU_STAR",
    "Glucose_STAR", "F_Glucose_STAR", "Insulin_STAR", "Na_INTAKE_STAR", "K_INTAKE_STAR",
    "KCAL_INTAKE_STAR", "PROTEIN_INTAKE_STAR", "C_STAR", "EVENT_STAR", "T_I_STAR"
  )
  if (study == "survival_oe") {
    return(list(cat_vars = oe_cat, num_vars = oe_num, phase2_vars = oe_p2, phase1_vars = oe_p1))
  }
  list(
    cat_vars = setdiff(oe_cat, "EVENT_STAR"),
    num_vars = setdiff(oe_num, c("C_STAR", "T_I_STAR")),
    phase2_vars = setdiff(oe_p2, c("C", "EVENT", "T_I")),
    phase1_vars = setdiff(oe_p1, c("C_STAR", "EVENT_STAR", "T_I_STAR"))
  )
}

get_study_paths <- function(study, method, digit) {
  if (study == "nutrition") {
    root <- file.path(BASE_DIR, "nutrition")
    list(
      study_root = root,
      true_file  = file.path(root, "data", "True", paste0(digit, ".RData")),
      samp_file  = file.path(root, "data", "Sample", "Neyman_INF", paste0(digit, ".csv")),
      config_dir = file.path(root, "data", "Config"),
      raking_src = file.path(root, "comparisons_tuning", "raking", "raking.R"),
      out_file   = file.path(root, "simulations", "Neyman_INF", method, paste0(digit, ".RData")),
      design     = "Neyman_INF",
      sample_type = NA_character_
    )
  } else {
    st <- "SampleE"
    root <- file.path(BASE_DIR, "survival")
    list(
      study_root = root,
      true_file  = file.path(root, "data", "True", paste0(digit, ".RData")),
      samp_file  = file.path(root, "data", st, "Neyman", paste0(digit, ".csv")),
      config_dir = file.path(root, "data", "Config"),
      raking_src = file.path(root, "comparisons_tuning", "raking", "raking.R"),
      out_file   = file.path(root, "simulations", st, "Neyman", method, paste0(digit, ".RData")),
      design     = "Neyman",
      sample_type = st
    )
  }
}

# ==============================================================================
# MODE 1: Generate 50% Neyman_INF / Neyman samples (idempotent; skips existing)
# ==============================================================================
run_sample_generation <- function() {
  suppressPackageStartupMessages({
    library(dplyr)
    library(stringr)
    library(survival)
  })
  # Nutrition
  n_root <- file.path(BASE_DIR, "nutrition")
  n_out <- file.path(n_root, "data", "Sample", "Neyman_INF")
  dir.create(n_out, recursive = TRUE, showWarnings = FALSE)
  seed_env <- new.env()
  load(file.path(n_root, "data", "params", "data_sampling_seed.RData"), envir = seed_env)
  seeds_n <- seed_env$seed
  target_n <- c("ln_na_true", "ln_k_true", "ln_kcal_true", "ln_protein_true")
  model_formula_n <- "sbp ~ c_age + c_bmi + high_chol + usborn + female + bkg_o + bkg_pr"

  for (i in seq_len(N_REPLICATES)) {
    digit <- str_pad(i, 4, pad = "0")
    f_out <- file.path(n_out, paste0(digit, ".csv"))
    if (file.exists(f_out)) next
    set.seed(seeds_n[i])
    te <- new.env(); load(file.path(n_root, "data", "True", paste0(digit, ".RData")), envir = te)
    dat <- as.data.frame(te$data)
    n_rows <- nrow(dat)
    n_p2 <- as.integer(round(n_rows * PROPORTION))
    outcome <- cut(dat[["sbp"]], breaks = c(-Inf, quantile(dat[["sbp"]], probs = c(0.19, 0.81)), Inf), labels = 1:3)
    infl <- dfbeta(lm(as.formula(paste0(model_formula_n, " + ln_na_avg + ln_na_avg:c_age")), data = dat))[, 2]
    dat$outcome_strata <- as.numeric(outcome)
    dat$inf <- infl
    sc <- table(dat$outcome_strata)
    alloc <- exactAllocation(dat, "outcome_strata", "inf", n_p2)
    wts <- setNames(as.numeric(sc) / as.numeric(alloc), names(sc))
    id_p2 <- unlist(lapply(names(sc), function(h) sample(which(as.character(dat$outcome_strata) == h), alloc[[h]])))
    dat <- dat %>% mutate(
      R = ifelse(seq_len(n_rows) %in% id_p2, 1L, 0L),
      W = unname(wts[as.character(outcome_strata)]),
      across(all_of(target_n), ~ replace(., R == 0L, NA))
    )
    write.csv(dat, file = f_out)
    cat(sprintf("[nutrition] generated %s\n", f_out))
  }

  # Survival (SampleE)
  s_root <- file.path(BASE_DIR, "survival")
  dir.create(file.path(s_root, "data", "SampleE", "Neyman"), recursive = TRUE, showWarnings = FALSE)
  seed_env_s <- new.env()
  load(file.path(s_root, "data", "params", "data_sampling_seed.RData"), envir = seed_env_s)
  seeds_s <- seed_env_s$seed
  p2_e  <- get_data_info("survival_e")$phase2_vars

  for (i in seq_len(N_REPLICATES)) {
    digit <- str_pad(i, 4, pad = "0")
    te <- new.env(); load(file.path(s_root, "data", "True", paste0(digit, ".RData")), envir = te)
    raw_dat <- te$data

    for (st in c("SampleE")) {
      f_out <- file.path(s_root, "data", st, "Neyman", paste0(digit, ".csv"))
      if (file.exists(f_out)) next
      set.seed(seeds_s[i])
      dat <- raw_dat
      n_rows <- nrow(dat)
      n_p2 <- as.integer(round(n_rows * PROPORTION))
      p2v <- p2_e
      dat <- dat %>% select(-EVENT_STAR, -T_I_STAR, -C_STAR)
      t_cut <- as.numeric(cut(dat$T_I, breaks = c(-Inf, 6, 12, 18, Inf), labels = 1:4))
      h_cut <- as.numeric(cut(dat$HbA1c_STAR, breaks = c(-Inf, 50, 60, Inf), labels = 1:3))
      strata <- interaction(dat$EVENT, t_cut, h_cut, dat$SMOKE_STAR, drop = TRUE)
      mod.aux <- coxph(Surv(T_I, EVENT) ~ I((HbA1c_STAR - 50) / 5) + rs4506565_STAR + I((AGE - 60) / 5) +
                         I((eGFR_STAR - 75) / 10) + I((Insulin_STAR - 15) / 2) + I((BMI_STAR - 28) / 2) +
                         SEX + INSURANCE + RACE + SMOKE_STAR + I((AGE - 60) / 5):I((Insulin_STAR - 15) / 2), data = dat)
      dat$STRATA <- strata
      dat$inf <- residuals(mod.aux, type = "dfbeta")[, 1]
      sc <- table(strata)
      alloc <- exactAllocation(dat, "STRATA", "inf", n_p2)
      wts <- setNames(as.numeric(sc) / as.numeric(alloc), names(sc))
      ids_by_str <- split(seq_len(n_rows), strata)
      id_p2 <- unlist(lapply(names(ids_by_str), function(h) sample(ids_by_str[[h]], alloc[[h]])))
      dat <- dat %>% mutate(
        R = ifelse(seq_len(n_rows) %in% id_p2, 1L, 0L),
        W = unname(wts[as.character(STRATA)]),
        across(all_of(p2v), ~ replace(., R == 0L, NA))
      ) %>% select(-inf)
      write.csv(dat, file = f_out)
      cat(sprintf("[%s] generated %s\n", st, f_out))
    }
  }
  cat("Sample generation check complete.\n")
}

# ==============================================================================
# MODE 2: Run 1 R model x 1 replicate
# ==============================================================================
run_single_task <- function(study, method, rep_id, dry_run = FALSE) {
  digit <- sprintf("%04d", as.integer(rep_id))
  paths <- get_study_paths(study, method, digit)
  cat(sprintf("[R TASK] study=%s | method=%s | rep=%s | in=%s | out=%s\n",
              study, method, digit, paths$samp_file, paths$out_file))

  if (!file.exists(paths$true_file)) stop("Missing True file: ", paths$true_file)
  if (!file.exists(paths$samp_file)) stop("Missing Sample CSV: ", paths$samp_file)
  if (dry_run) return(invisible(NULL))

  dir.create(dirname(paths$out_file), recursive = TRUE, showWarnings = FALSE)
  if (file.exists(paths$out_file)) {
    cat(sprintf("Output already exists, skipping: %s\n", paths$out_file))
    return(invisible(NULL))
  }

  suppressPackageStartupMessages({
    library(dplyr)
    library(stringr)
  })
  te <- new.env()
  load(paths$true_file, envir = te)
  complete_data <- te$data
  data_info <- get_data_info(study)

  require_pkgs <- function(pkgs) {
    miss <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
    if (length(miss) > 0L) {
      stop(sprintf(
        "Missing R package(s): %s. Install once on the login node via: module load R/4.3.2-foss-2023a && Rscript install_r_deps.R",
        paste(miss, collapse = ", ")
      ))
    }
  }

  n_threads <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", unset = "4"))
  if (is.na(n_threads) || n_threads < 1L) n_threads <- 4L

  run_mice_chains <- function(m_total, n_cores, chain_fn) {
    if (n_cores > 1L && .Platform$OS.type == "unix" && m_total > 1L) {
      mc <- min(m_total, n_cores)
      seeds <- sample.int(1e8L, m_total)
      chains <- parallel::mclapply(seq_len(m_total), function(k) {
        tryCatch(chain_fn(1L, seeds[[k]], k == 1L), error = identity)
      }, mc.cores = mc, mc.preschedule = FALSE)
      bad <- vapply(chains, function(x) inherits(x, "error") || inherits(x, "try-error") || is.null(x), logical(1))
      if (any(bad)) {
        err_obj <- chains[[which(bad)[1]]]
        msg <- if (inherits(err_obj, "error")) err_obj$message else as.character(err_obj)
        return(simpleError(msg))
      }
      Reduce(mice::ibind, chains)
    } else {
      tryCatch(chain_fn(m_total, NA, TRUE), error = identity)
    }
  }

  if (method == "raking") {
    req <- if (study == "nutrition") c("survey") else c("survey", "svyVGAM", "survival")
    require_pkgs(req)
    suppressPackageStartupMessages({
      library(survey)
      if (study != "nutrition") {
        library(survival)
        library(svyVGAM)
      }
    })
    options(survey.lonely.psu = "certainty")
    rk_env <- new.env(parent = globalenv())
    source(paths$raking_src, local = rk_env)
    samp <- match_types(read.csv(paths$samp_file), complete_data)

    if (study == "nutrition") {
      rakingest <- list(
        sbp = rk_env$calibrateFun(samp, design = "Neyman_INF", outcome = "sbp"),
        hypertension = rk_env$calibrateFun(samp, design = "Neyman_INF", outcome = "hypertension")
      )
    } else {
      rakingest <- rk_env$calibrateFunE(samp, design = "Neyman")
    }
    save(rakingest, file = paths$out_file, compress = "xz", compression_level = 6)

  } else if (method == "mice") {
    require_pkgs(c("mice"))
    suppressPackageStartupMessages(library(mice))
    samp <- read.csv(paths$samp_file) %>%
      match_types(complete_data) %>%
      mutate(across(all_of(data_info$cat_vars), as.factor),
             across(all_of(data_info$num_vars), safe_numeric))

    mincor <- 0.1
    mice_ridge <- 1e-5
    if (study == "nutrition") {
      samp$sbp_c_age <- as.numeric(samp$sbp) * as.numeric(samp$c_age)
      samp$htn_c_age <- as.numeric(as.character(samp$hypertension)) * as.numeric(samp$c_age)
    } else {
      if (study == "survival_oe") samp$AGE_INS <- as.numeric(samp$AGE) * as.numeric(samp$Insulin)
      samp$AGE_TI <- as.numeric(samp$AGE) * as.numeric(samp$T_I)
      samp$AGE_EVENT <- as.numeric(samp$AGE) * as.numeric(as.character(samp$EVENT))
    }

    repeat {
      cat(sprintf("Trying mincor = %.2f (ridge = %.0e, m = %d, cores = %d)\n",
                  mincor, mice_ridge, M_IMP, min(M_IMP, n_threads)))
      qp <- quickpred(samp, mincor = mincor)
      id_cols <- intersect(c("X", "id", "ID", "idx", "CFAR_PID", "R"), colnames(qp))
      const_cols <- colnames(samp)[vapply(samp, function(x) length(unique(x[!is.na(x)])) <= 1L, logical(1))]
      drop_cols <- unique(c(id_cols, const_cols))

      p1 <- data_info$phase1_vars
      p2 <- data_info$phase2_vars
      for (k in seq_len(min(length(p1), length(p2)))) {
        if (p2[k] %in% rownames(qp) && p1[k] %in% colnames(qp)) {
          qp[p2[k], p1[k]] <- 1
        }
      }

      if (study == "nutrition") {
        locked_na <- c("ln_na_avg", "sbp", "hypertension", "c_age", "c_bmi",
                       "high_chol", "usborn", "female", "bkg_pr", "bkg_o",
                       "sbp_c_age", "htn_c_age")
        if ("ln_na_true" %in% rownames(qp)) {
          qp["ln_na_true", intersect(locked_na, colnames(qp))] <- 1
        }
      } else {
        cox_main <- intersect(c("HbA1c", "rs4506565", "AGE", "eGFR", "Insulin", "BMI",
                                "SEX", "INSURANCE", "RACE", "SMOKE", "T_I", "EVENT"), colnames(qp))
        for (v in intersect(p2, cox_main)) {
          qp[v, cox_main] <- 1
        }
        if ("Insulin" %in% rownames(qp)) qp["Insulin", intersect(c("AGE_TI", "AGE_EVENT"), colnames(qp))] <- 1
        if (study == "survival_oe") {
          if ("T_I" %in% rownames(qp))   qp["T_I", intersect("AGE_INS", colnames(qp))] <- 1
          if ("EVENT" %in% rownames(qp)) qp["EVENT", intersect("AGE_INS", colnames(qp))] <- 1
        }
      }
      qp[, drop_cols] <- 0
      diag(qp) <- 0

      mice_imp <- run_mice_chains(M_IMP, n_threads, function(m_sub, seed_val, verbose) {
        mice(samp, m = m_sub, seed = seed_val, print = verbose, maxit = 25,
             ls.meth = "ridge", ridge = mice_ridge,
             predictorMatrix = qp, remove.collinear = FALSE)
      })
      if (!inherits(mice_imp, "error")) {
        save(mice_imp, file = paths$out_file, compress = "xz", compression_level = 6)
        break
      }
      message(sprintf("MICE failed (%s); increasing mincor", mice_imp$message))
      mincor <- mincor + 0.05
      if (mincor > 0.95) stop("MICE failed up to mincor = 0.95")
    }

  } else if (method == "rf") {
    require_pkgs(c("mice", "ranger"))
    suppressPackageStartupMessages({
      library(mice)
      library(ranger)
    })
    cfg <- readRDS(file.path(paths$config_dir, "best_config_rf.rds"))

    samp <- read.csv(paths$samp_file) %>%
      match_types(complete_data) %>%
      mutate(across(all_of(data_info$cat_vars), as.factor),
             across(all_of(data_info$num_vars), safe_numeric))

    use_fork <- (n_threads > 1L && .Platform$OS.type == "unix" && M_IMP > 1L)
    ranger_threads <- if (use_fork) 1L else n_threads
    cat(sprintf("Running MICE-RF (m = %d, chain_cores = %d, ranger_threads = %d)\n",
                M_IMP, if (use_fork) min(M_IMP, n_threads) else 1L, ranger_threads))

    mice_imp <- run_mice_chains(M_IMP, n_threads, function(m_sub, seed_val, verbose) {
      mice(data = samp, m = m_sub, seed = seed_val, method = "rf",
           ntree = cfg$ntree, mtry = cfg$mtry,
           min.node.size = cfg$nodesize,
           sample.fraction = cfg$sampsize_ratio,
           num.threads = ranger_threads, maxit = 5,
           printFlag = verbose, remove.collinear = FALSE)
    })
    if (inherits(mice_imp, "error")) stop(mice_imp$message)
    save(mice_imp, file = paths$out_file, compress = "xz", compression_level = 6)

  } else if (method == "mixgb") {
    require_pkgs(c("mixgb"))
    suppressPackageStartupMessages(library(mixgb))
    cfg <- readRDS(file.path(paths$config_dir, "best_config_mixgb.rds"))
    xgb_params <- cfg$params
    xgb_params$nthread <- min(n_threads, 4L)
    samp <- read.csv(paths$samp_file) %>%
      match_types(complete_data) %>%
      mutate(across(all_of(data_info$cat_vars), as.factor, .names = "{.col}"),
             across(all_of(data_info$num_vars), safe_numeric, .names = "{.col}"))

    mixgb_imp <- mixgb(samp, m = M_IMP, xgb.params = xgb_params,
                       initial.fac = "sample", nrounds = cfg$nrounds)
    mixgb_imp <- lapply(mixgb_imp, function(dat) match_types(as.data.frame(dat), complete_data))
    save(mixgb_imp, file = paths$out_file, compress = "xz", compression_level = 6)

  } else {
    stop("Unknown R method: ", method)
  }

  cat(sprintf("Done %s | %s | rep %s\n", study, method, digit))
}

# ==============================================================================
# MODE 3: Retrieve all R + Python estimates and compare 5% vs 50%
# ==============================================================================
run_retrieve_and_compare <- function() {
  suppressPackageStartupMessages({
    library(dplyr)
    library(stringr)
    library(survey)
    library(survival)
    library(mice)
    library(arrow)
    library(mitools)
  })
  options(survey.lonely.psu = "certainty")

  method_mapping <- c(
    "true" = "VAL", "me" = "UNVAL", "complete_case" = "CC",
    "mice" = "MICE-PMM", "rf" = "MICE-RF", "mixgb" = "MIXGB", "raking" = "RAKING",
    "sird_bootstrap" = "SIRD_BOOTSTRAP", "sird_laplace" = "SIRD_LAPLACE",
    "tabcsdi" = "TABCSDI", "gain" = "GAIN"
  )
  norm_method <- function(x) {
    y <- toupper(as.character(x))
    y[y %in% c("SIRD_BOOTSTRAP", "SIRD")] <- "SIRD-Boot"
    y[y == "SIRD_LAPLACE"] <- "SIRD-Laplace"
    y
  }
  ids20 <- sprintf("%04d", seq_len(N_REPLICATES))

  # ---- A. Nutrition ----
  cat("\n========== Retrieving Nutrition (50% Neyman_INF) ==========\n")
  n_root <- file.path(BASE_DIR, "nutrition")
  n_out_dir <- file.path(n_root, "simulations", "results")
  dir.create(n_out_dir, recursive = TRUE, showWarnings = FALSE)
  f_sbp <- as.formula("sbp ~ ln_na_true * c_age + c_bmi + high_chol + usborn + female + bkg_pr + bkg_o")
  f_htn <- as.formula("hypertension ~ ln_na_true * c_age + c_bmi + high_chol + usborn + female + bkg_pr + bkg_o")
  f_sbp_me <- as.formula("sbp ~ ln_na_avg * c_age + c_bmi + high_chol + usborn + female + bkg_pr + bkg_o")
  f_htn_me <- as.formula("hypertension ~ ln_na_avg * c_age + c_bmi + high_chol + usborn + female + bkg_pr + bkg_o")
  vars_n <- c("Intercept", "ln_na_true", "c_age", "c_bmi", "high_chol", "usborn", "female", "bkg_pr", "bkg_o", "ln_na_true:c_age")

  n_sbp_c <- n_sbp_s <- n_sbp_ci <- list()
  n_htn_c <- n_htn_s <- n_htn_ci <- list()

  for (m in names(method_mapping)) {
    om <- unname(method_mapping[m])
    sc <- ss <- sci <- hc <- hs <- hci <- NULL
    for (i in seq_len(N_REPLICATES)) {
      digit <- sprintf("%04d", i)
      te <- new.env(); load(file.path(n_root, "data", "True", paste0(digit, ".RData")), envir = te)
      dat <- te$data
      samp_file <- file.path(n_root, "data", "Sample", "Neyman_INF", paste0(digit, ".csv"))

      if (m %in% c("true", "me")) {
        ms <- lm(if (m == "true") f_sbp else f_sbp_me, data = dat)
        mh <- glm(if (m == "true") f_htn else f_htn_me, data = dat, family = binomial)
        sc <- rbind(sc, c(coef(ms), "TRUE", om, digit)); ss <- rbind(ss, c(sqrt(diag(vcov(ms))), "TRUE", om, digit))
        sci <- rbind(sci, c(suppressMessages(confint(ms))[, 1], suppressMessages(confint(ms))[, 2], "TRUE", om, digit))
        hc <- rbind(hc, c(coef(mh), "TRUE", om, digit)); hs <- rbind(hs, c(sqrt(diag(vcov(mh))), "TRUE", om, digit))
        hci <- rbind(hci, c(suppressMessages(confint(mh))[, 1], suppressMessages(confint(mh))[, 2], "TRUE", om, digit))
      } else if (m == "complete_case") {
        s <- match_types(read.csv(samp_file), dat); s <- s[!is.na(s$ln_na_true), ]
        ms <- lm(f_sbp, data = s); mh <- glm(f_htn, data = s, family = binomial)
        sc <- rbind(sc, c(coef(ms), "NEYMAN_INF", om, digit)); ss <- rbind(ss, c(sqrt(diag(vcov(ms))), "NEYMAN_INF", om, digit))
        sci <- rbind(sci, c(suppressMessages(confint(ms))[, 1], suppressMessages(confint(ms))[, 2], "NEYMAN_INF", om, digit))
        hc <- rbind(hc, c(coef(mh), "NEYMAN_INF", om, digit)); hs <- rbind(hs, c(sqrt(diag(vcov(mh))), "NEYMAN_INF", om, digit))
        hci <- rbind(hci, c(suppressMessages(confint(mh))[, 1], suppressMessages(confint(mh))[, 2], "NEYMAN_INF", om, digit))
      } else if (m == "raking") {
        rf <- file.path(n_root, "simulations", "Neyman_INF", "raking", paste0(digit, ".RData"))
        if (!file.exists(rf)) next
        re <- new.env(); load(rf, envir = re)
        ms <- re$rakingest$sbp; mh <- re$rakingest$hypertension
        sc <- rbind(sc, c(coef(ms), "NEYMAN_INF", om, digit)); ss <- rbind(ss, c(sqrt(diag(vcov(ms))), "NEYMAN_INF", om, digit))
        sci <- rbind(sci, c(suppressMessages(confint(ms))[, 1], suppressMessages(confint(ms))[, 2], "NEYMAN_INF", om, digit))
        hc <- rbind(hc, c(coef(mh), "NEYMAN_INF", om, digit)); hs <- rbind(hs, c(sqrt(diag(vcov(mh))), "NEYMAN_INF", om, digit))
        hci <- rbind(hci, c(suppressMessages(confint(mh))[, 1], suppressMessages(confint(mh))[, 2], "NEYMAN_INF", om, digit))
      } else if (m == "gain") {
        rf <- file.path(n_root, "simulations", "Neyman_INF", "gain", paste0(digit, ".parquet"))
        if (!file.exists(rf)) next
        single <- match_types(as.data.frame(read_parquet(rf)), dat)
        ms <- lm(f_sbp, data = single)
        if (sum(unique(single$hypertension)) == 3) single$hypertension <- single$hypertension - 1
        hf <- tryCatch({
          mh <- glm(f_htn, data = single, family = binomial); ci <- suppressMessages(confint(mh))
          list(c = coef(mh), s = sqrt(diag(vcov(mh))), lo = ci[, 1], hi = ci[, 2])
        }, error = function(e) list(c = rep(NA_real_, 10L), s = rep(NA_real_, 10L), lo = rep(NA_real_, 10L), hi = rep(NA_real_, 10L)))
        sc <- rbind(sc, c(coef(ms), "NEYMAN_INF", om, digit)); ss <- rbind(ss, c(sqrt(diag(vcov(ms))), "NEYMAN_INF", om, digit))
        sci <- rbind(sci, c(suppressMessages(confint(ms))[, 1], suppressMessages(confint(ms))[, 2], "NEYMAN_INF", om, digit))
        hc <- rbind(hc, c(hf$c, "NEYMAN_INF", om, digit)); hs <- rbind(hs, c(hf$s, "NEYMAN_INF", om, digit))
        hci <- rbind(hci, c(hf$lo, hf$hi, "NEYMAN_INF", om, digit))
      } else {
        if (m %in% c("sird_bootstrap", "sird_laplace", "tabcsdi")) {
          rf <- file.path(n_root, "simulations", "Neyman_INF", m, paste0(digit, ".parquet"))
          if (!file.exists(rf)) next
          imp_list <- lapply(read_parquet(rf) %>% group_split(imp_id), function(d) match_types(as.data.frame(d %>% select(-imp_id)), dat))
        } else {
          rf <- file.path(n_root, "simulations", "Neyman_INF", m, paste0(digit, ".RData"))
          if (!file.exists(rf)) next
          re <- new.env(); load(rf, envir = re)
          obj <- re[[ls(re)[1]]]
          imp_list <- if (m %in% c("mice", "rf")) lapply(mice::complete(obj, "all"), function(d) match_types(d, dat))
                      else lapply(obj, function(d) match_types(as.data.frame(d), dat))
        }
        ms <- lapply(imp_list, function(d) lm(f_sbp, data = d))
        mh <- lapply(imp_list, function(d) {
          if (sum(unique(d$hypertension)) == 3) d$hypertension <- d$hypertension - 1
          glm(f_htn, data = d, family = binomial)
        })
        capture.output(ps <- summary(MIcombine(ms)), file = nullfile())
        capture.output(ph <- summary(MIcombine(mh)), file = nullfile())
        sc <- rbind(sc, c(ps$results, "NEYMAN_INF", om, digit)); ss <- rbind(ss, c(ps$se, "NEYMAN_INF", om, digit))
        sci <- rbind(sci, c(ps$`(lower`, ps$`upper)`, "NEYMAN_INF", om, digit))
        hc <- rbind(hc, c(ph$results, "NEYMAN_INF", om, digit)); hs <- rbind(hs, c(ph$se, "NEYMAN_INF", om, digit))
        hci <- rbind(hci, c(ph$`(lower`, ph$`upper)`, "NEYMAN_INF", om, digit))
      }
    }
    if (!is.null(sc)) {
      n_sbp_c[[om]] <- setNames(as.data.frame(sc, stringsAsFactors = FALSE), c(vars_n, "Design", "Method", "ID"))
      n_sbp_s[[om]] <- setNames(as.data.frame(ss, stringsAsFactors = FALSE), c(vars_n, "Design", "Method", "ID"))
      n_sbp_ci[[om]] <- setNames(as.data.frame(sci, stringsAsFactors = FALSE), c(paste0(vars_n, ".lower"), paste0(vars_n, ".upper"), "Design", "Method", "ID"))
      n_htn_c[[om]] <- setNames(as.data.frame(hc, stringsAsFactors = FALSE), c(vars_n, "Design", "Method", "ID"))
      n_htn_s[[om]] <- setNames(as.data.frame(hs, stringsAsFactors = FALSE), c(vars_n, "Design", "Method", "ID"))
      n_htn_ci[[om]] <- setNames(as.data.frame(hci, stringsAsFactors = FALSE), c(paste0(vars_n, ".lower"), paste0(vars_n, ".upper"), "Design", "Method", "ID"))
      cat(sprintf("  Nutrition %-14s: %d reps\n", om, nrow(n_sbp_c[[om]])))
    }
  }
  combined_resultCoeff_SBP <- do.call(rbind, n_sbp_c); rownames(combined_resultCoeff_SBP) <- NULL
  combined_resultStdError_SBP <- do.call(rbind, n_sbp_s); rownames(combined_resultStdError_SBP) <- NULL
  combined_resultCI_SBP <- do.call(rbind, n_sbp_ci); rownames(combined_resultCI_SBP) <- NULL
  combined_resultCoeff_HTN <- do.call(rbind, n_htn_c); rownames(combined_resultCoeff_HTN) <- NULL
  combined_resultStdError_HTN <- do.call(rbind, n_htn_s); rownames(combined_resultStdError_HTN) <- NULL
  combined_resultCI_HTN <- do.call(rbind, n_htn_ci); rownames(combined_resultCI_HTN) <- NULL
  save(combined_resultCoeff_SBP, combined_resultCI_SBP, combined_resultStdError_SBP,
       combined_resultCoeff_HTN, combined_resultCI_HTN, combined_resultStdError_HTN,
       file = file.path(n_out_dir, "results_COMBINED.RData"))

  # Nutrition 5% vs 50% comparison (interaction effect only)
  truth_n <- list(SBP = c("ln_na_true:c_age" = 0.15),
                  HTN = c("ln_na_true:c_age" = 0.005))
  sum_n <- function(cdf, sdf, cidf, mod, tag, ids = NULL) {
    if (is.null(cdf)) return(NULL)
    cdf$Method <- norm_method(cdf$Method); sdf$Method <- norm_method(sdf$Method); cidf$Method <- norm_method(cidf$Method)
    kp <- toupper(cdf$Design) == "NEYMAN_INF" & (if (is.null(ids)) TRUE else cdf$ID %in% ids)
    cdf <- cdf[kp, , drop = FALSE]; sdf <- sdf[kp, , drop = FALSE]; cidf <- cidf[kp, , drop = FALSE]
    rows <- list()
    for (v in names(truth_n[[mod]])) {
      tr <- truth_n[[mod]][[v]]
      for (mm in unique(cdf$Method)) {
        ix <- which(cdf$Method == mm)
        est <- suppressWarnings(as.numeric(cdf[[v]][ix])); se <- suppressWarnings(as.numeric(sdf[[v]][ix]))
        lo <- suppressWarnings(as.numeric(cidf[[paste0(v, ".lower")]][ix])); hi <- suppressWarnings(as.numeric(cidf[[paste0(v, ".upper")]][ix]))
        ok <- is.finite(est); if (!any(ok)) next
        pb <- mean((est[ok] - tr) / tr * 100)
        rows[[length(rows) + 1L]] <- data.frame(
          Setting = tag, Model = mod, Term = v, Method = mm, N_Rep = sum(ok),
          Pct_Bias = pb, Abs_Pct_Bias = abs(pb), Mean_SE = mean(se[ok], na.rm = TRUE),
          Emp_SD = if (sum(ok) > 1L) sd(est[ok]) else NA_real_,
          Nom_Cov = mean(tr >= lo[ok] & tr <= hi[ok], na.rm = TRUE), stringsAsFactors = FALSE
        )
      }
    }
    do.call(rbind, rows)
  }
  n_cmp <- list(
    sum_n(combined_resultCoeff_SBP, combined_resultStdError_SBP, combined_resultCI_SBP, "SBP", "50pct_20rep", ids20),
    sum_n(combined_resultCoeff_HTN, combined_resultStdError_HTN, combined_resultCI_HTN, "HTN", "50pct_20rep", ids20)
  )
  arch_n <- file.path(BASE_DIR, "..", "nutrition", "simulations", "results", "results_COMBINED.RData")
  if (file.exists(arch_n)) {
    e05 <- new.env(); load(arch_n, envir = e05)
    n_cmp[[3]] <- sum_n(e05$combined_resultCoeff_SBP, e05$combined_resultStdError_SBP, e05$combined_resultCI_SBP, "SBP", "5pct_same20rep", ids20)
    n_cmp[[4]] <- sum_n(e05$combined_resultCoeff_HTN, e05$combined_resultStdError_HTN, e05$combined_resultCI_HTN, "HTN", "5pct_same20rep", ids20)
    n_cmp[[5]] <- sum_n(e05$combined_resultCoeff_SBP, e05$combined_resultStdError_SBP, e05$combined_resultCI_SBP, "SBP", "5pct_all500", NULL)
    n_cmp[[6]] <- sum_n(e05$combined_resultCoeff_HTN, e05$combined_resultStdError_HTN, e05$combined_resultCI_HTN, "HTN", "5pct_all500", NULL)
  }
  n_cmp_df <- do.call(rbind, n_cmp)
  write.csv(n_cmp_df, file.path(n_out_dir, "comparison_5pct_vs_50pct.csv"), row.names = FALSE)

  # ---- B. Survival (SampleE) ----
  cat("\n========== Retrieving Survival (50% Neyman: SampleE) ==========\n")
  s_root <- file.path(BASE_DIR, "survival")
  s_out_dir <- file.path(s_root, "simulations", "results")
  dir.create(s_out_dir, recursive = TRUE, showWarnings = FALSE)
  f_surv <- as.formula(
    "Surv(T_I, EVENT) ~ I((HbA1c - 50) / 5) + rs4506565 + I((AGE - 60) / 5) +
     I((eGFR - 75) / 10) + I((Insulin - 15) / 2) + I((BMI - 28) / 2) +
     SEX + INSURANCE + RACE + SMOKE + I((AGE - 60) / 5):I((Insulin - 15) / 2)")
  me_rhs <- paste("I((HbA1c_STAR - 50) / 5) + rs4506565_STAR + I((AGE - 60) / 5) +",
                  "I((eGFR_STAR - 75) / 10) + I((Insulin_STAR - 15) / 2) + I((BMI_STAR - 28) / 2) +",
                  "SEX + INSURANCE + RACE + SMOKE_STAR + I((AGE - 60) / 5):I((Insulin_STAR - 15) / 2)")
  f_me_oe <- as.formula(paste("Surv(T_I_STAR, EVENT_STAR) ~", me_rhs))
  f_me_e  <- as.formula(paste("Surv(T_I, EVENT) ~", me_rhs))
  vars_s <- c("HbA1c", "rs4506565 1", "rs4506565 2", "Age", "eGFR", "Insulin", "BMI",
              "Sex TRUE", "Insurance TRUE", "Race AFR", "Race AMR", "Race SAS", "Race EAS",
              "Smoke 2", "Smoke 3", "Age:Insulin")

  surv_store <- list()
  for (st in c("SampleE")) {
    lc <- ls_ <- lci <- list()
    for (m in names(method_mapping)) {
      om <- unname(method_mapping[m])
      rc <- rs <- rci <- NULL
      for (i in seq_len(N_REPLICATES)) {
        digit <- sprintf("%04d", i)
        te <- new.env(); load(file.path(s_root, "data", "True", paste0(digit, ".RData")), envir = te)
        dat <- te$data
        samp_file <- file.path(s_root, "data", st, "Neyman", paste0(digit, ".csv"))

        if (m == "true") {
          cm <- coxph(f_surv, data = dat)
          rc <- rbind(rc, c(exp(coef(cm)), om, om, digit)); rs <- rbind(rs, c(sqrt(diag(vcov(cm))), om, om, digit))
          rci <- rbind(rci, c(exp(confint(cm)[, 1]), exp(confint(cm)[, 2]), om, om, digit))
        } else if (m == "me") {
          cm <- coxph(if (st == "SampleOE") f_me_oe else f_me_e, data = dat)
          rc <- rbind(rc, c(exp(coef(cm)), om, om, digit)); rs <- rbind(rs, c(sqrt(diag(vcov(cm))), om, om, digit))
          rci <- rbind(rci, c(exp(confint(cm)[, 1]), exp(confint(cm)[, 2]), om, om, digit))
        } else if (m == "complete_case") {
          s <- match_types(read.csv(samp_file), dat)
          cm <- coxph(f_surv, data = s)
          rc <- rbind(rc, c(exp(coef(cm)), "NEYMAN", om, digit)); rs <- rbind(rs, c(sqrt(diag(vcov(cm))), "NEYMAN", om, digit))
          rci <- rbind(rci, c(exp(confint(cm)[, 1]), exp(confint(cm)[, 2]), "NEYMAN", om, digit))
        } else if (m == "raking") {
          rf <- file.path(s_root, "simulations", st, "Neyman", "raking", paste0(digit, ".RData"))
          if (!file.exists(rf)) next
          re <- new.env(); load(rf, envir = re); cm <- re$rakingest
          rc <- rbind(rc, c(exp(coef(cm)), "NEYMAN", om, digit)); rs <- rbind(rs, c(sqrt(diag(vcov(cm))), "NEYMAN", om, digit))
          rci <- rbind(rci, c(exp(confint(cm))[, 1], exp(confint(cm))[, 2], "NEYMAN", om, digit))
        } else if (m == "gain") {
          rf <- file.path(s_root, "simulations", st, "Neyman", "gain", paste0(digit, ".parquet"))
          if (!file.exists(rf)) next
          single <- match_types(as.data.frame(read_parquet(rf)), dat)
          cm <- tryCatch(coxph(f_surv, data = single), error = function(e) NULL)
          if (is.null(cm)) next
          rc <- rbind(rc, c(exp(coef(cm)), "NEYMAN", om, digit)); rs <- rbind(rs, c(sqrt(diag(vcov(cm))), "NEYMAN", om, digit))
          rci <- rbind(rci, c(exp(confint(cm)[, 1]), exp(confint(cm)[, 2]), "NEYMAN", om, digit))
        } else {
          if (m %in% c("sird_bootstrap", "sird_laplace", "tabcsdi")) {
            rf <- file.path(s_root, "simulations", st, "Neyman", m, paste0(digit, ".parquet"))
            if (!file.exists(rf)) next
            imp_list <- lapply(read_parquet(rf) %>% group_split(imp_id), function(d) match_types(as.data.frame(d %>% select(-imp_id)), dat))
          } else {
            rf <- file.path(s_root, "simulations", st, "Neyman", m, paste0(digit, ".RData"))
            if (!file.exists(rf)) next
            re <- new.env(); load(rf, envir = re); obj <- re[[ls(re)[1]]]
            imp_list <- if (m %in% c("mice", "rf")) lapply(mice::complete(obj, "all"), function(d) match_types(d, dat))
                        else lapply(obj, function(d) match_types(as.data.frame(d), dat))
          }
          mods <- lapply(imp_list, function(d) coxph(f_surv, data = d))
          capture.output(ps <- summary(MIcombine(mods)), file = nullfile())
          rc <- rbind(rc, c(exp(ps$results), "NEYMAN", om, digit)); rs <- rbind(rs, c(ps$se, "NEYMAN", om, digit))
          rci <- rbind(rci, c(exp(ps$`(lower`), exp(ps$`upper)`), "NEYMAN", om, digit))
        }
      }
      if (!is.null(rc)) {
        lc[[om]] <- setNames(as.data.frame(rc, stringsAsFactors = FALSE), c(vars_s, "Design", "Method", "ID"))
        ls_[[om]] <- setNames(as.data.frame(rs, stringsAsFactors = FALSE), c(vars_s, "Design", "Method", "ID"))
        lci[[om]] <- setNames(as.data.frame(rci, stringsAsFactors = FALSE), c(paste0(vars_s, ".lower"), paste0(vars_s, ".upper"), "Design", "Method", "ID"))
        cat(sprintf("  Survival %-8s %-14s: %d reps\n", st, om, nrow(lc[[om]])))
      }
    }
    surv_store[[paste0("combined_resultCoeff_", st)]] <- { d <- do.call(rbind, lc); if (!is.null(d)) rownames(d) <- NULL; d }
    surv_store[[paste0("combined_resultStdError_", st)]] <- { d <- do.call(rbind, ls_); if (!is.null(d)) rownames(d) <- NULL; d }
    surv_store[[paste0("combined_resultCI_", st)]] <- { d <- do.call(rbind, lci); if (!is.null(d)) rownames(d) <- NULL; d }
  }
  save(list = names(surv_store), envir = list2env(surv_store), file = file.path(s_out_dir, "results_COMBINED.RData"))

  # Survival 5% vs 50% comparison (interaction effect only, log-HR scale)
  focus_s <- c("Age:Insulin")
  sum_s <- function(cdf, sdf, cidf, st, tag, ids = NULL) {
    if (is.null(cdf)) return(NULL)
    cdf$Method <- norm_method(cdf$Method); sdf$Method <- norm_method(sdf$Method); cidf$Method <- norm_method(cidf$Method)
    vr <- cdf[cdf$Method == "VAL" & (if (is.null(ids)) TRUE else cdf$ID %in% ids), , drop = FALSE]
    tr_vec <- setNames(vapply(focus_s, function(v) {
      x <- suppressWarnings(as.numeric(vr[[v]]))
      mean(log(x[is.finite(x) & x > 0]), na.rm = TRUE)
    }, numeric(1)), focus_s)
    kp <- toupper(cdf$Design) == "NEYMAN" & (if (is.null(ids)) TRUE else cdf$ID %in% ids)
    cdf <- cdf[kp, , drop = FALSE]; sdf <- sdf[kp, , drop = FALSE]; cidf <- cidf[kp, , drop = FALSE]
    z <- qnorm(0.975)
    rows <- list()
    for (v in focus_s) {
      tr <- tr_vec[[v]]
      for (mm in unique(cdf$Method)) {
        ix <- which(cdf$Method == mm)
        est_raw <- suppressWarnings(as.numeric(cdf[[v]][ix])); se <- suppressWarnings(as.numeric(sdf[[v]][ix]))
        lo_raw <- suppressWarnings(as.numeric(cidf[[paste0(v, ".lower")]][ix])); hi_raw <- suppressWarnings(as.numeric(cidf[[paste0(v, ".upper")]][ix]))
        ok <- is.finite(est_raw) & est_raw > 0; if (!any(ok)) next
        est <- log(est_raw[ok]); se_ok <- se[ok]
        lo <- ifelse(lo_raw[ok] > 0, log(lo_raw[ok]), NA_real_)
        hi <- ifelse(hi_raw[ok] > 0, log(hi_raw[ok]), NA_real_)
        pb <- mean((est - tr) / tr * 100)
        emp_sd <- if (length(est) > 1L) sd(est) else NA_real_
        mb <- mean(est) - tr
        rows[[length(rows) + 1L]] <- data.frame(
          Setting = tag, SampleType = st, Term = v, Method = mm, N_Rep = length(est),
          Pct_Bias = pb, Abs_Pct_Bias = abs(pb),
          Rel_RMSE = sqrt(mean((est - tr)^2)) / abs(tr) * 100,
          Mean_LogSE = mean(se_ok, na.rm = TRUE),
          Emp_LogSD = emp_sd,
          Nom_Cov = mean(tr >= lo & tr <= hi, na.rm = TRUE),
          Orc_Cov_Emp = if (is.finite(emp_sd)) mean(tr >= est - z * emp_sd & tr <= est + z * emp_sd) else NA_real_,
          Orc_Cov_BC = mean(tr >= (est - mb) - z * se_ok & tr <= (est - mb) + z * se_ok, na.rm = TRUE),
          stringsAsFactors = FALSE
        )
      }
    }
    do.call(rbind, rows)
  }
  s_cmp <- list()
  arch_s <- file.path(BASE_DIR, "..", "survival", "simulations", "results", "results_COMBINED.RData")
  e05s <- if (file.exists(arch_s)) { e <- new.env(); load(arch_s, envir = e); e } else NULL
  for (st in c("SampleE")) {
    s_cmp[[length(s_cmp) + 1L]] <- sum_s(surv_store[[paste0("combined_resultCoeff_", st)]],
                                         surv_store[[paste0("combined_resultStdError_", st)]],
                                         surv_store[[paste0("combined_resultCI_", st)]], st, "50pct_20rep", ids20)
    if (!is.null(e05s)) {
      s_cmp[[length(s_cmp) + 1L]] <- sum_s(e05s[[paste0("combined_resultCoeff_", st)]],
                                           e05s[[paste0("combined_resultStdError_", st)]],
                                           e05s[[paste0("combined_resultCI_", st)]], st, "5pct_same20rep", ids20)
      s_cmp[[length(s_cmp) + 1L]] <- sum_s(e05s[[paste0("combined_resultCoeff_", st)]],
                                           e05s[[paste0("combined_resultStdError_", st)]],
                                           e05s[[paste0("combined_resultCI_", st)]], st, "5pct_all500", NULL)
    }
  }
  s_cmp_df <- do.call(rbind, s_cmp)
  write.csv(s_cmp_df, file.path(s_out_dir, "comparison_5pct_vs_50pct.csv"), row.names = FALSE)

  cat("\n=== Nutrition Interaction (ln_na_true:c_age) ===\n")
  print(n_cmp_df[n_cmp_df$Term == "ln_na_true:c_age", ], row.names = FALSE)
  cat("\n=== Survival Interaction (Age:Insulin) ===\n")
  print(s_cmp_df[s_cmp_df$Term == "Age:Insulin", ], row.names = FALSE)
}

# ==============================================================================
# Entry point
# ==============================================================================
opts <- parse_cli(commandArgs(trailingOnly = TRUE))
if (opts$mode == "sample") {
  run_sample_generation()
} else if (opts$mode == "retrieve") {
  run_retrieve_and_compare()
} else if (opts$mode == "run") {
  if (!is.na(opts$task_id)) {
    spec <- decode_task_id(opts$task_id)
  } else {
    if (is.na(opts$study) || is.na(opts$method) || is.na(opts$rep)) {
      stop("Provide --task_id <1..160> OR all three of --study, --method, --rep.")
    }
    spec <- list(study = opts$study, method = opts$method, rep = opts$rep)
  }
  run_single_task(spec$study, spec$method, spec$rep, dry_run = opts$dry_run)
} else {
  stop("Unknown --mode: ", opts$mode)
}
