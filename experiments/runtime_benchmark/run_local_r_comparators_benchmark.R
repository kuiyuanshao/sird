# Controlled local runtime benchmark for R comparators:
#   - MIXGB: CPU (8 threads) and CUDA (if R xgboost build supports CUDA)
#   - MICE-PMM: single-core mice() vs 8-core futuremice(n.core = 8)
#   - MICE-RF: official 8-thread mice(num.threads = 8) vs 8-core cross-chain futuremice(n.core = 8, num.threads = 1)
#
# Runs strictly one benchmark case at a time with incremental CSV/JSON saving.

# Parse CLI flags: --methods=mixgb,mice_pmm,mice_rf --settings=nutrition,vccc,survival --modes=all --force=false --gpu_lib=
parse_args <- function() {
  raw <- commandArgs(trailingOnly = TRUE)
  out <- list(
    methods  = c("mixgb", "mice_pmm", "mice_rf"),
    settings = c("nutrition", "vccc", "survival"),
    modes    = "all",
    force    = FALSE,
    gpu_lib  = ""
  )
  for (a in raw) {
    if (grepl("^--methods=", a))  out$methods  <- strsplit(sub("^--methods=", "", a), ",", fixed = TRUE)[[1]]
    if (grepl("^--settings=", a)) out$settings <- strsplit(sub("^--settings=", "", a), ",", fixed = TRUE)[[1]]
    if (grepl("^--modes=", a))    out$modes    <- strsplit(sub("^--modes=", "", a), ",", fixed = TRUE)[[1]]
    if (grepl("^--force=", a))    out$force    <- tolower(sub("^--force=", "", a)) %in% c("true", "1", "yes")
    if (grepl("^--gpu_lib=", a))  out$gpu_lib  <- sub("^--gpu_lib=", "", a)
  }
  out
}

args <- parse_args()
if (nzchar(args$gpu_lib)) {
  .libPaths(c(args$gpu_lib, .libPaths()))
}

suppressPackageStartupMessages({
  library(dplyr)
  library(stringr)
  library(mice)
  library(xgboost)
  library(mixgb)
  library(future)
  library(ranger)
})

has_jsonlite <- requireNamespace("jsonlite", quietly = TRUE)

BENCH_DIR <- "F:/sird/experiments/runtime_benchmark"
EXP_ROOT  <- "F:/sird/experiments"
CSV_PATH  <- file.path(BENCH_DIR, "runtime_r_comparators_results.csv")
JSON_PATH <- file.path(BENCH_DIR, "runtime_r_comparators_results.json")

get_cpu_model <- function() {
  out <- tryCatch(
    system2("powershell", c("-NoProfile", "-Command",
      "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name).Trim()"),
      stdout = TRUE, stderr = FALSE),
    error = function(e) character(0)
  )
  if (length(out) > 0 && nzchar(trimws(out[1]))) trimws(out[1]) else Sys.info()[["machine"]]
}

get_gpu_model <- function() {
  out <- tryCatch(
    system2("nvidia-smi", c("--query-gpu=name", "--format=csv,noheader"), stdout = TRUE, stderr = FALSE),
    error = function(e) character(0)
  )
  if (length(out) > 0 && nzchar(trimws(out[1]))) trimws(out[1]) else NA_character_
}

check_xgb_cuda <- function(gpu_lib = "") {
  ver <- packageVersion("xgboost")
  if (ver < "2.0.0") {
    ok <- tryCatch({
      d <- xgboost::xgb.DMatrix(matrix(rnorm(400), 100, 4), label = rnorm(100))
      m <- xgboost::xgb.train(
        params = list(objective = "reg:squarederror", tree_method = "gpu_hist", gpu_id = 0),
        data = d, nrounds = 2, verbose = 0
      )
      !is.null(m)
    }, error = function(e) FALSE)
    return(isTRUE(ok))
  }
  res <- tryCatch({
    out <- system2(
      file.path(R.home("bin"), "Rscript.exe"),
      c("--vanilla", "-e",
        "x<-matrix(rnorm(400),100,4);d<-xgboost::xgb.DMatrix(x,label=rnorm(100));xgboost::xgb.train(list(objective='reg:squarederror',tree_method='hist',device='cuda'),d,nrounds=2,verbose=0)"),
      stdout = TRUE, stderr = TRUE
    )
    !any(grepl("Device is changed from GPU to CPU|not compiled with CUDA|CUDA|failed", out, ignore.case = TRUE))
  }, error = function(e) FALSE)
  isTRUE(res)
}

load_existing <- function() {
  if (!file.exists(CSV_PATH)) return(data.frame())
  read.csv(CSV_PATH, stringsAsFactors = FALSE)
}

save_all <- function(df, hw_meta) {
  dir.create(BENCH_DIR, recursive = TRUE, showWarnings = FALSE)
  write.csv(df, CSV_PATH, row.names = FALSE)
  if (has_jsonlite) {
    payload <- list(
      benchmark_description = paste(
        "Single-replicate (SRS 0001.csv; SampleOE for survival, m=20) controlled local",
        "runtime benchmark for R comparators (MIXGB, MICE-PMM, MICE-RF)."
      ),
      updated_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
      hardware = hw_meta,
      results = df
    )
    jsonlite::write_json(payload, JSON_PATH, pretty = TRUE, auto_unbox = TRUE, na = "null")
  }
}

load_setting_data <- function(setting) {
  exp_dir <- file.path(EXP_ROOT, setting)
  env <- new.env(parent = globalenv())
  old_wd <- getwd()
  on.exit(setwd(old_wd), add = TRUE)
  setwd(exp_dir)
  sys.source("00_utils_functions.R", envir = env)

  if (setting == "nutrition") {
    e_true <- new.env()
    load("./data/True/0001.RData", envir = e_true)
    complete_data <- e_true$data
    data_path <- normalizePath("./data/Sample/SRS/0001.csv", winslash = "/")
    variant <- "SRS/0001.csv"
    data_info <- env$DATA_INFOS$srs
  } else if (setting == "survival") {
    e_true <- new.env()
    load("./data/True/0001.RData", envir = e_true)
    complete_data <- e_true$data
    data_path <- normalizePath("./data/SampleOE/SRS/0001.csv", winslash = "/")
    variant <- "SampleOE/SRS/0001.csv"
    data_info <- env$DATA_INFOS$SampleOE$srs
  } else if (setting == "vccc") {
    complete_data <- read.csv("./data/data.csv")
    data_path <- normalizePath("./data/Sample/SRS/0001.csv", winslash = "/")
    variant <- "SRS/0001.csv"
    data_info <- env$DATA_INFOS$srs
  } else {
    stop("Unknown setting: ", setting)
  }

  samp <- read.csv(data_path) %>%
    env$match_types(complete_data) %>%
    mutate(across(all_of(data_info$cat_vars), as.factor),
           across(all_of(data_info$num_vars), env$safe_numeric))

  list(
    setting = setting,
    variant = variant,
    data_path = data_path,
    config_dir = normalizePath("./data/Config", winslash = "/"),
    data_info = data_info,
    samp = samp,
    complete_data = complete_data
  )
}

prep_mice_pmm_dat <- function(setting, samp) {
  dat <- samp
  if (setting == "nutrition") {
    dat$sbp_c_age <- as.numeric(dat$sbp) * as.numeric(dat$c_age)
    dat$htn_c_age <- as.numeric(as.character(dat$hypertension)) * as.numeric(dat$c_age)
  } else if (setting == "survival") {
    dat$AGE_INS   <- as.numeric(dat$AGE) * as.numeric(dat$Insulin)
    dat$AGE_TI    <- as.numeric(dat$AGE) * as.numeric(dat$T_I)
    dat$AGE_EVENT <- as.numeric(dat$AGE) * as.numeric(as.character(dat$EVENT))
  }
  dat
}

build_mice_pmm_qp <- function(setting, dat, mincor, data_info) {
  qp <- quickpred(dat, mincor = mincor)
  id_cols <- intersect(c("X", "id", "ID", "idx", "CFAR_PID", "R"), colnames(qp))
  const_cols <- colnames(dat)[vapply(dat, function(x) length(unique(x[!is.na(x)])) <= 1L, logical(1))]
  drop_cols <- unique(c(id_cols, const_cols))

  p1 <- data_info$phase1_vars
  p2 <- data_info$phase2_vars
  for (k in seq_len(min(length(p1), length(p2)))) {
    if (p2[k] %in% rownames(qp) && p1[k] %in% colnames(qp)) {
      qp[p2[k], p1[k]] <- 1
    }
  }

  if (setting == "nutrition") {
    locked_na <- c("ln_na_avg", "sbp", "hypertension", "c_age", "c_bmi",
                   "high_chol", "usborn", "female", "bkg_pr", "bkg_o",
                   "sbp_c_age", "htn_c_age")
    if ("ln_na_true" %in% rownames(qp)) {
      qp["ln_na_true", intersect(locked_na, colnames(qp))] <- 1
    }
  } else if (setting == "survival") {
    cox_main <- intersect(c("HbA1c", "rs4506565", "AGE", "eGFR", "Insulin", "BMI",
                            "SEX", "INSURANCE", "RACE", "SMOKE", "T_I", "EVENT"), colnames(qp))
    for (v in intersect(p2, cox_main)) {
      qp[v, cox_main] <- 1
    }
    if ("Insulin" %in% rownames(qp)) qp["Insulin", intersect(c("AGE_TI", "AGE_EVENT"), colnames(qp))] <- 1
    if ("T_I" %in% rownames(qp))     qp["T_I", intersect("AGE_INS", colnames(qp))] <- 1
    if ("EVENT" %in% rownames(qp))   qp["EVENT", intersect("AGE_INS", colnames(qp))] <- 1
  } else if (setting == "vccc") {
    vccc_main <- intersect(c("VL_COUNT_BSL_LOG_v", "CD4_COUNT_BSL_sqrt_v",
                             "CD4_COUNT_1Y_sqrt_v", "SEX", "AGE_AT_MED_START_v",
                             "YEAR_OF_ENROLLMENT", "ANY_OI_v"), colnames(qp))
    for (v in intersect(p2, vccc_main)) {
      qp[v, vccc_main] <- 1
    }
  }
  qp[, drop_cols] <- 0
  diag(qp) <- 0
  qp
}

run_case <- function(ds, method, mode, hw_meta, xgb_cuda_ok) {
  gc(verbose = FALSE)
  future::plan(future::sequential)

  cfg <- if (method %in% c("mixgb", "mixgb_xgb172")) {
    readRDS(file.path(ds$config_dir, "best_config_mixgb.rds"))
  } else if (method == "mice_pmm") {
    list(mincor = 0.1, ridge = 1e-5)
  } else {
    readRDS(file.path(ds$config_dir, "best_config_rf.rds"))
  }

  cat(sprintf("\n[START] setting=%s (%s) | method=%s | mode=%s\n",
              ds$setting, ds$variant, method, mode))
  flush.console()

  device <- "cpu"
  hw_label <- hw_meta$cpu_model
  n_workers <- 1L
  n_threads <- 1L
  mincor_used <- NA_real_
  status <- "ok"
  notes <- ""
  elapsed_s <- NA_real_

  if (method %in% c("mixgb", "mixgb_xgb172")) {
    prms <- cfg$params
    xgb_ver <- as.character(packageVersion("xgboost"))
    mix_ver <- as.character(packageVersion("mixgb"))
    notes <- sprintf("mixgb %s + xgboost %s", mix_ver, xgb_ver)
    if (mode == "cpu_1t") {
      device <- "cpu"
      n_workers <- 1L
      n_threads <- 1L
      prms$nthread <- 1L
      prms$tree_method <- "hist"
      tm <- system.time({
        imp <- mixgb(ds$samp, m = 20, xgb.params = prms,
                     initial.fac = "sample", nrounds = cfg$nrounds)
      })
      elapsed_s <- as.numeric(tm[["elapsed"]])
      rm(imp)
    } else if (mode == "cpu_8t") {
      device <- "cpu"
      n_workers <- 1L
      n_threads <- 8L
      prms$nthread <- 8L
      prms$tree_method <- "hist"
      tm <- system.time({
        imp <- mixgb(ds$samp, m = 20, xgb.params = prms,
                     initial.fac = "sample", nrounds = cfg$nrounds)
      })
      elapsed_s <- as.numeric(tm[["elapsed"]])
      rm(imp)
    } else if (mode == "cuda") {
      device <- "cuda"
      hw_label <- hw_meta$gpu_model
      n_workers <- 1L
      n_threads <- 1L
      if (!xgb_cuda_ok) {
        status <- "unsupported"
        notes <- sprintf("Installed R xgboost %s binary is CPU-only", xgb_ver)
      } else {
        if (packageVersion("xgboost") < "2.0.0") {
          prms$tree_method <- "gpu_hist"
          prms$gpu_id <- 0L
          prms$predictor <- "gpu_predictor"
          prms$nthread <- 1L
        } else {
          prms$device <- "cuda"
          prms$tree_method <- "hist"
          prms$nthread <- 8L
        }
        res_try <- tryCatch({
          tm <- system.time({
            imp <- mixgb(ds$samp, m = 20, xgb.params = prms,
                         initial.fac = "sample", nrounds = cfg$nrounds)
          })
          rm(imp)
          list(ok = TRUE, elapsed = as.numeric(tm[["elapsed"]]), msg = "")
        }, error = function(e) {
          list(ok = FALSE, elapsed = NA_real_, msg = conditionMessage(e))
        })
        if (res_try$ok) {
          elapsed_s <- res_try$elapsed
        } else {
          status <- "error"
          notes <- res_try$msg
        }
      }
    }
  } else if (method == "mice_pmm") {
    dat <- prep_mice_pmm_dat(ds$setting, ds$samp)
    mincor <- as.numeric(cfg$mincor)
    ridge  <- as.numeric(cfg$ridge)
    if (mode == "cpu_1core") {
      n_workers <- 1L
      n_threads <- 1L
      repeat {
        qp <- build_mice_pmm_qp(ds$setting, dat, mincor, ds$data_info)
        tm <- system.time({
          imp <- tryCatch(
            mice(dat, m = 20, printFlag = FALSE, maxit = 25,
                 predictorMatrix = qp, ls.meth = "ridge", ridge = ridge,
                 remove.collinear = FALSE),
            error = identity
          )
        })
        if (!inherits(imp, "error")) {
          elapsed_s <- as.numeric(tm[["elapsed"]])
          mincor_used <- mincor
          rm(imp)
          break
        }
        cat(sprintf("  [RETRY] mice_pmm mincor=%.3f failed: %s\n", mincor, imp$message))
        flush.console()
        mincor <- mincor + 0.05
        if (mincor > 0.95) { status <- "error"; notes <- imp$message; break }
      }
    } else if (mode == "cpu_8core") {
      n_workers <- 8L
      n_threads <- 1L
      repeat {
        qp <- build_mice_pmm_qp(ds$setting, dat, mincor, ds$data_info)
        tm <- system.time({
          imp <- tryCatch(
            futuremice(dat, m = 20, n.core = 8, parallelseed = 123,
                       future.plan = "multisession",
                       maxit = 25, predictorMatrix = qp,
                       ls.meth = "ridge", ridge = ridge,
                       remove.collinear = FALSE),
            error = identity
          )
        })
        future::plan(future::sequential)
        if (!inherits(imp, "error")) {
          elapsed_s <- as.numeric(tm[["elapsed"]])
          mincor_used <- mincor
          rm(imp)
          break
        }
        cat(sprintf("  [RETRY] futuremice_pmm mincor=%.3f failed: %s\n", mincor, imp$message))
        flush.console()
        mincor <- mincor + 0.05
        if (mincor > 0.95) { status <- "error"; notes <- imp$message; break }
      }
    }
  } else if (method == "mice_rf") {
    if (mode == "cpu_8t_official") {
      n_workers <- 1L
      n_threads <- 8L
      tm <- system.time({
        imp <- mice(
          data = ds$samp, m = 20, method = "rf",
          ntree = as.numeric(cfg$ntree),
          mtry = as.numeric(cfg$mtry),
          min.node.size = as.numeric(cfg$nodesize),
          sample.fraction = as.numeric(cfg$sampsize_ratio),
          num.threads = 8, maxit = 5,
          printFlag = FALSE, remove.collinear = FALSE
        )
      })
      elapsed_s <- as.numeric(tm[["elapsed"]])
      rm(imp)
    } else if (mode == "cpu_8core_chains") {
      n_workers <- 8L
      n_threads <- 1L
      tm <- system.time({
        imp <- futuremice(
          data = ds$samp, m = 20, n.core = 8, parallelseed = 123,
          future.plan = "multisession",
          method = "rf",
          ntree = as.numeric(cfg$ntree),
          mtry = as.numeric(cfg$mtry),
          min.node.size = as.numeric(cfg$nodesize),
          sample.fraction = as.numeric(cfg$sampsize_ratio),
          num.threads = 1, maxit = 5,
          remove.collinear = FALSE
        )
      })
      future::plan(future::sequential)
      elapsed_s <- as.numeric(tm[["elapsed"]])
      rm(imp)
    }
  }

  gc(verbose = FALSE)
  cat(sprintf("[DONE]  setting=%s | method=%s | mode=%s | status=%s | compute=%.2fs %s\n",
              ds$setting, method, mode, status,
              ifelse(is.na(elapsed_s), -1, elapsed_s), notes))
  flush.console()

  data.frame(
    setting = ds$setting,
    dataset_variant = ds$variant,
    method = method,
    mode = mode,
    device = device,
    n_workers = n_workers,
    n_threads_per_worker = n_threads,
    hardware = hw_label,
    n_total = nrow(ds$samp),
    m = 20L,
    compute_s = round(elapsed_s, 3),
    mincor_used = mincor_used,
    status = status,
    notes = notes,
    config_path = cfg_file,
    data_path = ds$data_path,
    completed_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    stringsAsFactors = FALSE
  )
}

xgb_cuda_ok <- if (any(args$methods %in% c("mixgb", "mixgb_xgb172"))) check_xgb_cuda(args$gpu_lib) else FALSE

hw_meta <- list(
  cpu_model = get_cpu_model(),
  gpu_model = get_gpu_model(),
  r_version = paste0(R.version$major, ".", R.version$minor),
  mice_version = as.character(packageVersion("mice")),
  ranger_version = as.character(packageVersion("ranger")),
  mixgb_version = as.character(packageVersion("mixgb")),
  xgboost_version = as.character(packageVersion("xgboost")),
  xgboost_cuda_available = xgb_cuda_ok
)
cat("Hardware metadata:\n")
str(hw_meta)

all_modes <- list(
  mixgb        = c("cpu_1t", "cpu_8t", "cuda"),
  mixgb_xgb172 = c("cpu_1t", "cpu_8t", "cuda"),
  mice_pmm     = c("cpu_1core", "cpu_8core"),
  mice_rf      = c("cpu_8t_official", "cpu_8core_chains")
)

results_df <- if (args$force) data.frame() else load_existing()

for (setting in args$settings) {
  ds <- load_setting_data(setting)
  for (method in args$methods) {
    modes_to_run <- all_modes[[method]]
    if (!identical(args$modes, "all")) {
      modes_to_run <- intersect(modes_to_run, args$modes)
    }
    for (mode in modes_to_run) {
      already <- nrow(results_df) > 0 && any(
        results_df$setting == setting &
        results_df$method == method &
        results_df$mode == mode &
        results_df$status == "ok"
      )
      if (already && !args$force) {
        cat(sprintf("[SKIP] Already recorded ok: %s | %s | %s\n", setting, method, mode))
        next
      }
      row <- run_case(ds, method, mode, hw_meta, xgb_cuda_ok)
      if (nrow(results_df) > 0) {
        keep <- !(results_df$setting == setting & results_df$method == method & results_df$mode == mode)
        results_df <- rbind(results_df[keep, , drop = FALSE], row)
      } else {
        results_df <- row
      }
      save_all(results_df, hw_meta)
    }
  }
}

cat(sprintf("\nFinished requested R comparator runs -> %s\n", CSV_PATH))
