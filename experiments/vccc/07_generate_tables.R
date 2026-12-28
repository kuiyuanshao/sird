suppressMessages(library(dplyr))
.core <- getwd()
while (!file.exists(file.path(.core, "R", "table_functions.R")) && dirname(.core) != .core) .core <- dirname(.core)
source(file.path(.core, "R", "table_functions.R"))

RES <- "./simulations/results"; OUT <- file.path(RES, "tables")
designs <- c("SRS", "RS", "WRS", "SFS", "ODS_TAIL", "NEYMAN_ODS", "NEYMAN_INF")
design_disp <- c(SRS = "SRS", RS = "RS", WRS = "WRS", SFS = "SFS", ODS_TAIL = "ODS-Tail",
                 NEYMAN_ODS = "Neyman-Proxy", NEYMAN_INF = "Neyman-IF")

raw <- read.csv(file.path(RES, "Summary_Table.csv"), check.names = FALSE)
raw$Method <- normalise_method(raw$Method)
raw <- raw[raw$Method %in% methods_order &
           (toupper(raw$Design) %in% designs | raw$Method == "UNVAL"), , drop = FALSE]
cells_all <- data.frame(
  Combo = raw$Model, Design = raw$Design, Method = raw$Method, Covariate = raw$Covariate,
  Mean_Percent_Bias = raw$Mean_Percent_Bias, Rel_RMSE = raw$Rel_RMSE,
  Empirical_SE = raw$Empirical_SE, Mean_SE = raw$Mean_SE, Empirical_SE_ratio = raw$Empirical_SE,
  Nominal_Coverage = raw$Nominal_Coverage, Oracle_Coverage = raw$Oracle_Coverage_SE,
  Oracle_Coverage_Bias = raw$Oracle_Coverage_Bias, stringsAsFactors = FALSE)

P2C <- "Continuous Phase-Two Covariates"; P1C <- "Continuous Phase-One Covariates"
P1B <- "Binary \\& Categorical Phase-One Covariates"
rank_groups <- list(c("CD4_COUNT_BSL_sqrt_v" = P2C, "VL_COUNT_BSL_LOG_v" = P2C, "AGE_AT_MED_START_v" = P2C))
appc_order <- c(P2C, P1C, P1B)
appc_map <- list()
appc_map[[P2C]] <- c("CD4_COUNT_BSL_sqrt_v", "VL_COUNT_BSL_LOG_v", "AGE_AT_MED_START_v")
appc_map[[P1C]] <- "YEAR_OF_ENROLLMENT"
appc_map[[P1B]] <- "SEX"

CAPX <- "SIRD and comparator performance across analysis settings."
cat("Generating VCCC case-study tables\n")
write_table(rank_table(cells_all, rank_groups, "tab:sird_rank_vccc", CAPX, methods_order), OUT, "tab_sird_rank_vccc.tex")
for (mdl in list(c("LM", "tab:appc_vccc_LM"), c("LOGISTIC", "tab:appc_vccc_LOGISTIC"), c("COX", "tab:appc_vccc_COX"))) {
  cm <- cells_all[cells_all$Combo == mdl[1], , drop = FALSE]
  write_table(appc_table(cm, appc_map, appc_order, designs, design_disp, mdl[2], CAPX), OUT,
              paste0(sub(":", "_", mdl[2]), ".tex"))
}
