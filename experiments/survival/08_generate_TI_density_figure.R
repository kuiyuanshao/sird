suppressPackageStartupMessages({
  library(mice)
  library(arrow)
  library(ggplot2)
  library(dplyr)
})

if (.Platform$OS.type == "windows") {
  try(grDevices::windowsFonts(Times = grDevices::windowsFont("Times New Roman")), silent = TRUE)
}

SURV_DIR <- "F:/sird/experiments/survival"
SIM_DIR  <- file.path(SURV_DIR, "simulations/SampleOE/SRS")
OUT_PDF  <- "F:/sird-tex/figures/survival_ti_density.pdf"
OUT_PNG  <- "C:/Users/K/.gemini/antigravity/brain/a4fc049f-1175-4d40-ad99-c3169fb3abef/survival_ti_density_preview.png"

te <- new.env()
load(file.path(SURV_DIR, "data/True/0001.RData"), envir = te)
truth <- te$data
truth_ti <- data.frame(
  ID     = truth$ID,
  T_true = as.numeric(as.character(truth$T_I)),
  T_star = as.numeric(as.character(truth$T_I_STAR))
)

load_mids <- function(p) {
  e <- new.env(); load(p, envir = e)
  complete(get(ls(e)[1], e), 1)
}
load_list <- function(p) {
  e <- new.env(); load(p, envir = e)
  get(ls(e)[1], e)[[1]]
}
load_parq <- function(p) {
  d <- as.data.frame(read_parquet(p))
  if ("imp_id" %in% names(d)) d <- d[d$imp_id == min(d$imp_id), , drop = FALSE]
  d
}

comp <- list(
  "MICE-PMM"     = load_mids(file.path(SIM_DIR, "mice/0001.RData")),
  "MICE-RF"      = load_mids(file.path(SIM_DIR, "rf/0001.RData")),
  "MIXGB"        = load_list(file.path(SIM_DIR, "mixgb/0001.RData")),
  "GAIN"         = load_parq(file.path(SIM_DIR, "gain/0001.parquet")),
  "SIRD-Boot"    = load_parq(file.path(SIM_DIR, "sird/0001.parquet")),
  "SIRD-Laplace" = load_parq(file.path(SIM_DIR, "sird_laplace/0001.parquet"))
)
mlev <- names(comp)

r0  <- comp[["MICE-PMM"]]$ID[comp[["MICE-PMM"]]$R == 0]
ref <- merge(data.frame(ID = r0), truth_ti, by = "ID", sort = FALSE)
getimp <- function(df) {
  df <- df[df$R == 0, , drop = FALSE]
  as.numeric(as.character(df$T_I))
}

cat("=== Summary of survival time T_I (unvalidated R == 0, n =", nrow(ref), ") ===\n")
fmt_row <- function(lbl, x) {
  cat(sprintf(
    "%-14s | min=%6.2f  q25=%5.2f  med=%5.2f  mean=%5.2f  q75=%5.2f  max=%6.2f  pct<0=%4.1f%%  pct>=23.9=%4.1f%%\n",
    lbl, min(x, na.rm = TRUE), quantile(x, 0.25, na.rm = TRUE), median(x, na.rm = TRUE),
    mean(x, na.rm = TRUE), quantile(x, 0.75, na.rm = TRUE), max(x, na.rm = TRUE),
    mean(x < 0, na.rm = TRUE) * 100, mean(x >= 23.9, na.rm = TRUE) * 100
  ))
}
fmt_row("VAL (ref)", ref$T_true)
fmt_row("UNVAL (proxy)", ref$T_star)
for (m in mlev) fmt_row(m, getimp(comp[[m]]))

rows <- list()
for (m in mlev) {
  vals_imp <- getimp(comp[[m]])
  rows[[length(rows) + 1]] <- data.frame(panel = m, series = "Reference (VAL)", value = ref$T_true, stringsAsFactors = FALSE)
  rows[[length(rows) + 1]] <- data.frame(panel = m, series = "Phase-one proxy (UNVAL)", value = ref$T_star, stringsAsFactors = FALSE)
  rows[[length(rows) + 1]] <- data.frame(panel = m, series = "Imputed", value = vals_imp, stringsAsFactors = FALSE)
}
pdat <- bind_rows(rows) %>%
  mutate(
    panel  = factor(panel, levels = mlev),
    series = factor(series, levels = c("Reference (VAL)", "Phase-one proxy (UNVAL)", "Imputed"))
  )

# Compute bounded kernel density on [0, 24] after restricting values to [0, 24]
# (geom_density with bounds = c(0, 24) drops values outside [0, 24] with a warning if present)
pdat_in <- pdat %>% filter(is.finite(value), value >= 0, value <= 24)

series_cols <- c(
  "Reference (VAL)"         = "#111827",
  "Phase-one proxy (UNVAL)" = "#7B8794",
  "Imputed"                 = "#1D6F6A"
)
series_lty <- c(
  "Reference (VAL)"         = "solid",
  "Phase-one proxy (UNVAL)" = "dashed",
  "Imputed"                 = "solid"
)
series_lwd <- c(
  "Reference (VAL)"         = 0.70,
  "Phase-one proxy (UNVAL)" = 0.65,
  "Imputed"                 = 0.85
)

p <- ggplot(pdat_in, aes(x = value, colour = series, linetype = series, linewidth = series)) +
  geom_density(
    data = filter(pdat_in, series == "Imputed"),
    aes(x = value),
    bounds = c(0, 24),
    fill = "#1D6F6A", alpha = 0.12, colour = NA,
    inherit.aes = FALSE
  ) +
  geom_density(bounds = c(0, 24), key_glyph = "path") +
  facet_wrap(~ panel, ncol = 3) +
  scale_colour_manual(values = series_cols, name = NULL) +
  scale_linetype_manual(values = series_lty, name = NULL) +
  scale_linewidth_manual(values = series_lwd, name = NULL) +
  scale_x_continuous(breaks = seq(0, 24, by = 6), limits = c(0, 24), expand = expansion(mult = c(0.01, 0.01))) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.06))) +
  labs(x = "Survival time (months)", y = "Density") +
  theme_classic(base_size = 10.5, base_family = "Times") +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_line(colour = "#E5E7EB", linewidth = 0.35),
    panel.grid.major.x = element_blank(),
    axis.line = element_line(colour = "#374151", linewidth = 0.45),
    axis.ticks = element_line(colour = "#374151", linewidth = 0.4),
    strip.background = element_rect(fill = "#F3F4F6", colour = "#D1D5DB", linewidth = 0.4),
    strip.text = element_text(face = "bold", colour = "#111827", size = 9.8, margin = margin(t = 3.5, b = 3.5)),
    panel.spacing.x = unit(0.95, "lines"),
    panel.spacing.y = unit(0.85, "lines"),
    axis.text = element_text(size = 8.8, colour = "#111827"),
    axis.title = element_text(size = 10.0, colour = "#111827"),
    axis.title.x = element_text(margin = margin(t = 6)),
    axis.title.y = element_text(margin = margin(r = 6)),
    legend.position = "top",
    legend.direction = "horizontal",
    legend.text = element_text(size = 9.5, colour = "#111827", margin = margin(l = 3, r = 14)),
    legend.key.width = unit(1.4, "lines"),
    legend.margin = margin(t = 0, b = 6),
    plot.margin = margin(4, 8, 4, 6)
  )

pdf(OUT_PDF, width = 9.2, height = 5.0, family = "Times")
print(p)
dev.off()

png(OUT_PNG, width = 9.2, height = 5.0, units = "in", res = 220, family = "Times")
print(p)
dev.off()

cat("Written:", OUT_PDF, "and", OUT_PNG, "\n")
