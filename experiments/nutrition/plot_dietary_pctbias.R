suppressMessages(lapply(c("ggplot2", "dplyr", "grid"), require, character.only = TRUE))

FONT <- "Times New Roman"

bstat <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 2) rep(NA_real_, 5) else boxplot.stats(x)$stats
}

ne <- new.env()
load("F:/sird/experiments/nutrition/simulations/results/results_COMBINED.RData", envir = ne)
SBP <- ne$combined_resultCoeff_SBP
HTN <- ne$combined_resultCoeff_HTN

fig_methods <- c("CC", "MICE-PMM", "MICE-RF", "MIXGB", "TABCSDI", "GAIN", "RAKING", "SIRD", "SIRD_LAPLACE")
method_disp <- c(
  CC = "CC", "MICE-PMM" = "MICE-PMM", "MICE-RF" = "MICE-RF",
  MIXGB = "MIXGB", TABCSDI = "TabCSDI", GAIN = "GAIN",
  RAKING = "RAKING", SIRD = "SIRD-Boot", SIRD_LAPLACE = "SIRD-Laplace"
)
mlev <- unname(method_disp[fig_methods])
face_vec <- ifelse(mlev %in% c("SIRD-Boot", "SIRD-Laplace"), "bold", "plain")

design_disp <- c(
  SRS = "SRS", NEYMAN_ODS = "Neyman-Proxy", NEYMAN_INF = "Neyman-IF",
  RS = "RS", WRS = "WRS", SFS = "SFS", ODS_TAIL = "ODS-Tail"
)
dlev <- unname(design_disp)

design_cols <- c(
  "SRS"        = "#244C66",
  "Neyman-Proxy" = "#5B85A6",
  "Neyman-IF"  = "#2A7B76",
  "RS"         = "#D9A441",
  "WRS"        = "#B87333",
  "SFS"        = "#A64B50",
  "ODS-Tail"   = "#6C5B7B"
)

build_exp <- function(cf, model_label, truth) {
  M <- as.character(cf$Method)
  Dg <- toupper(as.character(cf$Design))
  ok <- M %in% fig_methods & Dg %in% names(design_disp)
  est <- suppressWarnings(as.numeric(cf$ln_na_true))
  data.frame(
    model = model_label,
    method = unname(method_disp[M[ok]]),
    design = unname(design_disp[Dg[ok]]),
    b = (est[ok] - truth) / truth * 100
  )
}

L <- rbind(
  build_exp(SBP, "(a) Gaussian (systolic blood pressure)", 27.4725275),
  build_exp(HTN, "(b) Logistic (hypertension)", 1.43901944)
) %>% filter(is.finite(b))

L$method <- factor(L$method, mlev)
L$design <- factor(L$design, dlev)
L$model  <- factor(L$model, c("(a) Gaussian (systolic blood pressure)", "(b) Logistic (hypertension)"))

gs <- L %>%
  group_by(model, method, design) %>%
  summarise(s = list(bstat(b)), .groups = "drop") %>%
  mutate(
    ymin  = sapply(s, `[`, 1),
    lower = sapply(s, `[`, 2),
    mid   = sapply(s, `[`, 3),
    upper = sapply(s, `[`, 4),
    ymax  = sapply(s, `[`, 5)
  ) %>%
  select(-s) %>%
  filter(!is.na(mid)) %>%
  mutate(across(c(ymin, lower, mid, upper, ymax), ~ pmax(-100, pmin(100, .))))

band_df <- data.frame(
  model = factor(c("(a) Gaussian (systolic blood pressure)", "(b) Logistic (hypertension)"),
                 levels = c("(a) Gaussian (systolic blood pressure)", "(b) Logistic (hypertension)")),
  xmin = 7.5, xmax = 9.5, ymin = -Inf, ymax = Inf
)

p <- ggplot(gs, aes(x = method, colour = design)) +
  geom_rect(
    data = band_df,
    aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
    inherit.aes = FALSE, fill = "#EEF4F8", colour = NA
  ) +
  geom_vline(xintercept = seq(1.5, 8.5, by = 1), colour = "#ECEFF3", linewidth = 0.35) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#374151", linewidth = 0.45) +
  geom_boxplot(
    aes(ymin = ymin, lower = lower, middle = mid, upper = upper, ymax = ymax),
    stat = "identity", fill = NA, linewidth = 0.42, median.linewidth = 0.75, width = 0.76,
    position = position_dodge2(padding = 0.14)
  ) +
  scale_colour_manual(values = design_cols, name = NULL) +
  scale_y_continuous(limits = c(-105, 105), breaks = seq(-100, 100, by = 50)) +
  scale_x_discrete(labels = function(x) sub("-", "-\n", x, fixed = TRUE)) +
  facet_wrap(~ model, ncol = 1) +
  labs(x = NULL, y = "Replicate-level percentage error (%)") +
  theme_classic(base_size = 8.5, base_family = FONT) +
  theme(
    panel.grid.major.y = element_line(colour = "#E5E7EB", linewidth = 0.35),
    axis.line = element_line(colour = "#374151", linewidth = 0.45),
    axis.ticks = element_line(colour = "#374151", linewidth = 0.4),
    strip.background = element_blank(),
    strip.text = element_text(face = "bold", colour = "#000000", size = 9.0, hjust = 0, margin = margin(t = 2, b = 6)),
    panel.spacing = unit(0.75, "lines"),
    axis.text.x = element_text(angle = 0, hjust = 0.5, face = face_vec, size = 8.2, colour = "#000000", margin = margin(t = 4)),
    axis.text.y = element_text(size = 8.2, colour = "#000000"),
    axis.title.y = element_text(size = 8.8, colour = "#000000", margin = margin(r = 6)),
    legend.position = "top",
    legend.direction = "horizontal",
    legend.text = element_text(family = FONT, size = 8.2, colour = "#000000"),
    legend.key.width = unit(0.9, "lines"),
    legend.key.height = unit(0.75, "lines"),
    legend.spacing.x = unit(0.3, "lines"),
    legend.margin = margin(t = 0, b = 4),
    plot.margin = margin(4, 6, 4, 4)
  ) +
  guides(colour = guide_legend(nrow = 1))

# Drawn at the printed text width, so font sizes are final sizes.
cairo_pdf("F:/sird-tex/figures/dietary_pctbias.pdf", width = 6.5, height = 3.8, family = FONT)
print(p)
dev.off()
cat("Written: F:/sird-tex/figures/dietary_pctbias.pdf\n")
