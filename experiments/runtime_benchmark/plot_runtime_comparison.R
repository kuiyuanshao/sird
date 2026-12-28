suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(grid)
})

BENCH_DIR <- "F:/sird/experiments/runtime_benchmark"
OUT_PDF   <- "F:/sird-tex/figures/runtime_comparison.pdf"
OUT_PNG   <- file.path(BENCH_DIR, "runtime_comparison_preview.png")

FONT <- "Times New Roman"

sird_df <- read.csv(file.path(BENCH_DIR, "runtime_cpu_cuda_results.csv"), stringsAsFactors = FALSE)
dl_df   <- read.csv(file.path(BENCH_DIR, "runtime_dl_comparators_results.csv"), stringsAsFactors = FALSE)
r_df    <- read.csv(file.path(BENCH_DIR, "runtime_r_comparators_results.csv"), stringsAsFactors = FALSE)

setting_labels <- c(
  nutrition = "bold('(a) Dietary (' * italic('d') * ' = 21)')",
  vccc      = "bold('(b) VCCC (' * italic('d') * ' = 38)')",
  survival  = "bold('(c) Survival (' * italic('d') * ' = 119)')"
)
setting_levels <- unname(setting_labels)

method_levels <- rev(c(
  "MICE-PMM", "MICE-RF", "MIXGB", "TabCSDI", "GAIN (m = 1)",
  "SIRD-Boot", "SIRD-Laplace"
))

get_val <- function(df, cond, col) {
  sub <- df[cond, , drop = FALSE]
  if (nrow(sub) == 0) return(NA_real_)
  as.numeric(sub[[col]][1])
}

fmt_sec <- function(x) {
  ifelse(
    !is.finite(x), "",
    ifelse(x < 10, sprintf("%.1f", x),
    ifelse(x >= 1000, formatC(round(x), format = "d", big.mark = ","),
           sprintf("%.0f", x)))
  )
}

rows <- list()
for (s in c("nutrition", "vccc", "survival")) {
  sl <- setting_labels[[s]]
  add_pair <- function(m_disp, base_s, acc_s, acc_type, base_note = "", acc_note = "") {
    rows[[length(rows) + 1]] <<- data.frame(
      setting = sl, method = m_disp, slot = "top",
      bar_type = "Baseline CPU", sec = base_s, note = base_note,
      stringsAsFactors = FALSE
    )
    rows[[length(rows) + 1]] <<- data.frame(
      setting = sl, method = m_disp, slot = "bot",
      bar_type = acc_type, sec = acc_s, note = acc_note,
      stringsAsFactors = FALSE
    )
  }

  add_pair(
    "MICE-PMM",
    get_val(r_df, r_df$setting == s & r_df$method == "mice_pmm" & r_df$mode == "cpu_1core" & r_df$status == "ok", "compute_s"),
    get_val(r_df, r_df$setting == s & r_df$method == "mice_pmm" & r_df$mode == "cpu_8core" & r_df$status == "ok", "compute_s"),
    "8-core cross-chain"
  )
  add_pair(
    "MICE-RF",
    get_val(r_df, r_df$setting == s & r_df$method == "mice_rf" & r_df$mode == "cpu_8t_official" & r_df$status == "ok", "compute_s"),
    get_val(r_df, r_df$setting == s & r_df$method == "mice_rf" & r_df$mode == "cpu_8core_chains" & r_df$status == "ok", "compute_s"),
    "8-core cross-chain"
  )
  add_pair(
    "MIXGB",
    get_val(r_df, r_df$setting == s & r_df$method == "mixgb_xgb172" & r_df$mode == "cpu_8t" & r_df$status == "ok", "compute_s"),
    get_val(r_df, r_df$setting == s & r_df$method == "mixgb_xgb172" & r_df$mode == "cuda" & r_df$status == "ok", "compute_s"),
    "CUDA GPU"
  )
  if (s == "survival") {
    add_pair("TabCSDI", NA_real_, NA_real_, "CUDA GPU", base_note = "Not run", acc_note = "")
  } else {
    tb_cpu  <- get_val(dl_df, dl_df$setting == s & dl_df$method == "tabcsdi" & dl_df$device == "cpu", "total_s")
    tb_cuda <- get_val(dl_df, dl_df$setting == s & dl_df$method == "tabcsdi" & dl_df$device == "cuda", "total_s")
    add_pair("TabCSDI", tb_cpu, tb_cuda, "CUDA GPU",
             base_note = if (is.na(tb_cpu)) "CPU running" else "", acc_note = "")
  }
  add_pair(
    "GAIN (m = 1)",
    get_val(dl_df, dl_df$setting == s & dl_df$method == "gain" & dl_df$device == "cpu", "total_s"),
    get_val(dl_df, dl_df$setting == s & dl_df$method == "gain" & dl_df$device == "cuda", "total_s"),
    "CUDA GPU"
  )
  add_pair(
    "SIRD-Boot",
    get_val(sird_df, sird_df$setting == s & sird_df$method == "bootstrap" & sird_df$device == "cpu", "total_s"),
    get_val(sird_df, sird_df$setting == s & sird_df$method == "bootstrap" & sird_df$device == "cuda", "total_s"),
    "CUDA GPU"
  )
  add_pair(
    "SIRD-Laplace",
    get_val(sird_df, sird_df$setting == s & sird_df$method == "laplace" & sird_df$device == "cpu", "total_s"),
    get_val(sird_df, sird_df$setting == s & sird_df$method == "laplace" & sird_df$device == "cuda", "total_s"),
    "CUDA GPU"
  )
}

bar_levels <- c(
  "Baseline CPU",
  "CUDA GPU",
  "8-core cross-chain"
)

bar_pal <- c(
  "Baseline CPU"       = "#98A6B8",
  "CUDA GPU"           = "#2A7B76",
  "8-core cross-chain" = "#B87333"
)

df <- bind_rows(rows) %>%
  mutate(
    setting  = factor(setting, levels = setting_levels),
    method   = factor(method, levels = method_levels),
    bar_type = factor(bar_type, levels = bar_levels),
    y_base   = as.numeric(method),
    y_center = ifelse(slot == "top", y_base + 0.175, y_base - 0.175),
    ymin     = y_center - 0.155,
    ymax     = y_center + 0.155,
    sec_lab  = fmt_sec(sec),
    lab_x    = ifelse(is.finite(sec), sec * 1.15, NA_real_),
    lab_face = ifelse(method %in% c("SIRD-Boot", "SIRD-Laplace") & slot == "bot", "bold", "plain"),
    lab_col  = ifelse(method %in% c("SIRD-Boot", "SIRD-Laplace") & slot == "bot", "#1D5E59", "#111827")
  )

bars_df <- df %>% filter(is.finite(sec))
notes_df <- df %>% filter(nzchar(note)) %>%
  mutate(
    note_y = ifelse(note == "Not run", y_base, y_center),
    note_x = 1.4
  )

band_df <- data.frame(
  setting = factor(setting_levels, levels = setting_levels),
  ymin = 0.50, ymax = 2.50
)

div_y <- seq(1.5, 6.5, by = 1)

ref_labs <- data.frame(
  setting = factor(setting_levels[1], levels = setting_levels),
  x = c(60, 3600),
  lab = c("1 min", "1 h")
)

y_face <- ifelse(method_levels %in% c("SIRD-Boot", "SIRD-Laplace"), "bold", "plain")

p <- ggplot() +
  geom_rect(
    data = band_df,
    aes(xmin = 1, xmax = 500000, ymin = ymin, ymax = ymax),
    fill = "#EEF4F8", colour = NA
  ) +
  geom_hline(yintercept = div_y, colour = "#ECEFF3", linewidth = 0.3) +
  geom_vline(xintercept = c(60, 3600), linetype = "dotted", colour = "#9CA3AF", linewidth = 0.4) +
  geom_text(
    data = ref_labs, aes(x = x, y = 7.76, label = lab),
    family = FONT, fontface = "italic", size = 2.85, colour = "#6B7280",
    hjust = -0.10, vjust = 1
  ) +
  # Hides the reference lines behind the value labels.
  geom_label(
    data = bars_df,
    aes(x = lab_x, y = y_center, label = sec_lab, fontface = lab_face),
    fill = ifelse(bars_df$y_base <= 2, "#EEF4F8", "white"),
    colour = NA, text.colour = "transparent", border.colour = NA, linewidth = 0,
    label.padding = unit(0.6, "pt"), label.r = unit(0, "pt"),
    hjust = 0, family = FONT, size = 2.85
  ) +
  geom_rect(
    data = bars_df,
    aes(xmin = 1, xmax = sec, ymin = ymin, ymax = ymax, fill = bar_type),
    colour = NA
  ) +
  geom_text(
    data = bars_df,
    aes(x = lab_x, y = y_center, label = sec_lab, fontface = lab_face, colour = I(lab_col)),
    hjust = 0, family = FONT, size = 2.85
  ) +
  geom_text(
    data = notes_df,
    aes(x = note_x, y = note_y, label = note),
    hjust = 0, family = FONT, fontface = "italic", size = 2.85, colour = "#6B7280"
  ) +
  scale_fill_manual(name = NULL, values = bar_pal, drop = FALSE) +
  facet_wrap(~ setting, nrow = 1, labeller = label_parsed) +
  scale_x_log10(
    limits = c(1, 500000),
    breaks = c(1, 10, 100, 1000, 10000),
    labels = c("1", "", "100", "", "10,000"),
    expand = expansion(mult = c(0, 0.01))
  ) +
  scale_y_continuous(
    breaks = seq_along(method_levels),
    labels = method_levels,
    limits = c(0.45, 7.80),
    expand = expansion(mult = c(0, 0))
  ) +
  labs(
    x = expression("Wall-clock runtime per replicate in seconds (" * log[10] * " scale)"),
    y = NULL
  ) +
  theme_classic(base_size = 8.5, base_family = FONT) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(colour = "#E5E7EB", linewidth = 0.35),
    axis.line = element_line(colour = "#374151", linewidth = 0.45),
    axis.ticks = element_line(colour = "#374151", linewidth = 0.4),
    panel.spacing.x = unit(0.8, "lines"),
    strip.background = element_blank(),
    strip.text = element_text(colour = "#000000", size = 9.0, hjust = 0, margin = margin(t = 2, b = 6)),
    axis.text.y = element_text(face = y_face, size = 8.5, colour = "#000000"),
    axis.text.x = element_text(size = 8.5, colour = "#000000", margin = margin(t = 4)),
    axis.title.x = element_text(size = 9.0, colour = "#000000", margin = margin(t = 6)),
    legend.position = "top",
    legend.direction = "horizontal",
    legend.text = element_text(size = 8.5, colour = "#000000", margin = margin(l = 3, r = 14)),
    legend.key.width = unit(1.15, "lines"),
    legend.key.height = unit(0.68, "lines"),
    legend.margin = margin(t = 0, b = 6),
    plot.margin = margin(4, 8, 4, 6)
  )

# Drawn at the printed text width, so font sizes are final sizes.
cairo_pdf(OUT_PDF, width = 6.5, height = 3.9, family = FONT)
print(p)
dev.off()

png(OUT_PNG, width = 6.5, height = 3.9, units = "in", res = 220, type = "cairo", family = FONT)
print(p)
dev.off()

cat("Rendered grouped horizontal bar runtime figure:", OUT_PDF, "and", OUT_PNG, "\n")
