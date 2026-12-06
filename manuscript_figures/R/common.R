# Common settings for the GAIA/JCIM figures. R >= 4.3, ggplot2, patchwork, ragg.
# Font: Liberation Sans (metric-compatible with Arial, per the ACS graphics guide). 300 dpi PNG, <= 7 in wide.
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(dplyr); library(tidyr)})
FONT <- "Liberation Sans"
# Okabe-Ito colour-blind-safe palette; groups also differ in lightness/linetype/shape so the figures survive greyscale.
COL <- c(blue="#0072B2", orange="#D55E00", green="#009E73", pink="#CC79A7", sky="#56B4E9", yellow="#E69F00", grey="#B8BEC6", dgrey="#4D4D4D")
theme_pub <- function(base = 8) {
  theme_classic(base_size = base, base_family = FONT) +
    theme(axis.line = element_line(linewidth = .4), axis.ticks = element_line(linewidth = .4),
          plot.title = element_text(face = "bold", size = base + 1, hjust = 0),
          panel.grid.major.x = element_line(colour = "grey92", linewidth = .3),
          legend.background = element_blank(), legend.key.size = unit(.32, "cm"),
          legend.text = element_text(size = base - .5), plot.margin = margin(4, 6, 2, 4))
}
save_png <- function(p, file, w, h) ggsave(file, p, width = w, height = h, dpi = 300, device = ragg::agg_png, bg = "white")
