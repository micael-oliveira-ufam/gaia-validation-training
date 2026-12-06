source("common.R")
# Figure 5 of the article. Input: dados/delta_cliff.csv with columns parameter, delta, ci_low, ci_high
# (the 20 parameters with the largest |delta|; 95% bootstrap CI), exported by the GAIA QSAR module (AID 1063).
# Reference: delta = 0 (no difference between classes) and the magnitude cut-offs of Romano et al. (0.147, 0.33, 0.474).
d <- read.csv("dados/delta_cliff.csv", stringsAsFactors = FALSE)
stopifnot(all(c("parameter","delta","ci_low","ci_high") %in% names(d)))
d$dir <- ifelse(d$delta > 0, "Higher in actives", "Higher in inactives")
d$parameter <- factor(d$parameter, levels = d$parameter[order(abs(d$delta))])
cut <- c(.147, .33, .474)
p <- ggplot(d, aes(delta, parameter, colour = dir, shape = dir)) +
  geom_vline(xintercept = c(-cut, cut), linetype = "dashed", linewidth = .3, colour = "grey50") + geom_vline(xintercept = 0, linewidth = .4) +
  geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = .3, linewidth = .4) + geom_point(size = 1.8) +
  scale_colour_manual(values = c("Higher in actives" = COL[["orange"]], "Higher in inactives" = COL[["blue"]]), name = NULL) +
  scale_shape_manual(values = c("Higher in actives" = 16, "Higher in inactives" = 15), name = NULL) +
  labs(x = expression("Cliff's "*delta*" (95% bootstrap CI)"), y = NULL) + theme_pub(8) + theme(legend.position = "bottom", panel.grid.major.y = element_line(colour = "grey94", linewidth = .3))
save_png(p, "fig_delta.png", 6.5, 4.2)
