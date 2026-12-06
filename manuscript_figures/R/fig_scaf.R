source("common.R")
# Table 5 of the article: structural model under three validation schemes plus reference predictors (mean of 3 seeds).
d <- tibble(Predictor = c("29 descriptors, random folds","29 descriptors, duplicates grouped","29 descriptors, scaffold-grouped",
                          "6 classical descriptors, random folds","6 classical descriptors, scaffold-grouped","logP alone","Random scores"),
            PRAUC = c(.387,.387,.331,.272,.243,.164,.090), EF1 = c(8.6,8.6,7.7,6.5,5.7,2.8,1.0),
            Kind = c(rep("Model", 5), rep("Baseline", 2)),
            lo = c(.381,NA,.326,NA,NA,NA,NA), hi = c(.393,NA,.339,NA,NA,NA,NA))
d$Predictor <- factor(d$Predictor, levels = rev(d$Predictor))
mk <- function(var, xl, ttl, lim, fmt, ci = FALSE, leg = FALSE) {
  p <- ggplot(d, aes(x = .data[[var]], y = Predictor, fill = Kind)) +
    geom_col(width = .7, colour = "black", linewidth = .25) +
    geom_text(aes(x = if (ci) pmax(.data[[var]], ifelse(is.na(hi), 0, hi)) else .data[[var]], label = sprintf(fmt, .data[[var]])), hjust = -.2, size = 2.3, family = FONT) +
    scale_fill_manual(values = c(Model = COL[["blue"]], Baseline = COL[["grey"]]), name = NULL,
                      labels = c(Model = "Structural model", Baseline = "Baseline (no model fitted)")) +
    scale_x_continuous(limits = c(0, lim), expand = expansion(mult = c(0, 0))) +
    labs(x = xl, y = NULL, title = ttl) + theme_pub(8) + theme(panel.grid.major.y = element_blank())
  if (ci) p <- p + geom_errorbarh(aes(xmin = lo, xmax = hi), height = .3, linewidth = .4, na.rm = TRUE)
  p
}
p1 <- mk("PRAUC", "PR-AUC", "(a) PR-AUC", .5, "%.3f", ci = TRUE)
p2 <- mk("EF1", "Enrichment factor at 1%", "(b) EF at 1%", 11.5, "%.1f") + theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(), axis.line.y = element_blank())
p <- (p1 + p2) + plot_layout(guides = "collect", widths = c(1.35, 1)) & theme(legend.position = "bottom", legend.margin = margin(0,0,0,0))
save_png(p, "fig_scaf.png", 7.0, 2.9)
