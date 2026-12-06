source("common.R")
# Values transcribed from Table 4 of the article (out-of-fold, stratified 5-fold). Baselines from Table 5:
# chance level (random scores) and logP alone (a single number, fits no model).
fam <- c("Extra trees","Random forest","XGBoost","LightGBM","Multilayer perceptron","CatBoost","Hist. gradient boosting","Logistic regression")
d <- tibble(Model = factor(rep(fam, 2), levels = rev(fam)),
            Features = rep(c("ADMET-AI panel (50 features)", "RDKit descriptors (29 features)"), each = 8),
            PRAUC = c(.435,.427,.422,.408,.391,.384,.364,.286,  .354,.377,.397,.384,.350,.356,.348,.230),
            EF1   = c(8.83,8.88,8.99,8.82,8.64,8.26,7.91,5.68,  7.33,8.33,8.74,8.42,8.04,7.91,7.90,4.59))
bl <- tibble(Baseline = factor(rep(c("Random scores (chance)", "logP alone"), 2), levels = c("Random scores (chance)", "logP alone")),
             metric = rep(c("PRAUC", "EF1"), each = 2), x = c(.090, .164, 1.0, 2.8))
mk <- function(var, xl, ttl, lim, show_leg) {
  ggplot(d, aes(x = .data[[var]], y = Model, fill = Features)) +
    geom_col(position = position_dodge(.8), width = .72, colour = "black", linewidth = .25) +
    geom_vline(data = filter(bl, metric == var), aes(xintercept = x, linetype = Baseline, colour = Baseline), linewidth = .7, show.legend = TRUE) +
    scale_fill_manual(values = c("ADMET-AI panel (50 features)" = COL[["blue"]], "RDKit descriptors (29 features)" = COL[["sky"]]), name = NULL) +
    scale_linetype_manual(values = c("Random scores (chance)" = "dashed", "logP alone" = "dotted"), name = "Baseline") +
    scale_colour_manual(values = c("Random scores (chance)" = COL[["orange"]], "logP alone" = COL[["pink"]]), name = "Baseline") +
    scale_x_continuous(limits = c(0, lim), expand = expansion(mult = c(0, .02))) +
    labs(x = xl, y = NULL, title = ttl) + theme_pub(8) + theme(panel.grid.major.y = element_blank())
}
p1 <- mk("PRAUC", "PR-AUC (out-of-fold)", "(a) Ranking quality", .5, TRUE)
p2 <- mk("EF1", "Enrichment factor at 1%", "(b) Early recognition", 11, TRUE) + theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(), axis.line.y = element_blank())
p <- (p1 + p2) + plot_layout(guides = "collect") & theme(legend.position = "bottom", legend.box = "horizontal", legend.margin = margin(0,0,0,0))
save_png(p, "fig_qsar.png", 7.0, 3.6)
