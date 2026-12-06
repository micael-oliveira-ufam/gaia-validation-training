source("common.R")
# Tables 9 and 10 of the article (final affinity report, GAIA 3.96.0).
# Last bin of panel (a): 73.1%, recomputed from data/qsar/afinidade_9N67.csv.gz
# (2,819 of 3,856 unique SMILES); the report printed 72.2%.
bins <- c("≤15","16–20","21–25","26–30","31–35",">35")
tg <- c("5USF","2WUU","9N67","4JZX")
long <- tibble(Target = factor(rep(tg, each = 6), levels = tg), bin = factor(rep(bins, 4), levels = bins),
  rho = c(.870,.896,.871,.832,.799,.793, .894,.901,.884,.867,.851,.839, .870,.782,.745,.701,.615,.482, .890,.895,.867,.805,.765,.795),
  rmse = c(.404,.381,.432,.512,.568,.643, .397,.402,.438,.482,.515,.586, .263,.601,1.113,1.399,1.483,1.397, .351,.355,.400,.582,.887,1.310))
pos <- tibble(bin = factor(bins, levels = bins), pct = c(0,.3,7.8,19.3,36.4,73.1))
aes_t <- list(scale_colour_manual(values = c("5USF"=COL[["blue"]],"2WUU"=COL[["green"]],"9N67"=COL[["orange"]],"4JZX"=COL[["pink"]]), name = NULL),
              scale_shape_manual(values = c("5USF"=16,"2WUU"=15,"9N67"=17,"4JZX"=18), name = NULL),
              scale_linetype_manual(values = c("5USF"="solid","2WUU"="longdash","9N67"="dotdash","4JZX"="dotted"), name = NULL))
pa <- ggplot(pos, aes(bin, pct)) + geom_col(fill = COL[["orange"]], colour = "black", linewidth = .25, width = .7) +
  geom_text(aes(label = pct), vjust = -.4, size = 2.3, family = FONT) +
  scale_y_continuous(limits = c(0, 85), expand = expansion(mult = c(0, 0))) +
  labs(x = "Heavy atoms", y = "Positive Vina energy (%)", title = "(a) 9N67: no valid pose") + theme_pub(8) + theme(axis.text.x = element_text(angle = 40, hjust = 1))
ln <- function(var, yl, ttl) ggplot(long, aes(bin, .data[[var]], colour = Target, shape = Target, linetype = Target, group = Target)) +
  geom_line(linewidth = .6) + geom_point(size = 1.8) + aes_t + labs(x = "Heavy atoms", y = yl, title = ttl) + theme_pub(8) +
  theme(axis.text.x = element_text(angle = 40, hjust = 1))
pb <- ln("rho", expression("Spearman "*rho*" (out-of-fold)"), "(b) Correlation by size") + scale_y_continuous(limits = c(.4, 1), expand = c(0, 0))
pc <- ln("rmse", "RMSE (kcal/mol)", "(c) Error by size")
p <- pa + pb + pc + plot_layout(guides = "collect") & theme(legend.position = "bottom", legend.margin = margin(0,0,0,0))
save_png(p, "fig_size.png", 7.0, 3.0)
