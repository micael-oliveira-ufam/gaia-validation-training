source("common.R")
# Figure 9 of the article. Input: dados/derivados_254.csv with columns id, route (Enumeration | RL model | Both routes), mw, logp, p_active,
# exported by the GAIA derivative job. Baseline = the starting molecule (lupeol: MW 426.7, calculated logP 8.02, P(active) 0.316, from the article text).
d <- read.csv("dados/derivados_254.csv", stringsAsFactors = FALSE)
stopifnot(all(c("route","mw","logp","p_active") %in% names(d)))
d$route <- factor(d$route, levels = c("Enumeration","RL model","Both routes"))
lab <- paste0(levels(d$route), " (n=", as.integer(table(d$route)), ")"); levels(d$route) <- lab
st <- data.frame(mw = 426.7, logp = 8.02, p_active = 0.316)
pal <- setNames(c(COL[["blue"]], COL[["orange"]], COL[["green"]]), lab); shp <- setNames(c(16, 17, 15), lab)
mk <- function(x, xl, lim, ttl, lipx) ggplot(d, aes(.data[[x]], p_active, colour = route, shape = route)) +
  geom_vline(xintercept = lipx, linetype = "dashed", linewidth = .4) + geom_point(alpha = .75, size = 1.5) +
  geom_point(data = st, aes(.data[[x]], p_active), inherit.aes = FALSE, shape = 8, size = 3, stroke = .8) +
  annotate("text", x = st[[x]], y = st$p_active - .018, label = "lupeol", fontface = "bold", size = 2.5, family = FONT) +
  scale_colour_manual(values = pal, name = NULL) + scale_shape_manual(values = shp, name = NULL) +
  labs(x = xl, y = "Predicted P(active)", title = ttl) + theme_pub(8)
p <- mk("mw", "Molecular weight (g/mol)", NULL, "(a) Mass", 500) + mk("logp", "Calculated logP", NULL, "(b) Lipophilicity", 5) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")
save_png(p, "fig_scatter254.png", 6.5, 3.4)
