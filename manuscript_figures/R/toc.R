source("common.R")
# TOC graphic, 3.25 x 1.75 in (ACS). Structure image p01.png: lupeol derivative drawn with RDKit (added group in green).
img <- png::readPNG("p01.png")
rr <- function(x1, y1, x2, y2, r = 4, id = 1, n = 8) {
  arc <- function(cx, cy, a0, a1) { a <- seq(a0, a1, length.out = n); data.frame(x = cx + r*cos(a), y = cy + r*sin(a)) }
  pts <- rbind(arc(x1 + r, y2 - r, pi/2, pi), arc(x1 + r, y1 + r, pi, 3*pi/2), arc(x2 - r, y1 + r, 3*pi/2, 2*pi), arc(x2 - r, y2 - r, 0, pi/2)); pts$id <- id; pts }
bx <- function(x, y, w, h, fill, col, id) { d <- rr(x, y, x + w, y + h, 4, id); d$fill <- fill; d$col <- col; d }
B <- rbind(bx(6, 112, 152, 40, "#EAF1FA", COL[["blue"]], 1), bx(6, 62, 152, 40, "#F4F4F4", "black", 2), bx(6, 12, 152, 40, "#FFF4E6", COL[["orange"]], 3))
p <- ggplot() + annotation_raster(img, 166, 319, 48, 160) +
  geom_polygon(data = B, aes(x, y, group = id, fill = I(fill), colour = I(col)), linewidth = .3) +
  annotate("segment", x = 82, xend = 82, y = c(112, 62), yend = c(102, 52), arrow = arrow(length = unit(1.2, "mm"), type = "closed"), linewidth = .3) +
  annotate("text", x = 6, y = 166, label = "GAIA", hjust = 0, fontface = "bold", size = 3.3, colour = COL[["blue"]], family = FONT) +
  annotate("text", x = 44, y = 166, label = "offline platform for antileishmanial discovery", hjust = 0, size = 1.85, family = FONT) +
  annotate("text", x = 82, y = 132, label = "Seven modules on one data model\nADMET · QSAR · docking · dynamics", size = 1.9, lineheight = 1.1, family = FONT) +
  annotate("text", x = 82, y = 82, label = "Derivative generator (rules, fragments, RL)\nInvariant: contains the start molecule,\nsame Murcko scaffold", size = 1.8, lineheight = 1.1, family = FONT) +
  annotate("text", x = 82, y = 32, label = "QSAR oracle on PubChem AID 1063\nPR-AUC 0.331 (scaffold-grouped folds)\nvs 0.164 for logP alone", size = 1.8, lineheight = 1.1, family = FONT) +
  annotate("text", x = 242, y = 34, label = "Lupeol derivative; added group in green", size = 1.8, family = FONT) +
  annotate("text", x = 242, y = 20, label = "Predictions only: no bench validation", size = 1.8, family = FONT) +
  scale_x_continuous(limits = c(0, 325), expand = c(0, 0)) + scale_y_continuous(limits = c(0, 175), expand = c(0, 0)) + coord_fixed() + theme_void() +
  theme(plot.background = element_rect(fill = "white", colour = NA))
ggsave("toc.png", p, width = 3.25, height = 1.75, dpi = 600, device = ragg::agg_png, bg = "white")
