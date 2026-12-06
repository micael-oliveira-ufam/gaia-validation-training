source("common.R")
# Schematic figures drawn with ggplot2 primitives (no data). Canvas units ~ pixels of the original artwork.
rr <- function(x1, y1, x2, y2, r = 12, id = 1, n = 10) {
  arc <- function(cx, cy, a0, a1) { a <- seq(a0, a1, length.out = n); data.frame(x = cx + r*cos(a), y = cy + r*sin(a)) }
  pts <- rbind(arc(x1 + r, y1 + r, -pi, -pi/2), arc(x2 - r, y1 + r, -pi/2, 0), arc(x2 - r, y2 - r, 0, pi/2), arc(x1 + r, y2 - r, pi/2, pi))
  pts$id <- id; pts
}
BOXES <- NULL; TXT <- NULL; SEG <- NULL; CIR <- NULL
box <- function(x1, y1, x2, y2, fill = "white", col = "black", lw = .3, r = 12) {
  id <- if (is.null(BOXES)) 1 else max(BOXES$id) + 1
  d <- rr(x1, y1, x2, y2, r, id); d$fill <- fill; d$col <- col; d$lw <- lw
  BOXES <<- rbind(BOXES, d)
}
txt <- function(x, y, label, size = 1.9, face = "plain", col = "black", hjust = .5, lineheight = .95)
  TXT <<- rbind(TXT, data.frame(x = x, y = y, label = label, size = size, face = face, col = col, hjust = hjust, lh = lineheight, stringsAsFactors = FALSE))
seg <- function(x, y, xend, yend, arrow = FALSE, col = "#444444", lty = "solid")
  SEG <<- rbind(SEG, data.frame(x = x, y = y, xend = xend, yend = yend, arrow = arrow, col = col, lty = lty, stringsAsFactors = FALSE))
circ <- function(x, y, n, col, r = 14) CIR <<- rbind(CIR, data.frame(x = x, y = y, n = n, col = col, r = r))
render <- function(xl, yl, w, h, file) {
  p <- ggplot() +
    geom_polygon(data = BOXES, aes(x, y, group = id, fill = I(fill), colour = I(col), linewidth = I(lw))) +
    geom_segment(data = filter(SEG, !arrow), aes(x = x, y = y, xend = xend, yend = yend, colour = I(col), linetype = I(lty)), linewidth = .5) +
    geom_segment(data = filter(SEG, arrow), aes(x = x, y = y, xend = xend, yend = yend, colour = I(col), linetype = I(lty)), linewidth = .5,
                 arrow = arrow(length = unit(1.6, "mm"), type = "closed"))
  if (!is.null(CIR)) p <- p + ggforce_free_circles()
  p <- p + geom_text(data = TXT, aes(x, y, label = label, size = I(size), fontface = face, colour = I(col), hjust = hjust, lineheight = lh), family = FONT) +
    scale_y_reverse(limits = yl, expand = c(0, 0)) + scale_x_continuous(limits = xl, expand = c(0, 0)) + coord_fixed() + theme_void() +
    theme(plot.margin = margin(1, 1, 1, 1), plot.background = element_rect(fill = "white", colour = NA))
  save_png(p, file, w, w * diff(rev(yl)) / diff(xl) * -1 * -1)
}
ggforce_free_circles <- function() list(
  geom_point(data = CIR, aes(x, y, colour = I(col)), shape = 21, size = 4.2, fill = "white", stroke = .6),
  geom_text(data = CIR, aes(x, y, label = n, colour = I(col)), size = 2.1, fontface = "bold", family = FONT))
reset <- function() { BOXES <<- NULL; TXT <<- NULL; SEG <<- NULL; CIR <<- NULL }
BLUEF <- "#EAF1FA"; BLUEC <- "#2C7BE5"; BLUET <- "#14478F"; GRNF <- "#EAF6F0"; GRNC <- "#1A7A55"; GREYF <- "#F4F3EF"; MUT <- "#6B6B6B"
T1 <- 2.4; T2 <- 1.8; T3 <- 1.6
# ------------------------------------------------------------------ Figure 1: architecture
reset()
txt(18, 42, "SINGLE INPUT", T3, col = MUT, hjust = 0)
box(18, 72, 254, 236, GREYF, "#BDBDBD", .3)
txt(135, 135, "Molecule\nlist", T1, "bold"); txt(135, 190, "SMILES or file", T2)
mods <- list(c(1,"Validation","RDKit · Lipinski",313,28), c(2,"ADMET + QSAR","ADMET-AI · separation",313,160), c(3,"Docking","Vina · LIGSITE",313,292),
             c(4,"Batch screening","asynchronous jobs",313,424), c(5,"Re-docking","RMSD vs. crystal",313,556), c(6,"Dynamics","MDeep · GROMACS",665,292),
             c(7,"Generative","rules · fragments · RL",665,424))
for (m in mods) { x <- as.numeric(m[4]); y <- as.numeric(m[5]); box(x, y, x + 309, y + 110)
  txt(x + 23, y + 31, paste("MODULE", m[1]), T3, col = MUT, hjust = 0); txt(x + 23, y + 64, m[2], T1, "bold", hjust = 0); txt(x + 23, y + 92, m[3], T2, hjust = 0) }
box(1093, 127, 1507, 567, BLUEF, BLUEC, .45, 18)
txt(1300, 195, "Common\ndata model", 2.7, "bold", BLUET)
seg(1133, 248, 1467, 248, col = "#9DBFF0"); seg(1133, 457, 1467, 457, col = "#9DBFF0")
for (i in seq_along(c("canonical SMILES","RDKit descriptors","prepared receptor","poses and affinities","ADMET profile")))
  txt(1300, c(281,317,353,388,424)[i], c("canonical SMILES","RDKit descriptors","prepared receptor","poses and affinities","ADMET profile")[i], T2, col = BLUET)
txt(1300, 509, "no manual conversion\nbetween stages", T2, "italic", BLUET)
outs <- list(c(127,"Job on disk","permanent link, survives\nserver restarts"), c(287,"Consolidated table","all molecules,\nwith optional raw files"), c(446,"Citable methodology","methods and references\nof every stage executed"))
for (o in outs) { y <- as.numeric(o[1]); box(1577, y, 1973, y + 127, GRNF, GRNC, .45, 16); txt(1775, y + 40, o[2], T1, "bold", "#0F5C3F"); txt(1775, y + 90, o[3], T2) }
seg(254, 155, 303, 155, TRUE); seg(254, 172, 300, 596, TRUE); seg(622, 347, 655, 347, TRUE); seg(973, 347, 1083, 347, TRUE); seg(1507, 347, 1567, 347, TRUE)
render(c(0, 2000), c(698, 0), 6.5, 6.5*698/2000, "fig1_u.png")
# ------------------------------------------------------------------ Figure 2: generator
reset()
box(18, 243, 260, 408, GREYF, "#BDBDBD", .3); txt(139, 320, "Starting\nmolecule", T1, "bold"); txt(139, 373, "SMILES", T2)
rt <- list(c(24,161,"ROUTE 1","Rule-based enumeration","fixed substituent library"), c(257,395,"ROUTE 2","Enriched fragments","BRICS · active/inactive ratio"), c(490,628,"ROUTE 3","Language model + RL","REINFORCE · SMILES branch"))
for (r in rt) { y1 <- as.numeric(r[1]); box(346, y1, 732, as.numeric(r[2])); txt(368, y1 + 31, r[3], T3, col = MUT, hjust = 0); txt(368, y1 + 65, r[4], T1, "bold", hjust = 0); txt(368, y1 + 101, r[5], T2, hjust = 0) }
circ(709, 287, "2", GRNC); circ(709, 520, "1", GRNC)
box(819, 243, 1051, 408); txt(935, 300, "Interleaving", T1, "bold"); txt(935, 352, "one from each\nroute, round-robin", T3)
box(1137, 51, 1550, 601, BLUEF, BLUEC, .45, 18); txt(1343, 96, "Filter chain", 2.7, "bold", BLUET); seg(1177, 129, 1511, 129, col = "#9DBFF0")
txt(1343, 169, "1 · chemical sanitisation", T2, col = BLUET); txt(1343, 235, "2 · structural invariant", T2, col = BLUET); txt(1343, 264, "substructure + Murcko scaffold", T3, col = BLUET)
txt(1343, 329, "3 · canonical deduplication", T2, col = BLUET); txt(1343, 395, "4 · loose drug-likeness", T2, col = BLUET)
txt(1343, 461, "5 · novelty (3 databases)", T2, col = BLUET); txt(1343, 489, "novel · found · undefined", T3, col = BLUET); txt(1343, 560, "stops at the requested quota", T2, "italic", BLUET)
box(1637, 243, 1973, 408); txt(1805, 294, "Ranking", T1, "bold"); txt(1805, 347, "percentile of P(active)\n+ I_pk + similarity", T2); circ(1944, 268, "3", GRNC)
box(1637, 452, 1973, 601, GRNF, GRNC, .45, 16); txt(1805, 498, "Ranked derivatives", T1, "bold", "#0F5C3F"); txt(1805, 548, "SAscore · disconnection\nBRICS · glossary", T2)
box(346, 677, 1973, 788, GRNF, GRNC, .45, 16); txt(374, 712, "QSAR oracle", 2.7, "bold", "#0F5C3F", hjust = 0); txt(374, 753, "XGBoost on ECFP4, trained on the assay", T2, hjust = 0)
circ(1010, 713, "1", GRNC, 12); txt(1035, 713, "reward for reinforcement tuning (route 3)", T2, hjust = 0)
circ(1010, 752, "2", GRNC, 12); txt(1035, 752, "labels defining the library (route 2)  ·", T2, hjust = 0); circ(1480, 752, "3", GRNC, 12); txt(1505, 752, "activity term", T2, hjust = 0)
seg(260, 326, 303, 326); seg(303, 93, 303, 559); for (y in c(93, 326, 559)) seg(303, y, 343, y, TRUE)
seg(732, 93, 776, 93); seg(776, 93, 776, 559); seg(732, 559, 776, 559); seg(732, 326, 808, 326, TRUE)
seg(1051, 326, 1130, 326, TRUE); seg(1550, 326, 1630, 326, TRUE); seg(1805, 408, 1805, 445, TRUE); seg(539, 677, 539, 634, TRUE, GRNC, "dashed")
render(c(0, 2000), c(805, 0), 6.5, 6.5*805/2000, "fig2_u.png")
# ------------------------------------------------------------------ Figure 3: three readings (Venn)
reset()
circle <- function(cx, cy, r, id) { a <- seq(0, 2*pi, length.out = 200); data.frame(x = cx + r*cos(a), y = cy + r*sin(a)) }
v <- ggplot() +
  geom_polygon(data = circle(284, 288, 264), aes(x, y), fill = alpha("#2C7BE5", .13), colour = "#2C7BE5", linewidth = .35) +
  geom_polygon(data = circle(772, 288, 264), aes(x, y), fill = alpha("#D55E00", .13), colour = "#D55E00", linewidth = .35) +
  geom_polygon(data = circle(528, 576, 264), aes(x, y), fill = alpha("#1A7A55", .13), colour = "#1A7A55", linewidth = .35)
rr3 <- rr(395, 333, 664, 420, 14, 1)
tx <- data.frame(x = c(190,190,865,865,528,528,528,528,302,302,761,761,529),
                 y = c(138,200,138,200,690,745,234,278,445,492,445,492,368),
                 label = c("ADMET","does the molecule reach\nthe target and is it tolerated?","Docking","does it fit\nthis site?","QSAR","what separates actives from inactives\nin this same assay?",
                           "profile + pose","plausible candidate,\nno class evidence","profile + class","prioritisable,\nno target hypothesis","pose + class","mechanistic hypothesis,\nno viability","candidate for\nassay"),
                 size = c(2.5,1.55,2.5,1.55,2.5,1.55,1.9,1.5,1.9,1.5,1.9,1.5,1.9),
                 face = c("bold","plain","bold","plain","bold","plain","bold","plain","bold","plain","bold","plain","bold"),
                 col = c("#14478F","#14478F","#8A3A00","#8A3A00","#0F5C3F","#0F5C3F","black","#444444","black","#444444","black","#444444","black"), stringsAsFactors = FALSE)
v <- v + geom_polygon(data = rr3, aes(x, y), fill = "white", colour = "black", linewidth = .35)
for (i in seq_len(nrow(tx))) v <- v + annotate("text", x = tx$x[i], y = tx$y[i], label = tx$label[i], size = tx$size[i], fontface = tx$face[i], colour = tx$col[i], family = FONT, lineheight = .95)
v <- v + scale_y_reverse(limits = c(840, 0), expand = c(0, 0)) + scale_x_continuous(limits = c(0, 1056), expand = c(0, 0)) + coord_fixed() + theme_void() +
  theme(plot.margin = margin(1, 1, 1, 1), plot.background = element_rect(fill = "white", colour = NA))
save_png(v, "fig3.png", 3.3, 3.3*840/1056)
