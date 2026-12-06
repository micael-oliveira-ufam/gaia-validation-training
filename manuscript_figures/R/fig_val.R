source("common.R")
# (a) re-docking RMSD (Table 8 of the article); (b,c) affinity surrogate, 5-fold GroupKFold by Murcko scaffold, out-of-fold.
rd <- tibble(PDB = factor(rep(c("5USF","9N68","4APN"), 2), levels = c("5USF","9N68","4APN")),
             Pose = factor(rep(c("Best of 9 poses","First pose"), each = 3), levels = c("Best of 9 poses","First pose")),
             rmsd = c(.41,1.58,2.31, 4.69,1.98,6.13))
pa <- ggplot(rd, aes(PDB, rmsd, fill = Pose)) +
  geom_col(position = position_dodge(.8), width = .72, colour = "black", linewidth = .25) +
  geom_text(aes(label = sprintf("%.2f", rmsd)), position = position_dodge(.8), vjust = -.4, size = 2.3, family = FONT) +
  geom_hline(aes(yintercept = 2.0, linetype = "2.0 Å criterion"), linewidth = .5) +
  scale_fill_manual(values = c("Best of 9 poses" = COL[["blue"]], "First pose" = COL[["sky"]]), name = NULL) +
  scale_linetype_manual(values = c("2.0 Å criterion" = "dashed"), name = NULL) +
  scale_y_continuous(limits = c(0, 7.6), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = "RMSD to crystal pose (Å)", title = "(a) Re-docking") + theme_pub(8) +
  theme(legend.position = "bottom", legend.box = "vertical", legend.margin = margin(0,0,0,0), legend.spacing.y = unit(0, "pt"))
tg <- c("5USF","2WUU","9N67","4JZX")
sp <- tibble(Target = factor(rep(tg, 2), levels = tg), Model = factor(rep(c("Baseline (global descriptors)","Dense network"), each = 4), levels = c("Baseline (global descriptors)","Dense network")),
             rho = c(.729,.689,.394,.628, .903,.917,.797,.886))
pb <- ggplot(sp, aes(Target, rho, fill = Model)) +
  geom_col(position = position_dodge(.8), width = .72, colour = "black", linewidth = .25) +
  geom_text(aes(label = sprintf("%.3f", rho)), position = position_dodge(.8), hjust = -.15, angle = 90, size = 2.1, family = FONT) +
  scale_fill_manual(values = c("Baseline (global descriptors)" = COL[["grey"]], "Dense network" = COL[["blue"]]), name = NULL) +
  scale_y_continuous(limits = c(0, 1.25), breaks = seq(0, 1, .25), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = expression("Spearman "*rho*" (out-of-fold)"), title = "(b) Rank correlation") + theme_pub(8) +
  theme(legend.position = "bottom", legend.margin = margin(0,0,0,0), legend.direction = "vertical")
# RMSE panel. Mean-predictor reference: predicting the training mean gives RMSE ~ SD of the target (Table 8, delta G column).
# Ridge-baseline RMSE for all four targets, from the metadata of each installed model (field "linha_de_base").
rm <- tibble(Target = factor(rep(tg, 3), levels = tg),
             Model = factor(rep(c("Mean predictor (RMSE ≈ SD)","Baseline (global descriptors)","Dense network"), each = 4),
                            levels = c("Mean predictor (RMSE ≈ SD)","Baseline (global descriptors)","Dense network")),
             rmse = c(1.13,1.17,1.82,1.16,  .770,.839,1.633,.957,  .468,.456,1.121,.553))
pc <- ggplot(rm, aes(Target, rmse, fill = Model)) +
  geom_col(position = position_dodge(.85), width = .78, colour = "black", linewidth = .25) +
  geom_text(aes(label = sprintf("%.2f", rmse)), position = position_dodge(.85), hjust = -.15, angle = 90, size = 2.0, family = FONT) +
  scale_fill_manual(values = c("Mean predictor (RMSE ≈ SD)" = "white", "Baseline (global descriptors)" = COL[["grey"]], "Dense network" = COL[["blue"]]), name = NULL) +
  scale_y_continuous(limits = c(0, 2.6), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = "RMSE (kcal/mol)", title = "(c) Error") + theme_pub(8) +
  theme(legend.position = "bottom", legend.margin = margin(0,0,0,0), legend.direction = "vertical")
save_png(pa + pb + pc + plot_layout(widths = c(.85, 1, 1.15)), "fig_val.png", 7.0, 3.5)
