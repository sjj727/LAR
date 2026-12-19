# Figure 1: cumulative channels and array restrictions.
library(ggplot2)
library(patchwork)

args <- commandArgs(trailingOnly = TRUE)
table_dir <- args[1]
figure_dir <- args[2]

state <- read.csv(file.path(table_dir, "state_restrictions.csv"))
array <- read.csv(file.path(table_dir, "array_restrictions.csv"))

task_labels <- c(wikimia = "WikiMIA", aidetect = "AI detection")
task_colors <- c(wikimia = "#277DA1", aidetect = "#D1495B")
order_labels <- c(first = "LAR-1", second = "LAR-2")
order_colors <- c(first = "#277DA1", second = "#D1495B")
order_shapes <- c(first = 16, second = 15)
variant_labels <- c(
  raw = "Raw",
  raw_bos = "+ BOS contrast",
  standardized = "+ standardized",
  calibrated = "+ slope"
)
restriction_labels <- c(
  boundary = "Full-context\ncells",
  interior = "Shorter-context\ncells",
  complete = "Complete\narray"
)

base_theme <- theme_classic(base_family = "serif", base_size = 9) +
  theme(
    plot.title = element_text(size = 10, hjust = 0.5, margin = margin(b = 5)),
    plot.tag = element_text(face = "bold", size = 10),
    plot.tag.position = c(0, 1),
    axis.title = element_text(size = 9),
    axis.text = element_text(size = 8, color = "black"),
    panel.grid.major.y = element_line(color = "#D9D9D9", linewidth = 0.35),
    legend.title = element_blank(),
    legend.text = element_text(size = 8),
    legend.key.width = unit(12, "pt"),
    legend.position = c(0.15, 0.88),
    plot.margin = margin(9, 7, 5, 11)
  )

channel_panel <- function(task, title, tag, show_legend) {
  current <- state[state$task == task, ]
  current$variant <- factor(current$variant, levels = names(variant_labels))
  current$order <- factor(current$order, levels = c("first", "second"))
  ggplot(current, aes(variant, auc, color = order, shape = order, group = order)) +
    geom_line(linewidth = 0.75) +
    geom_point(size = 2.6) +
    scale_x_discrete(labels = variant_labels, drop = FALSE) +
    scale_color_manual(values = order_colors, labels = order_labels) +
    scale_shape_manual(values = order_shapes, labels = order_labels) +
    scale_y_continuous(
      limits = if (task == "wikimia") c(0.65, 0.98) else c(0.90, 1.00),
      breaks = if (task == "wikimia") seq(0.65, 0.95, 0.05) else seq(0.90, 1.00, 0.02)
    ) +
    labs(x = NULL, y = "Out-of-fold AUC", title = title, tag = tag) +
    base_theme +
    theme(
      axis.text.x = element_text(angle = 22, hjust = 1),
      legend.position = if (show_legend) c(0.18, 0.88) else "none"
    )
}

restriction_panel <- function(order, title, tag, show_legend) {
  current <- array[array$order == order, ]
  current$variant <- factor(current$variant, levels = names(restriction_labels))
  current$task <- factor(current$task, levels = names(task_labels))
  ggplot(current, aes(variant, auc, color = task, group = task)) +
    geom_line(linewidth = 0.75, position = position_dodge(width = 0.12)) +
    geom_point(size = 2.6, position = position_dodge(width = 0.12)) +
    scale_x_discrete(labels = restriction_labels, drop = FALSE) +
    scale_color_manual(values = task_colors, labels = task_labels) +
    scale_y_continuous(limits = c(0.78, 0.995), breaks = seq(0.80, 0.975, 0.025)) +
    labs(
      x = NULL,
      y = if (order == "first") "LAR-1 AUC" else "LAR-2 AUC",
      title = title,
      tag = tag
    ) +
    base_theme +
    theme(legend.position = if (show_legend) c(0.78, 0.88) else "none")
}

p_a <- channel_panel("wikimia", "WikiMIA: cumulative channel groups", "A", TRUE)
p_b <- channel_panel("aidetect", "AI detection: cumulative channel groups", "B", FALSE)
p_c <- restriction_panel("first", "LAR-1: array-cell restrictions", "C", TRUE)
p_d <- restriction_panel("second", "LAR-2: array-cell restrictions", "D", FALSE)
figure <- (p_a | p_b) / (p_c | p_d)

dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
ggsave(file.path(figure_dir, "figure_mechanism.pdf"), figure, width = 7.25, height = 5.5, device = cairo_pdf)
ggsave(file.path(figure_dir, "figure_mechanism.png"), figure, width = 7.25, height = 5.5, dpi = 300, bg = "white")
