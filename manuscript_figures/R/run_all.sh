#!/bin/sh
export LC_ALL=C.UTF-8
for f in fig_qsar fig_scaf fig_val fig_size diagrams toc; do Rscript $f.R; done
