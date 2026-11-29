#!/usr/bin/env bash
# Cross-category transfer: add "fat"-ness to a real chair.
# First reconstruct the chair, then add the semantic direction on top of the reconstruction.
set -euo pipefail
PROMPT="a chair with a cushion on the ground."

python -m ata.train \
  --config  configs/infinity_2b.yaml \
  --mode    reconstruction \
  --image   examples/chair.png \
  --prompt  "${PROMPT}" \
  --output  outputs/chair \
  --steps   2500

python -m ata.apply \
  --config                configs/infinity_2b.yaml \
  --attribute             outputs/fat_cat/deltas.pt \
  --reconstruction        outputs/chair/deltas.pt \
  --prompt                "${PROMPT}" \
  --reconstruction-scale  0 \
  --attribute-scale       3 \
  --weights               0,1.5,1.7,2 \
  --seeds                 1 \
  --output                outputs/fat_chair \
  "$@"
