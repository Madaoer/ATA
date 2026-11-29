#!/usr/bin/env bash
# Add "fat"-ness to new cats generated from a plain prompt.
set -euo pipefail

python -m ata.apply \
  --config           configs/infinity_2b.yaml \
  --attribute        outputs/fat_cat/deltas.pt \
  --prompt           "a cat sitting on the ground." \
  --attribute-scale  3 \
  --weights          0,1,1.5 \
  --seeds            1 \
  --output           outputs/fat_cat_on_cats \
  "$@"
