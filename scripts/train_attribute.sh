#!/usr/bin/env bash
# Learn the "fat" concept from one image of a fat cat and a pair of prompts.
set -euo pipefail

python -m ata.train \
  --config          configs/infinity_2b.yaml \
  --mode            attribute \
  --image           examples/fat_cat.png \
  --prompt          "A fat cat sitting on the ground." \
  --general-prompt  "a cat sitting on the ground." \
  --output          outputs/fat_cat \
  --steps           2500 \
  "$@"
