#!/usr/bin/env bash
# Download Infinity-2B, its VAE and FLAN-T5-XL into weights/.
set -euo pipefail
mkdir -p weights

huggingface-cli download FoundationVision/Infinity \
  infinity_2b_reg.pth infinity_vae_d32reg.pth \
  --local-dir weights
huggingface-cli download google/flan-t5-xl \
  --include "*.json" "*.safetensors" "spiece.model" \
  --local-dir weights/flan-t5-xl
