# infinity/

Copied from [FoundationVision/Infinity](https://github.com/FoundationVision/Infinity) (MIT license, see `LICENSE`), commit `9f9fcd1`.
Only the files ATA uses are kept. The only changed file is `models/infinity.py`; the changes are marked `[ATA]`:

- `add_text_delta`: adds per-token offsets to the projected text tokens.
- `Infinity.forward(..., text_delta=None, return_features=False)`: training passes with deltas; returns the last-layer features.
- `Infinity.autoregressive_infer_cfg(..., text_deltas=None)`: sampling with deltas, each from its own scale on.
