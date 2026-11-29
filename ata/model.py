"""Model parts of ATA.

- DeltaNet: the Delta-Mod network. It reads Infinity's last-layer features of an image and
  outputs K vectors that are added to text tokens (after Infinity's text projection).
- token_delta / text-token offsets: how those vectors are placed on the text tokens.
- Loaders for Infinity-2B, its BSQ VAE and the FLAN-T5-XL text encoder.
"""
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision.transforms.functional import to_tensor

from infinity.models.infinity import Infinity
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w

TextCond = tuple  # (kv_compact [num_tokens, 2048], lens, cu_seqlens_k, max_seqlen_k), Infinity's text input


# ----------------------------------------------------------------------------- Delta-Mod network

class DeltaNet(nn.Module):
    """K learnable query slots cross-attend over the Infinity features of an image.

    Input:  features [B, L, feat_dim] (last-layer features of all scales).
    Output: deltas   [B, K, out_dim], one vector per slot, added to text tokens.
    """

    def __init__(self, num_slots: int, feat_dim: int = 2048, out_dim: int = 2048, d_model: int = 1024, n_heads: int = 8):
        super().__init__()
        self.pre = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d_model))
        self.slots = nn.Parameter(torch.randn(1, num_slots, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.post = nn.Sequential(nn.GELU(), nn.Linear(d_model, out_dim))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        h = self.pre(features)
        q = self.slots.expand(features.shape[0], -1, -1)
        out, _ = self.attn(query=q, key=h, value=h, need_weights=False)
        return self.post(out)


def token_delta(vec: torch.Tensor, token_index: int) -> torch.Tensor:
    """Offsets [token_index + 1, C] that add `vec` to one text token and leave the tokens before it unchanged."""
    return F.pad(vec.reshape(1, -1), (0, 0, token_index, 0))


# ----------------------------------------------------------------------------- config, image, text

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_scale_schedule(resolution: str):
    """The 13 scales [(1, h, w), ...] of a square image and its pixel size."""
    entry = dynamic_resolution_h_w[1.0][resolution]
    scales = [(1, h, w) for (_, h, w) in entry['scales']]
    return scales, scales[-1][1] * 16


def load_image(path: str, size: int) -> torch.Tensor:
    """Resize the short side to `size`, crop the centre, scale to [-1, 1]. Returns [1, 3, size, size] on the GPU."""
    img = Image.open(path).convert('RGB')
    w, h = img.size
    if w / h <= 1:  # same arithmetic as Infinity's data loader
        new_w, new_h = size, int(size / (w / h))
    else:
        new_w, new_h = int((w / h) * size), size
    arr = np.array(img.resize((new_w, new_h), resample=Image.LANCZOS))
    top, left = (new_h - size) // 2, (new_w - size) // 2
    x = to_tensor(arr[top:top + size, left:left + size])
    return x.add(x).add_(-1).unsqueeze(0).cuda()


def load_text_encoder(path: str):
    from transformers import AutoTokenizer, T5EncoderModel
    tokenizer = AutoTokenizer.from_pretrained(path, legacy=True)
    tokenizer.model_max_length = 512
    encoder = T5EncoderModel.from_pretrained(path, torch_dtype=torch.float16).cuda().eval().requires_grad_(False)
    return tokenizer, encoder


@torch.no_grad()
def encode_prompt(tokenizer, encoder, prompt: str) -> TextCond:
    tokens = tokenizer(text=[prompt], max_length=tokenizer.model_max_length, padding='max_length',
                       truncation=True, return_tensors='pt')
    ids, mask = tokens.input_ids.cuda(), tokens.attention_mask.cuda()
    feats = encoder(input_ids=ids, attention_mask=mask)['last_hidden_state'].float()
    lens = mask.sum(dim=-1).tolist()
    cu_seqlens_k = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    kv_compact = torch.cat([f[:n] for n, f in zip(lens, feats.unbind(0))], dim=0)
    return kv_compact, lens, cu_seqlens_k, max(lens)


def prompt_tokens(tokenizer, prompt: str):
    """T5 tokens of a prompt, including the final '</s>'."""
    return tokenizer.convert_ids_to_tokens(tokenizer(prompt).input_ids)


def copy_cond(cond: TextCond) -> TextCond:
    # Infinity's training forward overwrites the text in place when it drops it, so pass a copy.
    kv_compact, lens, cu_seqlens_k, max_seqlen_k = cond
    return kv_compact.clone(), lens, cu_seqlens_k, max_seqlen_k


# ----------------------------------------------------------------------------- Infinity and its VAE

def load_vae(path: str):
    from infinity.models.bsq_vae.vae import vae_model
    return vae_model(path, 'dynamic', 32, 2 ** 32, patch_size=16,
                     encoder_ch_mult=[1, 2, 4, 4, 4], decoder_ch_mult=[1, 2, 4, 4, 4], test_mode=True).cuda()


@contextmanager
def _skip_default_init():
    # Every weight is overwritten by the checkpoint, so skip PyTorch's slow default init.
    saved = nn.Linear.reset_parameters, nn.LayerNorm.reset_parameters
    nn.Linear.reset_parameters = nn.LayerNorm.reset_parameters = lambda self: None
    try:
        yield
    finally:
        nn.Linear.reset_parameters, nn.LayerNorm.reset_parameters = saved


def load_infinity(path: str, vae, resolution: str, training: bool = False,
                  text_drop_rate: float = 0.1, drop_path_rate: float = 0.1) -> Infinity:
    """Infinity-2B with its official settings.

    training=True: fp32 weights, flex attention over the full sequence, train mode (for teacher-forced passes).
    training=False: bf16 blocks with a KV cache, eval mode (for sampling).
    """
    kw = dict(
        vae_local=vae, depth=32, embed_dim=2048, num_heads=16, mlp_ratio=4, block_chunks=8,
        drop_path_rate=drop_path_rate, cond_drop_rate=text_drop_rate,
        text_channels=2048, text_maxlen=512, shared_aln=True, raw_scale_schedule=None,
        checkpointing='full-block', customized_flash_attn=False, fused_norm=True, pad_to_multiplier=128,
        add_lvl_embeding_only_first_block=1, use_bit_label=1, rope2d_each_sa_layer=1, rope2d_normalized_by_hw=2,
        pn=resolution, apply_spatial_patchify=0, train_h_div_w_list=[1.0],
    )
    if training:
        kw.update(use_flex_attn=True, batch_size=1, always_training_scales=100)
        with _skip_default_init():
            model = Infinity(**kw)
    else:
        kw.update(use_flex_attn=False, inference_mode=True)
        with _skip_default_init(), torch.autocast('cuda', dtype=torch.bfloat16), torch.no_grad():
            model = Infinity(**kw)
            for block in model.unregistered_blocks:
                block.bfloat16()
    model = model.cuda()
    state = torch.load(path, map_location='cuda', weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f'weights missing from {path}: {missing}')
    if unexpected:
        print(f'[infinity] unused keys in {path}: {unexpected}')
    model.rng = torch.Generator(device='cuda')
    model.requires_grad_(False)
    return model.train() if training else model.eval()
