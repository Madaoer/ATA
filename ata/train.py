"""Train a Delta-Mod network on one image. Infinity-2B stays frozen.

Every step, Infinity reconstructs the training image with teacher forcing, and the Delta-Mod
network turns Infinity's features of that image into vectors that are added to text tokens.

--mode attribute  (learn an attribute direction, e.g. "fat"; 2 slots d1, d2)
    pass 1, specific prompt "A fat cat sitting on the ground.":  token 1 ("fat") gets d1
    pass 2, general prompt  "a cat sitting on the ground.":      token 1 ("a")   gets d1 + d2
    Both passes reconstruct the same image, so d2 learns what the general prompt is missing:
    the attribute. d2 is the direction that ata.apply adds to other prompts.

--mode reconstruction  (reconstruct one image; one slot per prompt token)
    one pass with the prompt; every token except the final '</s>' gets its own delta.

Output folder:
    delta_net.pth   weights of the Delta-Mod network
    deltas.pt       the vectors it gives for the training image (input of ata.apply)
"""
import argparse
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from ata.model import (DeltaNet, copy_cond, encode_prompt, get_scale_schedule, load_config, load_image,
                       load_infinity, load_text_encoder, load_vae, prompt_tokens, token_delta)
from infinity.models.bitwise_self_correction import BitwiseSelfCorrection


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--mode', choices=['attribute', 'reconstruction'], required=True)
    p.add_argument('--image', required=True, help='the training image')
    p.add_argument('--prompt', required=True, help='prompt of the image; in attribute mode it names the attribute')
    p.add_argument('--general-prompt', default=None, help='attribute mode: the same prompt without the attribute')
    p.add_argument('--token-index', type=int, default=1,
                   help='attribute mode: token that gets the deltas, in both prompts (1 = "fat" / "a")')
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=2500)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def scale_weights(scale_schedule, device):
    """Per-token loss weights: tokens of a h x w scale get weight 64 / h (so coarse scales count more), sum 1."""
    last = np.sqrt(np.prod(scale_schedule[-1]))
    w = torch.cat([torch.full((t * h * w_,), last / np.sqrt(t * h * w_)) for t, h, w_ in scale_schedule])
    return (w / w.sum()).to(device)[None]


def bit_loss(logits_BLV, gt_BLd, lw):
    """Cross-entropy on each of the 32 bits of every token, averaged over bits, weighted over tokens."""
    B, L, _ = logits_BLV.shape
    ce = F.cross_entropy(logits_BLV.reshape(B, L, -1, 2).permute(0, 3, 1, 2), gt_BLd, reduction='none')
    return ce.mean(dim=-1).mul(lw).sum(dim=-1).mean()


def teacher_forcing_input(vae, bsc, image, scale_schedule):
    """Infinity's teacher-forced input of all scales (with bitwise self-correction) and the target bits."""
    with torch.autocast('cuda', enabled=False), torch.no_grad():
        raw_features, _, _ = vae.encode_for_raw_features(image, scale_schedule=scale_schedule)
    x_BLC, gt_ms_idx_Bl = bsc.flip_requant(scale_schedule, image, raw_features, image.device)
    return x_BLC, torch.cat(gt_ms_idx_Bl, dim=1).long()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    tc = cfg['train']
    attribute = args.mode == 'attribute'
    if attribute and not args.general_prompt:
        raise SystemExit('--general-prompt is required in attribute mode')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    tokenizer, t5 = load_text_encoder(cfg['weights']['t5'])
    specific = encode_prompt(tokenizer, t5, args.prompt)
    general = encode_prompt(tokenizer, t5, args.general_prompt) if attribute else None
    tokens = prompt_tokens(tokenizer, args.prompt)
    if attribute:
        g_tokens = prompt_tokens(tokenizer, args.general_prompt)
        print(f'[tokens] specific: {tokens}\n[tokens] general:  {g_tokens}\n'
              f'[tokens] deltas go to token {args.token_index}: {tokens[args.token_index]!r} / {g_tokens[args.token_index]!r}')
        num_slots = 2
    else:
        num_slots = len(tokens) - 1  # one delta per token, except '</s>'
        print(f'[tokens] {tokens}\n[tokens] one delta for each of the first {num_slots} tokens')
    del t5
    torch.cuda.empty_cache()

    # Build the Delta-Mod network first, so it gets PyTorch's default init.
    delta_net = DeltaNet(num_slots, d_model=cfg['delta_net']['d_model'], n_heads=cfg['delta_net']['n_heads']).cuda().train()
    vae = load_vae(cfg['weights']['vae'])
    gpt = load_infinity(cfg['weights']['infinity'], vae, cfg['resolution'], training=True,
                        text_drop_rate=tc['text_drop_rate'], drop_path_rate=tc['drop_path_rate'])
    scale_schedule, size = get_scale_schedule(cfg['resolution'])
    image = load_image(args.image, size)
    lw = scale_weights(scale_schedule, 'cuda')
    bsc = BitwiseSelfCorrection(vae, SimpleNamespace(noise_apply_layers=tc['bsc_layers'], noise_apply_strength=tc['bsc_strength'],
                                                     noise_apply_requant=1, apply_spatial_patchify=0, debug_bsc=0))
    opt = torch.optim.AdamW(delta_net.parameters(), lr=tc['lr'], betas=tuple(tc['betas']),
                            weight_decay=tc['weight_decay'], fused=True)
    k = args.token_index

    t0 = time.time()
    for step in range(1, args.steps + 1):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            x_BLC, gt_BLd = teacher_forcing_input(vae, bsc, image, scale_schedule)
            # One copy of the specific prompt serves the feature pass and pass 1, as in Infinity's trainer.
            cond = copy_cond(specific)
            with torch.no_grad():
                _, features = gpt(cond, x_BLC, scale_schedule=scale_schedule, return_features=True)
            deltas = delta_net(features)[0]  # [num_slots, 2048]
            if attribute:
                d1, d2 = deltas[0], deltas[1]
                logits_1 = gpt(cond, x_BLC, scale_schedule=scale_schedule, text_delta=token_delta(d1, k))
                logits_2 = gpt(copy_cond(general), x_BLC, scale_schedule=scale_schedule, text_delta=token_delta(d1 + d2, k))
                loss_1, loss_2 = bit_loss(logits_1, gt_BLd, lw), bit_loss(logits_2, gt_BLd, lw)
                loss = loss_1 + loss_2
            else:
                logits = gpt(cond, x_BLC, scale_schedule=scale_schedule, text_delta=deltas)
                loss = bit_loss(logits, gt_BLd, lw)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(delta_net.parameters(), tc['grad_clip'])
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 10 == 0 or step == 1:
            parts = f'specific {loss_1.item():.4f}  general {loss_2.item():.4f}' if attribute else ''
            print(f'[step {step}/{args.steps}] loss {loss.item():.4f}  {parts}  grad_norm {grad_norm.item():.3f}  '
                  f'{(time.time() - t0) / step:.2f}s/step', flush=True)
        if step % args.save_every == 0 and step != args.steps:
            torch.save(delta_net.state_dict(), out / f'delta_net_step{step}.pth')
    torch.save(delta_net.state_dict(), out / 'delta_net.pth')

    # Deltas for the training image: teacher-forced features, no bit flips, no text drop.
    gpt.eval()
    gpt.cond_drop_rate = 0.0
    delta_net.eval()
    clean = SimpleNamespace(noise_apply_layers=-1, noise_apply_strength=-1, noise_apply_requant=1, apply_spatial_patchify=0, debug_bsc=0)
    with torch.autocast('cuda', dtype=torch.bfloat16), torch.no_grad():
        x_BLC, _ = teacher_forcing_input(vae, BitwiseSelfCorrection(vae, clean), image, scale_schedule)
        _, features = gpt(copy_cond(specific), x_BLC, scale_schedule=scale_schedule, return_features=True)
        deltas = delta_net(features)[0]
    info = dict(mode=args.mode, image=str(Path(args.image).resolve()), prompt=args.prompt,
                general_prompt=args.general_prompt, token_index=args.token_index if attribute else None,
                tokens=tokens, steps=args.steps, seed=args.seed)
    torch.save(dict(deltas=deltas.cpu(), **info), out / 'deltas.pt')
    (out / 'train_info.json').write_text(json.dumps(info, indent=2, ensure_ascii=False))
    norms = ', '.join(f'{v:.1f}' for v in deltas.float().norm(dim=-1).tolist())
    print(f'[done] {out / "deltas.pt"}  shape {tuple(deltas.shape)}  norms [{norms}]  {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
