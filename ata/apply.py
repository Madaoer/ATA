"""Generate images with a learned semantic direction.

The direction, scaled by each weight, is added to one prompt token from --attribute-scale on.
With --reconstruction, the reconstruction deltas are added from --reconstruction-scale on, so a real
image is redrawn first. Weight 0 gives the plain prompt or the plain reconstruction.
"""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from ata.model import (encode_prompt, get_scale_schedule, load_config, load_infinity, load_text_encoder,
                       load_vae, prompt_tokens, token_delta)


def parse_list(text, cast):
    out = []
    for item in str(text).split(','):
        item = item.strip()
        if '-' in item and cast is int:
            a, b = item.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif item:
            out.append(cast(item))
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--attribute', required=True, help='deltas.pt from attribute training')
    p.add_argument('--reconstruction', default=None, help='deltas.pt from reconstruction training (optional)')
    p.add_argument('--prompt', required=True)
    p.add_argument('--token-index', type=int, default=1, help='prompt token that gets the direction')
    p.add_argument('--slot', type=int, default=1, help='slot of the attribute deltas that holds the direction (d2)')
    p.add_argument('--attribute-scale', default='3',
                   help='scale(s) from which the direction is added (0 = the coarsest, 1x1), e.g. 3 or 3,4')
    p.add_argument('--reconstruction-scale', type=int, default=0,
                   help='scale from which the reconstruction deltas are added (default 0, the first scale)')
    p.add_argument('--weights', default='0,1,1.5', help='direction weights, e.g. 0,1,1.5')
    p.add_argument('--seeds', default='1', help='e.g. 1, 1-4 or 1,7,9')
    p.add_argument('--output', required=True)
    return p.parse_args()


def load_deltas(path):
    obj = torch.load(path, map_location='cuda', weights_only=True)
    info = obj if isinstance(obj, dict) else {}
    d = obj['deltas'] if isinstance(obj, dict) else obj
    if d.dim() == 3:  # [1, K, C]
        d = d[0]
    return d.to(torch.bfloat16), info


@torch.no_grad()
def sample(gpt, vae, cond, scale_schedule, sc, seed, text_deltas=None):
    """One Infinity sample; text_deltas maps a scale index to text-token offsets. Returns RGB uint8 [H, W, 3]."""
    n = len(scale_schedule)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
        _, _, imgs = gpt.autoregressive_infer_cfg(
            vae=vae, scale_schedule=scale_schedule, label_B_or_BLT=cond, g_seed=seed, B=1,
            cfg_sc=3, cfg_list=[sc['cfg']] * n, tau_list=[sc['tau']] * n, top_k=sc['top_k'], top_p=sc['top_p'],
            returns_vemb=1, cfg_insertion_layer=[0], vae_type=32, ret_img=True, inference_mode=True,
            text_deltas=text_deltas)
    return imgs[0].cpu().numpy()[..., ::-1]  # Infinity returns BGR


def save_grid(path, rows, row_labels, col_labels, tile=256):
    pad, top, left = 4, 24, 110
    W, H = left + len(col_labels) * (tile + pad), top + len(rows) * (tile + pad)
    grid = Image.new('RGB', (W, H), 'white')
    draw = ImageDraw.Draw(grid)
    for j, label in enumerate(col_labels):
        draw.text((left + j * (tile + pad) + 4, 6), label, fill='black')
    for i, (files, label) in enumerate(zip(rows, row_labels)):
        y = top + i * (tile + pad)
        draw.text((4, y + tile // 2), label, fill='black')
        for j, f in enumerate(files):
            grid.paste(Image.open(f).resize((tile, tile), Image.LANCZOS), (left + j * (tile + pad), y))
    grid.save(path, quality=90)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    weights, seeds, scales = parse_list(args.weights, float), parse_list(args.seeds, int), parse_list(args.attribute_scale, int)

    tokenizer, t5 = load_text_encoder(cfg['weights']['t5'])
    cond = encode_prompt(tokenizer, t5, args.prompt)
    tokens = prompt_tokens(tokenizer, args.prompt)
    del t5
    print(f'[tokens] {tokens}\n[tokens] the direction goes to token {args.token_index}: {tokens[args.token_index]!r}')

    attr, attr_info = load_deltas(args.attribute)
    direction = attr[args.slot]
    print(f'[direction] {args.attribute} slot {args.slot}, norm {direction.float().norm():.1f}, '
          f'trained on {attr_info.get("prompt", "?")!r} / {attr_info.get("general_prompt", "?")!r}')
    recon = None
    if args.reconstruction:
        recon, recon_info = load_deltas(args.reconstruction)
        if recon.shape[0] > len(tokens) - 1:
            raise SystemExit(f'reconstruction has {recon.shape[0]} deltas but the prompt has only {len(tokens) - 1} tokens before </s>')
        if recon_info.get('prompt') not in (None, args.prompt):
            print(f'[warning] reconstruction was trained with prompt {recon_info["prompt"]!r}')

    vae = load_vae(cfg['weights']['vae'])
    gpt = load_infinity(cfg['weights']['infinity'], vae, cfg['resolution'], training=False)
    scale_schedule, _ = get_scale_schedule(cfg['resolution'])
    for scale in scales:
        if not 0 <= scale < len(scale_schedule):
            raise SystemExit(f'--attribute-scale must be in 0..{len(scale_schedule) - 1}')
    if not 0 <= args.reconstruction_scale < len(scale_schedule):
        raise SystemExit(f'--reconstruction-scale must be in 0..{len(scale_schedule) - 1}')

    rows, grid_rows, grid_labels = [], [], []
    for seed in seeds:
        for scale in scales:
            files = []
            for w in weights:
                text_deltas = {args.reconstruction_scale: recon} if recon is not None else {}
                if w != 0:
                    d = token_delta(direction * w, args.token_index)
                    if scale in text_deltas:  # same scale as the reconstruction: add both at once
                        merged = text_deltas[scale].clone()
                        merged[:len(d)] += d
                        d = merged
                    text_deltas[scale] = d
                rgb = sample(gpt, vae, cond, scale_schedule, cfg['sample'], seed, text_deltas or None)
                f = (out / f'seed{seed}_scale{scale}_w{w:g}.png').resolve()
                Image.fromarray(rgb).save(f)
                files.append(f)
                rows.append(dict(seed=seed, attribute_scale=scale, reconstruction_scale=args.reconstruction_scale if recon is not None else '', weight=w, prompt=args.prompt, image=str(f),
                                 attribute=str(Path(args.attribute).resolve()),
                                 reconstruction=str(Path(args.reconstruction).resolve()) if args.reconstruction else ''))
                print(f'[saved] {f}', flush=True)
            grid_rows.append(files)
            grid_labels.append(f'seed {seed}\nattribute scale {scale}')

    with open(out / 'results.csv', 'w', newline='') as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    base = 'reconstruction' if recon is not None else 'no direction'
    save_grid(out / 'grid.jpg', grid_rows, grid_labels, [f'w {w:g}' + (f' ({base})' if w == 0 else '') for w in weights])
    print(f'[done] {len(rows)} images, {out / "results.csv"}, {out / "grid.jpg"}')


if __name__ == '__main__':
    main()
