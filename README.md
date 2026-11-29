<h1 align="center">
  <img src="assets/icon.svg" height="60" align="absmiddle" alt="" />&nbsp;Attribute Token Arithmetic
</h1>

<p align="center"><b>Disentangled and Continuous Semantic Control for Visual Autoregressive Models</b></p>

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](https://arxiv.org/pdf/2608.28082)
[![arXiv](https://img.shields.io/badge/arXiv-2608.28082-red)](https://arxiv.org/abs/2608.28082)
[![ECCV](https://img.shields.io/badge/ECCV-2026-blue)](https://eccv.ecva.net/)

</div>

> #### [Attribute Token Arithmetic: Disentangled and Continuous Semantic Control for Visual Autoregressive Models](https://arxiv.org/abs/2608.28082)
>
> ##### [Xindi Yang](https://madaoer.github.io/), [Yicheng Wu](https://ycwu1997.github.io/eli/)&dagger;, [Cheng Zhang](https://chengzhag.github.io/), [Jianfei Cai](https://jianfei-cai.github.io/), [Tien-Tsin Wong](https://ttwong12.github.io/)  (&dagger; corresponding author)

<p align="center">
  <img src="assets/teaser.gif" width="100%" alt="How ATA learns the semantic direction of the fat concept from one image and adds it to a new cat and a chair" />
</p>

ATA specifies semantic directions corresponding to visual attributes (e.g., aging, fatness, emotion) directly within the pretrained
autoregressive latent space. These directions can be learned from a single reference image, without model retraining or large-scale supervision.
During generation, attributes can be continuously adjusted and compositionally combined through simple arithmetic operations with other attribute tokens.

## 🛠️ Setup

### Requirements

- Linux with an NVIDIA GPU (H100 recommended)
- Python 3.10 and PyTorch 2.5.1 (CUDA 12.4)

### Installation

```bash
git clone https://github.com/Madaoer/ATA.git
cd ATA
micromamba create -n ata python=3.10 -y
micromamba activate ata
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation   # after torch; compiles if no prebuilt wheel fits your machine
```

### Checkpoints

| Weights | Source | Files |
| --- | --- | --- |
| Infinity-2B | [`FoundationVision/Infinity`](https://huggingface.co/FoundationVision/Infinity) | `infinity_2b_reg.pth` |
| BSQ VAE | [`FoundationVision/Infinity`](https://huggingface.co/FoundationVision/Infinity) | `infinity_vae_d32reg.pth` |
| FLAN-T5-XL | [`google/flan-t5-xl`](https://huggingface.co/google/flan-t5-xl) | text encoder |

```bash
bash scripts/download_weights.sh    # into weights/
```

## 🏋️ Training

```bash
bash scripts/train_attribute.sh
```

`scripts/train_attribute.sh` learns the "fat" concept from `examples/fat_cat.png` with the paired prompts `A fat cat sitting on the ground.` and `a cat sitting on the ground.`.

For your own attribute, change the image and the paired prompts in the script. The paired prompts should differ only in the attribute word, as in the example.

## 🚀 Inference

`ata.apply` generates an image from a prompt and adds the learned semantic direction, scaled by a weight, to one prompt token from scale `--attribute-scale` on. A larger weight gives a stronger attribute; weight 0 gives the plain prompt.

```bash
bash scripts/apply_to_cat.sh
```

New cats generated from `a cat sitting on the ground.` become fat.

| Option | Meaning |
| --- | --- |
| `--weights` | strengths of the semantic direction, e.g. `0,1,1.5`; 0 gives the plain prompt (or the plain reconstruction) |
| `--attribute-scale` | scale from which the semantic direction is added (0 is the coarsest, 1×1); an earlier scale changes the shape more, a later one keeps more of the layout |
| `--token-index` | prompt token that gets the semantic direction (default 1, "a" in "a cat ...") |

Arguments added after a script override its settings, e.g. `--weights 0,1,2`. Each run writes the images, `results.csv` and `grid.jpg` into the output folder, e.g. `outputs/fat_cat_on_cats/`. All options are listed by `python -m ata.apply -h`.

### Cross-Category Transfer

```bash
bash scripts/apply_to_chair.sh
```

Although "fat"-ness is not a native attribute of chairs, ATA can still transfer the "fat" concept learned from a cat to a real chair, `examples/chair.png`. The script first reconstructs the chair, then adds the semantic direction.

## 📖 Citation

```bibtex
@inproceedings{yang2026attribute,
  title={Attribute Token Arithmetic: Disentangled and Continuous Semantic Control for Visual Autoregressive Models},
  author={Yang, Xindi and Wu, Yicheng and Zhang, Cheng and Cai, Jianfei and Wong, Tien-Tsin},
  booktitle={European Conference on Computer Vision},
  pages={297--314},
  year={2026},
  organization={Springer}
}
```

## ✨ Acknowledgement

We adapt the code of [Infinity](https://github.com/FoundationVision/Infinity) (MIT license) in `infinity/`. Thanks to the authors for their great work!
