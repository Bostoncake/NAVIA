# NAVIA

[ECCV 2026] NAVIA: Neutralizing Token Aggregation via Information Augmentation

**Neutralizing Token Aggregation via Information Augmentation for Efficient Test-Time Adaptation** · ECCV 2026

NAVIA adapts a vision transformer online as it merges redundant patch tokens. On ViT-B/16 and ViT-L/16 it updates the pretrained class embedding, a learned additive bias in selected transformer blocks, and LayerNorm affine parameters. The classifier stays frozen. On the class-token-free SigLIP backbone, the pooling head's frozen query distributes the learned bias across patch tokens before merging.

## Paper results

Top-1 accuracy (%) from Tables 1, 2 and 6 of the camera-ready paper. ImageNet-C averages the 15 corruptions at severity 5. GFLOPs and seconds per batch are from Table 1 for ViT and Table 6 for SigLIP.

| Backbone | Tokens merged per layer | ImageNet-C | ImageNet-R | ImageNet-V2 | ImageNet-Sketch | GFLOPs | s/batch |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT-B/16 | 4 | 70.7 | 68.8 | 75.5 | 53.6 | 14.29 | 0.32 |
| ViT-B/16 | 8 | 69.8 | 68.4 | 75.2 | 53.4 | 12.22 | 0.30 |
| ViT-L/16 | 2 | 71.9 | 72.0 | 76.4 | 57.7 | 50.15 | 0.51 |
| ViT-L/16 | 4 | 70.7 | 71.8 | 75.9 | 57.0 | 42.98 | 0.44 |
| SigLIP SO400M/14 | 8 | — | 91.1 | 81.3 | 69.7 | 262.2 | 4.91 |

The individual severity-5 accuracies from Table 1 are available in the [per-corruption results](configs/imagenet_c_top1.csv).

## Run a setting

Install the dependencies in a Python 3.12 environment with a compatible PyTorch build. The requirements select a timm version that includes the ImageNet-1K SigLIP classifier. The original ViT experiments used timm 0.9.10 and PyTorch 2.1.0.

```bash
python -m pip install -r requirements.txt
python evaluate.py --backbone base --r 4 --domain gaussian_noise \
  --clean /data/imagenet/val --target /data/imagenet-c/gaussian_noise/5
python evaluate.py --backbone large --r 2 --domain v2 \
  --clean /data/imagenet/val --target /data/imagenetv2-matched-frequency-format-val
python evaluate.py --backbone siglip --r 8 --domain rendition --lr-delta 0.05 \
  --clean /data/imagenet/val --target /data/imagenet-r
```

Each invocation starts a fresh model, evaluates one domain and prints sample-weighted top-1 accuracy. The default device is CUDA. The runner loads the tagged timm weights, or accepts a local classifier state dictionary via `--checkpoint`. ViT-B uses `augreg2_in21k_ft_in1k`, ViT-L uses `augreg_in21k_ft_in1k`, and SigLIP uses `vit_so400m_patch14_siglip_378.webli_ft_in1k`.

Point `--target` directly at the class directories for the selected corruption and severity, ImageNet-R, ImageNet-Sketch, or the original ImageNet validation split. ImageNet-R expects the standard 200 WordNet folders. ImageNet-V2 uses the matched-frequency split, with numeric class directories and JPEG files. Images are normalized with mean and standard deviation 0.5.

## Reproduction settings

[ViT presets](configs/vit.csv) contain 76 settings across two backbones, two compression levels per backbone, the 15 ImageNet-C corruptions and four individual domains (`rendition`, `v2`, `sketch`, `original`). Each row gives the learning rate of the input class token, the learning rate of the block biases, and the zero-based block indices that receive a bias.

The CSV follows the executable arrays in the four ViT best-parameter launchers at submission commit `002eb37` (ECCV rebuttal). Those values sometimes extend beyond the search ranges summarized in Appendix A.2. The optional `lr_cls_script_note` column preserves the learning rates annotated “actual best” in those scripts. The runner uses `lr_cls` for the archived launch configuration.

SigLIP uses batch size 16, six shallow bias layers, r=8, beta=1, and LayerNorm learning rate 0.005. The archived search covers `rendition`, `v2`, `sketch` and `original` with bias learning rates 0.01 and 0.05. The ImageNet-R efficiency launcher uses 0.05. The archive does not identify the winning rate per domain for Table 6, so the runner requires an explicit candidate.

All three backbones use SGD with momentum 0.9, LayerNorm learning rate 0.005, discrepancy weight 30 and default seed 2020. ViT-B uses batch size 64 and ViT-L uses 32. The submitted code estimates reference means and sample standard deviations from the clean ImageNet validation loader, using the full loader for ViT and the first shuffled batch for SigLIP. Clean labels are unused. Each target batch is scored before its update. The loss combines prediction entropy with mean-squared error on per-layer feature means and standard deviations. SigLIP follows the archived two forward paths for MAP statistics and classifier logits.

## Credits

The token merging implementation derives from [ToMe](https://github.com/facebookresearch/ToMe). The feature-statistics alignment and ImageNet evaluation pipeline build on the submission's FOA-derived code. The inherited license is included in [LICENSE](LICENSE).
