# Reconstruction, Super-Resolution, and Denoising of Portable Low-Field MRI Images

Code for the paper. The pipeline: an undersampled 1.5 mm scan is reconstructed by ISTA-Net+, super-resolved to
0.94 mm by flow matching under hard data consistency (noise only in the unmeasured k-space), and denoised by the
pretrained SNRAware. Everything is trained and evaluated on M4Raw (0.3 T, T2-weighted), matched to the geometry of a
47 mT portable scanner.

## Setup

```
uv sync
```

SNRAware (inference only): download the large model from https://huggingface.co/microsoft/SNRAware into
`models/snraware/large/` (`snraware_large_model.pts`, `snraware_large_model.yaml`).

## Data

M4Raw multicoil raw k-space (https://github.com/mylyu/M4Raw), the folders `multicoil_train`, `multicoil_val` and
`multicoil_test` in `data/`. Per folder:

```
python -m src.m4raw.organize data/multicoil_train                                 # one folder per subject
python -m src.m4raw.coil_combine data/multicoil_train --n-iter 50 --device cuda    # ESC single coil -> data/multicoil_train_cc
```

The same for `multicoil_val` and `multicoil_test`. The test set is then registered (rigid 3D, elastix, every
repetition to repetition 3):

```
python -m src.m4raw.register data/multicoil_test_cc configs/elastix_m4raw.txt --fixed 3   # -> data/multicoil_test_cc_reg
```

## Training

One config per model, every key required (no defaults in the code):

```
python -m src.train configs/<name>.yaml      # -> outputs/<name>/checkpoint_best.pt
```

| Paper | Config |
|---|---|
| Ours (flow matching SR) | `bridge_sr_snr_m4raw_cc` |
| Regression (SR) | `regression_sr_snr_m4raw_cc` |
| Diffusion (SR) | `diffusion_sr_snr_m4raw_cc` |
| Res-SRDiff (SR) | `res_srdiff_sr_snr_m4raw_cc` |
| ISTA-Net+ (SR) | `baseline_ista_net_sr_snr_m4raw_cc` |
| T2Net (SR) | `baseline_t2net_sr_snr_m4raw_cc` |
| ISTA-Net+ (reconstruction, R = 2) | `baseline_ista_net_snr_m4raw_cc` |

The best checkpoint is the one with the highest validation PSNR after SNRAware (`evaluation.select_best`). Logging
goes to wandb (`logging.wandb_mode`). The SR models were trained on 48 GB GPUs.

## Test set and tables

```
python -m src.test_set refs                                   # references, foreground, SNRAware of each
python -m src.test_set outputs/<name>/checkpoint_best.pt      # every model above

R=outputs/baseline_ista_net_snr_m4raw_cc/checkpoint_best.pt
S=outputs/bridge_sr_snr_m4raw_cc/checkpoint_best.pt
python -m src.test_set chain zero_filled zero_pad             # pipeline ablation: R2
python -m src.test_set chain $R zero_pad                      #   R2 + reconstruction
python -m src.test_set chain $R $S                            #   R2 + reconstruction + SR
python -m src.test_set chain fully_sampled zero_pad           #   R1 at 1.5 mm

python -m src.solver_study $S                                 # number of sampling steps (appendix)
python -m src.solver_study outputs/diffusion_sr_snr_m4raw_cc/checkpoint_best.pt

python -m src.tables                                          # the paper's tables, with Wilcoxon + Holm
```

Outputs are cached in `outputs/test/` by the hash of the checkpoint file; a finished run is never redone.

## Code

- `src/m4raw/`: organize, loader, ESC coil combination, elastix registration, `dataset.py` (training pairs: crops,
  masks, SNR normalization, foreground).
- `src/scan.py`, `src/degrade.py`, `src/fft_module.py`, `src/normalization.py`: k-space, masks, centred orthonormal
  FFTs, SNR units.
- `src/flow.py`: flow matching loss and sampler with the hard DC projection. `src/diffusion.py`, `src/resshift.py`:
  the diffusion and Res-SRDiff baselines in the unmeasured k-space.
- `src/nets/unet.py`: the shared U-Net. `src/nets/baselines/`: ISTA-Net+, T2Net, Res-SRDiff (deviations from the
  official code in each file's header).
- `src/snraware.py`: SNRAware inference. `src/metrics.py`: PSNR, SSIM, LPIPS, HaarPSI on the foreground.
- `src/train.py`: training. `src/test_set.py`: test-set inference and references. `src/solver_study.py`: sampling
  steps. `src/tables.py`: scores and significance.
