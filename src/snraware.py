from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml

# SNRAware denoising (Xue et al., Radiology: AI 2025, doi 10.1148/ryai.250227), pretrained, inference only, the repo's
# only denoiser. TorchScript models from huggingface.co/microsoft/SNRAware in models/snraware/{small,medium,large}
# (cardiac MRI). Their package is not used: the tiling re-implements running_inference of github.com/microsoft/SNRAware
# at 0cd0498 (3D mode, bit-identical at batch 1).
#   model    input (B, 3, T, H, W) = real, imag, g-map; output (B, 2, T, H, W)
#   units    SNR units: image / noise std per real component (noise_std_real)
#   g-map    1 everywhere (no parallel imaging)
#   mode     3D: windows of the model's cutout (64 x 64 x 16) over the T frames (the slices of a volume), overlap OVERLAP
#   tiling   symmetric padding, windows with stride cutout - overlap, blended with linear ramps over the overlap
#   scaling  their scaling_factor: input times it, output divided by it; > 1 denoises less

MODELS = Path(__file__).parent.parent / "models" / "snraware"
OVERLAP = (16, 16, 8)  # (H, W, T)
BATCH = 5  # model inputs per call (~15 GB); not bit-identical to batch 1 (~4e-4 of the max)


@lru_cache(maxsize=1)  # one model on the GPU at a time
def load(size, device):
    # (TorchScript model, cutout (H, W, T))
    model = torch.jit.load(MODELS / size / f"snraware_{size}_model.pts", map_location=device).eval()
    cfg = yaml.safe_load((MODELS / size / f"snraware_{size}_model.yaml").read_text())
    return model, tuple(cfg["dataset"]["cutout_shape"])


def noise_std_real(sigma_k, kspace):
    # Image noise std per real component from the noise std per complex k-space sample sigma_k and the k-space grid
    # (zeros = not acquired): sigma_k * sqrt(acquired fraction) / sqrt(2), the orthonormal FFT keeps noise energy.
    acquired = (kspace != 0).float().mean().item()
    return sigma_k * acquired ** 0.5 / 2 ** 0.5


def ramp(n, overlap):
    w = np.ones(n)
    for i in range(overlap):
        w[i] *= (i + 1) / overlap
        w[-i - 1] *= (i + 1) / overlap
    return w


def run(model, inputs, device):
    return model(torch.from_numpy(np.stack(inputs)).float().to(device)).float().cpu().numpy()


@torch.inference_mode()
def denoise(model, cutout, overlap, x, scaling, device):
    # x: (T, H, W) complex numpy, in SNR units. cutout / overlap (H, W, T). Returns (T, H, W) complex, in SNR units.
    (Hc, Wc, Tc), (Ho, Wo, To) = cutout, overlap
    Hs, Ws, Ts = Hc - Ho, Wc - Wo, Tc - To  # strides
    T, H, W = x.shape
    inp = np.stack([x.real * scaling, x.imag * scaling, np.ones(x.shape)])  # (3, T, H, W), g-map not scaled
    inp = np.pad(inp, ((0, 0), (To, -T % Ts), (Ho, -H % Hs), (Wo, -W % Ws)), "symmetric")
    starts = [(t, h, w) for t in range(0, inp.shape[1] - Tc + 1, Ts) for h in range(0, inp.shape[2] - Hc + 1, Hs)
              for w in range(0, inp.shape[3] - Wc + 1, Ws)]
    window = lambda t, h, w: inp[:, t:t + Tc, h:h + Hc, w:w + Wc]  # (3, Tc, Hc, Wc)
    preds = [p for i in range(0, len(starts), BATCH) for p in run(model, [window(*s) for s in starts[i:i + BATCH]], device)]
    weight = ramp(Tc, To)[:, None, None] * ramp(Hc, Ho)[None, :, None] * ramp(Wc, Wo)[None, None, :]  # (Tc, Hc, Wc)
    out, total = np.zeros((2, *inp.shape[1:])), np.zeros(inp.shape[1:])
    for (t, h, w), p in zip(starts, preds):
        out[:, t:t + Tc, h:h + Hc, w:w + Wc] += weight * p
        total[t:t + Tc, h:h + Hc, w:w + Wc] += weight
    out = (out / total)[:, To:To + T, Ho:Ho + H, Wo:Wo + W]
    return (out[0] + 1j * out[1]) / scaling


def snraware(x, std, size, scaling, device):
    # x: (T, H, W) complex torch image stack in any units (the slices of a volume, denoised together), std: its noise
    # std per real component (noise_std_real). size: small / medium / large. Returns (T, H, W) complex torch in the
    # units of x.
    model, cutout = load(size, device)
    y = denoise(model, cutout, OVERLAP, (x / std).numpy(), scaling, device)
    return torch.from_numpy(y).to(x.dtype) * std
