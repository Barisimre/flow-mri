from dataclasses import replace

import numpy as np
import torch
from scipy.ndimage import binary_fill_holes, label
from skimage.morphology import closing
from torch.utils.data import Dataset

from src import normalization
from src.degrade import DIMS, along, center_block_mask, variable_density_mask
from src.fft_module import fft2c, ifft2c, to_channels
from src.m4raw.loader import load_folder
from src.snraware import noise_std_real

# (x0, x1) training pairs from M4Raw, one sample = one slice of one repetition. Per sample, in this order (all settings from the config):
#   crop     k-space to data.kspace_crop (resolution), then the image to data.image_crop (FOV); once at load
#   flips    training only: up-down (H) with probability augmentation.flip_h, left-right (W) with flip_w
#   mask     undersampling.pattern; x0 = the zero-filled image of the masked k-space, x1 = the full one
#   scale    x0 and x1 / normalization.scale (src/normalization.py)
# Training draws R, flips and mask fresh per sample. Evaluation never flips and seeds the mask with 2 * index + 1, so
# numbers compare across runs.


def foreground_mask(mag, threshold):
    # mag: (H, W) |x1|. mag > threshold * max, skimage's (grey) 5 x 5 closing, holes filled, largest component kept.
    m = mag > threshold * mag.max()
    m = binary_fill_holes(closing(m.numpy(), np.ones((5, 5))))
    lab, _ = label(m)
    largest = np.bincount(lab.ravel())[1:].argmax() + 1
    return torch.from_numpy(lab == largest)


class SliceDataset(Dataset):
    def __init__(self, folder, cfg, train):
        self.cfg, self.train = cfg, train
        d = cfg["data"]
        scans = [s for s in load_folder(folder) if s.contrast in d["contrasts"]]
        # noise std per complex k-space sample per scan (Scan.noise_std, uncropped)
        self.noise = [s.noise_std()[0].item() for s in scans]
        cropped = [s.kspace_crop(tuple(d["kspace_crop"])) for s in scans]
        # SNRAware noise std of each scan's x1 per real component, on the k-space crop (its zeros mark the samples
        # never acquired; the image crop keeps the noise per pixel)
        self.image_noise = [noise_std_real(n, s.kspace) for n, s in zip(self.noise, cropped)]
        self.scans = [s.image_crop(tuple(d["image_crop"])) for s in cropped]

        repetitions = d["repetitions"] if train else cfg["evaluation"]["repetitions"]  # 1-based
        accelerations = [None] if train else cfg["evaluation"]["accelerations"]  # None: drawn per sample
        self.items = [(i, r - 1, sl, R) for i, s in enumerate(self.scans) for r in repetitions if r <= s.kspace.shape[0]
                      for sl in range(s.kspace.shape[1]) for R in accelerations]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        i, rep, sl, R = self.items[idx]
        u, scan = self.cfg["undersampling"], self.scans[i]
        one = replace(scan, kspace=scan.kspace[rep:rep + 1, sl:sl + 1])
        mask_seed = torch.randint(2 ** 62, ()).item() if self.train else 2 * idx + 1
        k1 = one.kspace[0, 0, 0]  # (H, W)
        if self.train:
            a = self.cfg["augmentation"]
            f = [dim for dim, p in ((-2, a["flip_h"]), (-1, a["flip_w"])) if torch.rand(()).item() < p]
            if f:
                k1 = fft2c(ifft2c(k1).flip(f))

        if R is None:
            R = u["accelerations"][torch.randint(len(u["accelerations"]), ()).item()]
        if u["pattern"] == "center_block":
            # super-resolution: R is a label, the condition is the measured fraction of the grid
            mask = center_block_mask(*k1.shape, u["block"]).float()  # (H, W)
            cond = torch.tensor([mask.mean().item()])
        else:
            dim = DIMS[u["dim"]]
            n = k1.shape[dim]
            assert u["pattern"] == "variable_density", u["pattern"]
            g = torch.Generator().manual_seed(mask_seed)
            mask = variable_density_mask(n, R, u["center_fraction"], u["density_power"], g)
            mask = along(mask, dim).float()  # (1, W) or (H, 1)
            cond = torch.tensor([1 / R])

        x0, x1 = ifft2c(k1 * mask), ifft2c(k1)
        fg = foreground_mask(x1.abs(), self.cfg["foreground"]["threshold"]).float()[None]
        scale = normalization.scale(x0[None], self.noise[i], self.cfg["normalization"])[0, 0, 0]
        return dict(x0=to_channels(x0 / scale), x1=to_channels(x1 / scale), mask=mask, cond=cond,
                    R=R, scale=scale, foreground=fg)
