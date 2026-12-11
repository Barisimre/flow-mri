from dataclasses import dataclass, replace

import torch

from src.fft_module import fft2c, ifft2c

# Scan and Subject: M4Raw k-space plus the operations on it.


@dataclass(repr=False)
class Scan:
    # One subject, one contrast, all repetitions. kspace[r] is repetition r + 1.
    kspace: torch.Tensor  # (repetitions, slices, coils, H, W) complex64, centered
    study: str
    contrast: str  # T1, T2, FLAIR
    patient_id: str

    @property
    def name(self):
        return f"{self.study}_{self.contrast}"

    def __repr__(self):
        return f"Scan({self.name}, kspace {tuple(self.kspace.shape)} (repetitions, slices, coils, H, W))"

    def coil_images(self):
        return ifft2c(self.kspace)

    def kspace_crop(self, shape):
        # Center crop k-space to (H, W), -1 keeps a dim: lower resolution, same FOV. DC (n // 2) lands on m // 2.
        k = self.kspace
        for dim, m in zip((-2, -1), shape):
            if m != -1:
                k = k.narrow(dim, k.shape[dim] // 2 - m // 2, m)
        return replace(self, kspace=k)

    def image_crop(self, shape):
        # Center crop the image to (H, W), -1 keeps a dim: smaller FOV, same pixel size and noise per pixel.
        x = self.coil_images()
        for dim, m in zip((-2, -1), shape):
            if m != -1:
                x = x.narrow(dim, x.shape[dim] // 2 - m // 2, m)
        return replace(self, kspace=fft2c(x))

    def noise_std(self):
        # (coils,) noise std per complex k-space sample: std(rep1 - rep2) / sqrt(2) over the acquired samples of the
        # outer H // 8 lines at each edge (nearer the center, motion between repetitions leaks in).
        k1, k2 = self.kspace[0], self.kspace[1]
        e = k1.shape[-2] // 8
        diff = torch.cat([k1[..., :e, :] - k2[..., :e, :], k1[..., -e:, :] - k2[..., -e:, :]], dim=-2) / 2 ** 0.5
        return torch.stack([d[d != 0].std() for d in diff.transpose(0, 1)])


@dataclass(repr=False)
class Subject:
    study: str
    patient_id: str
    scans: dict[str, Scan]  # contrast -> Scan

    def __getitem__(self, contrast):
        return self.scans[contrast]

    def __repr__(self):
        return "\n".join([f"Subject({self.study}, patient_id {self.patient_id})"] +
                         [f"  {contrast}: {scan}" for contrast, scan in self.scans.items()])
