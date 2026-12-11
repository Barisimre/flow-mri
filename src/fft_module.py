import torch

# Centered (DC at index n // 2), orthonormal FFTs: image and k-space live on the same scale, noise energy is kept.


def fft2c(x):
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    k = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
    return torch.fft.fftshift(k, dim=(-2, -1))


def ifft2c(k):
    k = torch.fft.ifftshift(k, dim=(-2, -1))
    x = torch.fft.ifft2(k, dim=(-2, -1), norm="ortho")
    return torch.fft.fftshift(x, dim=(-2, -1))


def rss(coil_imgs, coil_dim=-3):
    # root-sum-of-squares coil combination (magnitude only), what ESC fits to (coil_combine.py)
    return coil_imgs.abs().pow(2).sum(coil_dim).sqrt()


def to_channels(x):
    # (..., H, W) complex -> (..., 2, H, W) real: (real, imag)
    return torch.view_as_real(x).movedim(-1, -3).contiguous()


def to_complex(x):
    return torch.view_as_complex(x.movedim(-3, -1).contiguous())
