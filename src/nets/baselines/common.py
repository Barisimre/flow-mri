from src.fft_module import fft2c, ifft2c, to_channels, to_complex

# Shared helpers for the baseline models. Every baseline has the same interface as the repo's U-Net
# (src/nets/unet.py): forward(x, t, cond, measured) with x (B, 2, H, W) the zero-filled image as real/imag channels
# (padded by flow.velocity to data.pad_to_multiple), t (B,) the flow time (0 in every baseline config), cond (B, 1) the
# acceleration condition and measured(v) = F^H M F v, the measured k-space part of an image (flow.velocity: v - P v
# on the true grid, zero in the padding rows); it returns the reconstruction (B, 2, H, W). The training loop applies the hard DC projection P = F^H (I - M) F to
# the output (flow.loss / flow.sample), so the final reconstruction is x0 + P recon; models that enforce data
# consistency inside forward already output measured k-space = y, and then x0 + P recon equals the model output.
# The models' data-consistency steps use measured() instead of a mask, so they need no mask of their own. The
# zero-filled input x0 is its own measured part (measured(x0) = x0), so F^H M y = x0.


def center_kspace_crop(x, shape):
    # (B, 2, H, W) image -> (B, 2, h, w) image whose k-space is the central (h, w) block of x's (as Scan.kspace_crop),
    # used by T2Net, which runs on the LR grid;
    # intensity kept: * sqrt(h w / (H W)) for the orthonormal FFT
    H, W = x.shape[-2:]
    h, w = shape
    k = fft2c(to_complex(x))[..., H // 2 - h // 2:H // 2 - h // 2 + h, W // 2 - w // 2:W // 2 - w // 2 + w]
    return to_channels(ifft2c(k) * (h * w / (H * W)) ** 0.5)

