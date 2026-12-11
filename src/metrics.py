import lpips
import piq
import torch
from torchmetrics.functional.image import structural_similarity_index_measure

from src.fft_module import to_complex

# Image metrics per slice, on magnitudes, restricted to the foreground (fg, from |x1|, see dataset.foreground_mask).
# Both images are divided by max |reference| of the slice, so data range = 1. That also cancels the dataset's
# normalization scale, so it needs no undoing. Background is zeroed in both images, so it carries no error:
#   psnr   10 log10(1 / mse), mse over the foreground pixels only
#   ssim   torchmetrics defaults (Gaussian window 11, sigma 1.5, k1 0.01, k2 0.03) on the zeroed images: background
#           windows compare 0 to 0 and score perfectly, foreground windows are unaffected
#   nrmse  ||x - ref|| / ||ref||; the background drops out of both norms on its own
#   lpips  AlexNet; magnitudes clipped to [0, 1], mapped to [-1, 1], repeated to 3 channels
#   haarpsi piq.haarpsi on the zeroed images clipped to [0, 1] (piq needs [0, data_range]), 1 channel, the original
#           parameters of Reisenhofer et al. 2018: 3 scales, subsampling, c = 30, alpha = 4.2 (HaarPSI_MED, c = 5,
#           alpha = 4.9, Karner et al. 2024, is the medical-imaging alternative)

class Metrics:
    def __init__(self, device):
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device)

    @torch.no_grad()
    def __call__(self, x, ref, fg):
        # x, ref: (B, 2, H, W), fg: (B, 1, H, W) foreground. Returns {name: (B,)}.
        x, ref = to_complex(x).abs()[:, None], to_complex(ref).abs()[:, None]  # (B, 1, H, W)
        peak = ref.amax(dim=(1, 2, 3), keepdim=True)
        x, ref = x / peak * fg, ref / peak * fg
        mse = (x - ref).pow(2).sum(dim=(1, 2, 3)) / fg.sum(dim=(1, 2, 3))  # foreground pixels only
        to_lpips = lambda m: (2 * m.clamp(0, 1) - 1).repeat(1, 3, 1, 1)
        return dict(
            psnr=10 * torch.log10(1 / mse),
            ssim=structural_similarity_index_measure(x, ref, data_range=1.0, reduction="none"),
            nrmse=(x - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1),
            lpips=self.lpips(to_lpips(x), to_lpips(ref)).flatten(),
            haarpsi=piq.haarpsi(x.clamp(0, 1), ref.clamp(0, 1), reduction="none", data_range=1.0, scales=3,
                                subsample=True, c=30.0, alpha=4.2),
        )

