import torch

# x0 and x1 are divided by one scale per unit (a slice), outputs multiplied back. normalization.scale snr:
#   sigma / sqrt(2) * normalization.snr_divisor, sigma = the scan's noise std per complex k-space sample: a fully
#   sampled image then has noise std 1 / snr_divisor per real / imaginary part


def scale(x0, sigma, norm):
    # x0: (N, ...) complex, one scale per leading index. Returns (N, 1, 1).
    assert norm["scale"] == "snr", norm["scale"]
    return torch.full((len(x0), 1, 1), sigma / 2 ** 0.5 * norm["snr_divisor"])
