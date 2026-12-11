import math

import torch

from src.flow import velocity

# Diffusion baseline with the flow model's U-Net, input and hard DC: DDPM (Ho et al. 2020) in the missing k-space only.
#   forward   x_k = x0 + P(sqrt(abar_k) x1 + sqrt(1 - abar_k) sigma eps), k in {0, ..., T - 1}, eps white with std 1,
#             sigma = method.noise_std (0.1, as the flow model: the same as scaling the data by 1 / sigma, so the SR
#             target's missing k-space, std ~0.04 in SNR units, is near unit variance). The measured k-space is y at
#             every k, as in the flow model; at k = T - 1 (abar ~ 0) x_k ~ x0 + P sigma eps, the flow source
#   schedule  cosine alpha-bar (Nichol & Dhariwal 2021, s = 0.008), betas clipped at 0.999
#   net       eps-prediction, time input k / T (the U-Net's time_scale 1000 turns it back into k for T = 1000)
#   loss      MSE between P eps_hat and P eps on the foreground (per slice mean, then the mean over slices), as flow.loss
#   sampler   DDIM (Song et al. 2021), eta = 0, on the official uniform ("leading") timesteps k = 0, T / steps, ...,
#             T - T / steps, started from x0 + P sigma z at the largest; P on eps_hat in every step, so M F x = y exactly
# P x0 = 0 is used throughout: x0 is the zero-filled measured k-space, so x = x0 + P x for every x_k.


def alpha_bar(T, device):
    # (T,): abar_k = prod_{i <= k} (1 - beta_i), beta_i = min(1 - f(i + 1) / f(i), 0.999), f(i) = cos^2((i / T + s) / (1 + s) pi / 2)
    s = 0.008
    f = lambda i: torch.cos((i / T + s) / (1 + s) * math.pi / 2) ** 2
    i = torch.arange(T + 1, dtype=torch.float64)
    betas = (1 - f(i[1:]) / f(i[:-1])).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float().to(device)


def loss(net, batch, k, eps, T, sigma, multiple, proj):
    # k: (B,) integer timesteps, eps: like x1
    x0, x1, fg = batch["x0"], batch["x1"], batch["foreground"]
    ab = alpha_bar(T, x1.device)[k][:, None, None, None]
    xk = x0 + proj(ab.sqrt() * x1 + (1 - ab).sqrt() * sigma * eps)
    e = proj(velocity(net, xk, k / T, batch["cond"], multiple, proj))
    r = (e - proj(eps)).pow(2) * fg
    return (r.sum(dim=(1, 2, 3)) / (2 * fg.sum(dim=(1, 2, 3)))).mean()


@torch.no_grad()
def sample(net, x0, proj, cond, steps, T, sigma, multiple, generator):
    ab = alpha_bar(T, x0.device)
    ks = list(range(0, T, T // steps))
    x = x0 + proj(sigma * torch.randn(x0.shape, device=x0.device, generator=generator))
    for i in reversed(range(len(ks))):
        a = ab[ks[i]]
        a_prev = ab[ks[i - 1]] if i > 0 else torch.ones((), device=x0.device)
        e = proj(velocity(net, x, torch.full((x.shape[0],), ks[i] / T, device=x.device), cond, multiple, proj))
        z1 = (proj(x) - (1 - a).sqrt() * sigma * e) / a.sqrt()  # predicted missing k-space part of x1
        x = x0 + a_prev.sqrt() * z1 + (1 - a_prev).sqrt() * sigma * e
    return x
