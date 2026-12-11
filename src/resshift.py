import torch

from src.flow import velocity

# Residual-shift diffusion of Res-SRDiff (Safari et al., Phys. Med. Biol. 2025; ResShift, Yue et al., NeurIPS 2023),
# ported from https://github.com/mosaf/Res-SRDiff (script/diffusion/gaussian_diffusion.py, commit 2a0e0a8) with the
# defaults of its script/main.py, restricted to the missing k-space for the repo's hard DC:
#   official  x_t = x1 + eta_t (y - x1) + kappa sqrt(eta_t) eps, y the LR image on the HR grid, x1 the HR image
#   here      y = x0 (zero-filled), so y - x1 = -P x1 and the shift is in the missing k-space only; the noise too:
#             x_t = x0 + P((1 - eta_t) x1 + kappa sqrt(eta_t) eps), so the measured k-space of x_t is y at every t
#             (as the DDIM baseline, src/diffusion.py)
#   schedule  sqrt(eta_t) = s0 (etas_end / s0)^((t / (T - 1))^power), t = 0, ..., T - 1, s0 = min(min_noise_level /
#             kappa, min_noise_level) (official 'exponential'; etas_end is the last sqrt(eta))
#   net       predicts x1 (official xstart), time input the integer index t, conditioned on measured(x_t) = x0
#             (src/nets/baselines/res_srdiff.py); x1_hat = x0 + P net(x_t)
#   loss      MSE of x1_hat against x1 on the foreground, per slice mean, then the mean over slices (the repo loss, as
#             flow.loss). The official 4 MSE + 1 LPIPS is not used (paper appendix)
#   sampler   official p_sample loop over all T steps from x_T = x0 + P kappa sqrt(eta_{T-1}) z: the posterior mean
#             (eta_{t-1} / eta_t) x_t + (1 - eta_{t-1} / eta_t) x1_hat plus P noise with variance
#             kappa^2 eta_{t-1} / eta_t (eta_t - eta_{t-1}); at t = 0 the mean is x1_hat and no noise is added. The
#             official clamp of x1_hat to [-1, 1] is not used (the data is complex in SNR units, not in [-1, 1])
# P x0 = 0 is used throughout: x0 is the zero-filled measured k-space, so x = x0 + P x for every x_t.


def etas(m, device):
    # (T,) eta_t from the config's method section
    T, kappa, lo = m["timesteps"], m["kappa"], m["min_noise_level"]
    s0 = min(lo / kappa, lo)
    t = torch.arange(T, dtype=torch.float64)
    return ((s0 * (m["etas_end"] / s0) ** ((t / (T - 1)) ** m["power"])) ** 2).float().to(device)


def loss(net, batch, t, eps, m, multiple, proj):
    # t: (B,) integer timesteps, eps: like x1
    x0, x1, fg = batch["x0"], batch["x1"], batch["foreground"]
    eta = etas(m, x1.device)[t][:, None, None, None]
    xt = x0 + proj((1 - eta) * x1 + m["kappa"] * eta.sqrt() * eps)
    x1_hat = x0 + proj(velocity(net, xt, t.float(), batch["cond"], multiple, proj))
    r = (x1_hat - x1).pow(2) * fg
    return (r.sum(dim=(1, 2, 3)) / (2 * fg.sum(dim=(1, 2, 3)))).mean()


@torch.no_grad()
def sample(net, x0, proj, cond, m, multiple, generator):
    eta = etas(m, x0.device)
    noise = lambda: proj(torch.randn(x0.shape, device=x0.device, generator=generator))
    x = x0 + m["kappa"] * eta[-1].sqrt() * noise()
    for t in reversed(range(m["timesteps"])):
        x1_hat = x0 + proj(velocity(net, x, torch.full((x.shape[0],), float(t), device=x.device), cond, multiple, proj))
        if t == 0:
            return x1_hat
        c = eta[t - 1] / eta[t]
        x = c * x + (1 - c) * x1_hat + (m["kappa"] ** 2 * c * (eta[t] - eta[t - 1])).sqrt() * noise()
