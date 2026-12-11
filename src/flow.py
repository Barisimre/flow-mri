import torch
import torch.nn.functional as F

from src.fft_module import fft2c, ifft2c, to_channels, to_complex

# Flow matching from the source x_src to the fully sampled x1 under hard data consistency.
#   source  zero_filled: x_src = x0. noise_in_missing: x_src = x0 + P z (z white, std method.noise_std), so the target
#           cannot be read off x_t (the paper's leak-free training)
#   path    x_t = t x1 + (1 - t) x_src, velocity target x1 - x_src (zero on the measured k-space)
#   DC      P = F^H (I - M) F keeps only the missing k-space. Applied to the velocity in the loss (method.data_consistency
#           hard) and in every sampling step, so M F x = y exactly. project: per-slice 2D mask
# Regression baseline: source zero_filled, t = 0, one sampling step, so x1_hat = x0 + P net(x0).


def project(v, mask):
    # v: (B, 2, H, W), mask: (B, 1, W), (B, H, 1) or (B, H, W), 1 = measured
    return to_channels(ifft2c((1 - mask) * fft2c(to_complex(v))))


def velocity(net, x, t, cond, multiple, proj):
    # The net needs H, W divisible by `multiple`: zero-pad centered, run, crop back, so data and DC stay on the true
    # grid. The net also gets measured(v) = v - P v (zero in the padding), which the unrolled baselines use for their
    # internal DC steps (src/nets/baselines/common.py); the other models ignore it.
    H, W = x.shape[-2:]
    ph, pw = -H % multiple, -W % multiple
    pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
    crop = lambda v: v[..., ph // 2:ph // 2 + H, pw // 2:pw // 2 + W]
    measured = lambda v: F.pad(crop(v) - proj(crop(v)), pad)
    return crop(net(F.pad(x, pad), t, cond, measured))


def draw_t(t_sampling, n, device, generator):
    # uniform on [0, 1] (flow) or all 0 (regression). generator None = the global RNG (training)
    if t_sampling == "uniform":
        return torch.rand(n, device=device, generator=generator)
    elif t_sampling == "zero":
        return torch.zeros(n, device=device)


def draw_source(x0, proj, source, noise_std, generator):
    if source == "zero_filled":
        return x0
    elif source == "noise_in_missing":
        return x0 + proj(torch.randn(x0.shape, device=x0.device, generator=generator) * noise_std)


def loss(net, batch, x_src, t, multiple, proj, hard):
    # Velocity MSE on the foreground: per slice the mean over its foreground pixels and both channels, then the mean
    # over slices
    x1, cond, fg = batch["x1"], batch["cond"], batch["foreground"]
    xt = t[:, None, None, None] * x1 + (1 - t[:, None, None, None]) * x_src
    v = velocity(net, xt, t, cond, multiple, proj)
    if hard:
        v = proj(v)
    r = (v - (x1 - x_src)).pow(2) * fg
    return (r.sum(dim=(1, 2, 3)) / (2 * fg.sum(dim=(1, 2, 3)))).mean()


@torch.no_grad()
def sample(net, x_src, proj, hard, cond, steps, multiple, solver):
    # ODE solve from t = 0 to 1 on a uniform grid. euler: x += v / steps. heun: predictor x' = x + v(x, t) / steps,
    # then x += (v(x, t) + v(x', t + 1 / steps)) / (2 steps). hard: P on every velocity, the same as a hard DC step
    # after every update; False: the raw network velocity.
    def v(x, t):
        out = velocity(net, x, torch.full((x.shape[0],), t, device=x.device), cond, multiple, proj)
        return proj(out) if hard else out
    x = x_src
    for i in range(steps):
        if solver == "euler":
            x = x + v(x, i / steps) / steps
        else:
            assert solver == "heun", solver
            v0 = v(x, i / steps)
            v1 = v(x + v0 / steps, (i + 1) / steps)
            x = x + (v0 + v1) / (2 * steps)
    return x
