import torch

# Simulated acquisition: undersampling masks.

DIMS = {"H": -2, "W": -1}  # undersampling.dim -> k-space dim. M4Raw phase encode is along W


def along(mask, dim):
    # (n,) line mask -> (n, 1) for H or (1, n) for W, broadcasting over (..., H, W) k-space
    return mask[:, None] if dim == -2 else mask[None, :]


def center_lines(n, n_center):
    # the n_center lines around DC (index n // 2), the centering of Scan.kspace_crop
    keep = torch.zeros(n, dtype=torch.bool)
    keep[n // 2 - n_center // 2:n // 2 - n_center // 2 + n_center] = True
    return keep


def variable_density_mask(n, acceleration, center_fraction, power, generator):
    # Random: keeps round(n / R) of n lines, the round(n * center_fraction) center lines included, the rest drawn without
    # replacement with probability ~ (1 - |k| / (n / 2))^power, |k| the distance to DC in lines.
    n_total, n_center = round(n / acceleration), round(n * center_fraction)
    keep = center_lines(n, n_center)
    density = (1 - (torch.arange(n) - n // 2).abs() / (n / 2)) ** power
    density[keep] = 0
    keep[torch.multinomial(density, n_total - n_center, replacement=False, generator=generator)] = True
    return keep


def center_block_mask(H, W, block):
    # (H, W) mask keeping only the central block (h, w) of k-space: super-resolution by k-space truncation
    h, w = block
    keep = torch.zeros(H, W, dtype=torch.bool)
    keep[H // 2 - h // 2:H // 2 - h // 2 + h, W // 2 - w // 2:W // 2 - w // 2 + w] = True
    return keep

