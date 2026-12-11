import argparse
from pathlib import Path

import h5py
import torch
from tqdm import tqdm

from src.fft_module import ifft2c, rss

# Emulated single-coil (ESC) combination, Tygert & Zbontar, arXiv:1811.08026, Section 2. One complex weight per coil
# for a whole volume, esc = sum_c x_c coil_img_c: one realizable coil, keeps phase and single-receiver noise.
#   minimize || sqrt|Ax| - sqrt(b) ||^2   (eq. 1), A: (pixels, coils) coil images, b: their RSS, every pixel
# Start from the least-squares solution of ||Ax - b||^2 (eq. 2), then L-BFGS (memory 10) for n_iter iterations.
# The fit differs slightly between cpu and cuda: use one device for a whole dataset.
# Script: every file of folder -> folder_cc, same layout and names, one weight set per file (= per repetition):
#   kspace (slices, 1, H, W) = sum_c x_c kspace_c, esc_weights (coils,), ismrmrd_header, patient_id / acquisition attrs
# Usage: python -m src.m4raw.coil_combine data/multicoil_train --n-iter 50 --device cuda


def esc_weights(coil_imgs, n_iter):
    # coil_imgs: (slices, coils, H, W) complex, one volume. Returns (coils,) complex128, fit in float64.
    coil_imgs = coil_imgs.to(torch.complex128)
    A = coil_imgs.movedim(1, -1).reshape(-1, coil_imgs.shape[1])
    b = rss(coil_imgs).reshape(-1)
    x0 = torch.linalg.lstsq(A, b.to(A.dtype).unsqueeze(1)).solution.squeeze(1)  # eq. 2
    if n_iter == 0:
        return x0

    x = torch.view_as_real(x0).clone().requires_grad_()
    sqrt_b = b.sqrt()

    def loss_fn():  # eq. 1
        opt.zero_grad()
        loss = ((A @ torch.view_as_complex(x)).abs().sqrt() - sqrt_b).pow(2).sum()
        loss.backward()
        return loss

    # tolerances 0 and a large max_eval: stop only after n_iter iterations
    opt = torch.optim.LBFGS([x], lr=1, max_iter=n_iter, max_eval=1 + 25 * n_iter, history_size=10,
                            tolerance_grad=0, tolerance_change=0, line_search_fn="strong_wolfe")
    opt.step(loss_fn)
    return torch.view_as_complex(x.detach())


def combine_file(src, dst, n_iter, device):
    with h5py.File(src, "r") as f:
        kspace = torch.from_numpy(f["kspace"][()])  # (slices, coils, H, W)
        header = f["ismrmrd_header"][()]
        attrs = {key: f.attrs[key] for key in ("patient_id", "acquisition")}
    weights = esc_weights(ifft2c(kspace.to(device)), n_iter).cpu()
    esc_kspace = torch.einsum("schw,c->shw", kspace, weights.to(kspace.dtype))[:, None]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dst, "w") as f:
        f["kspace"] = esc_kspace.numpy()
        f["esc_weights"] = weights.numpy()
        f["ismrmrd_header"] = header
        f.attrs.update(attrs)


def combine_folder(folder, n_iter, device):
    folder = Path(folder)
    out = folder.with_name(folder.name + "_cc")
    for src in tqdm(sorted(folder.rglob("*.h5"))):
        combine_file(src, out / src.relative_to(folder), n_iter, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--n-iter", type=int, required=True)  # L-BFGS iterations, 0 = least-squares only
    parser.add_argument("--device", required=True)  # where the weights are fit
    args = parser.parse_args()
    combine_folder(args.folder, args.n_iter, args.device)
