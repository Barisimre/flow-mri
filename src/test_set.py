import copy
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

from src import flow, normalization
from src.degrade import along, center_block_mask, variable_density_mask
from src.checkpoint import OUTPUTS, ROOT, load_checkpoint, weights_hash
from src.fft_module import fft2c, ifft2c, to_channels, to_complex
from src.m4raw import loader as m4raw
from src.m4raw.dataset import foreground_mask
from src.snraware import noise_std_real, snraware
from src.train import reconstruct

# The M4Raw test set for the paper tables (src/tables.py scores the outputs). T2 only, 25 subjects, 6 repetitions each.
#   input      repetition TEST_REP (1-based) of every scan: the fixed repetition of the registration
#              (src/m4raw/register.py), so its k-space is exactly as acquired (copied unchanged into _cc_reg)
#   recon      the recon config's geometry: k-space crop to RECON_GRID["kspace_crop"], then image crop (1.5 mm,
#              150 x 136); x0 = the input under a variable-density R2 mask along W, one mask per slice, seeded
#              2 * idx + 1 with idx the slice's index over the test set (subjects sorted, then slices), as the val set
#              (src/m4raw/dataset.py); cond 1 / R
#   sr         the super-resolution configs' geometry: image crop to SR_GRID["image_crop"] (0.94 mm, 240 x 218);
#              x0 = the input's central SR_GRID["block"] k-space block on that grid (1.5 mm measured, zero elsewhere);
#              cond = the measured fraction of the grid
#   models     every slice of a scan in one batch, the cfg's normalization per slice with the scan's noise std, hard
#              DC with the slice's mask in every step, the cfg's solver and steps, one generator seeded 0 over the
#              subjects in order; DC checked (dc_checks)
#   references on each task's grid, from all repetitions (REF_NAMES):
#              x1    the input fully sampled (repetition TEST_REP)
#              cavg  complex mean over all registered repetitions after phase alignment (complex_average)
#              x0    the model input
#   foreground per slice from the mean magnitude over the registered repetitions (dataset.foreground_mask,
#              FG_THRESHOLD): the same pixels for every reference
#   SNRAware   SNRAWARE settings, on whole volumes (slices as frames) in scanner units, noise std per real component:
#              x1: its noise on that grid (noise_std_real from Scan.noise_std of the unregistered repetitions); x0 the
#              same on its own k-space (recon: the mask's lines, sr: the block); model outputs: output_std (the input's
#              noise on the measured samples plus the noise the model filled into the unmeasured ones, measured on the
#              outer k-space against x1: between x0's std and x1's); cavg: the std of the real and imaginary parts of
#              the image corners (CORNER px; zero-mean complex Gaussian noise)
#   chain      a recon model's test outputs into a super-resolution model: each recon output's 150 x 136 k-space as
#              the measured central block of the SR grid (the same k-space values, no rescaling: the orthonormal FFT
#              keeps them), then the SR model as above (its own generator seeded 0 over the subjects in order);
#              SNRAware with output_std, the input's noise std being the recon stage's output_std spread over the SR
#              grid, * sqrt(block area / SR grid area), as the SR input's x0 (chain_input_std); with ZERO_PAD output_std
#              gives that input std itself.
#              Instead of a recon model ZERO_FILLED (the
#              R2 input x0 itself) or FULLY_SAMPLED (repetition 3's 1.5 mm block, the SR models' own test input),
#              instead of an SR model ZERO_PAD (the block zero-padded: no SR)
#   steps      optional last argument: sample with that many steps instead of the cfg's sampling.steps; saved apart,
#              with _steps<N> after the folder name
# Usage: python -m src.test_set refs                 -> TEST_OUT / refs / <study>.pt
#        python -m src.test_set <checkpoint.pt> [steps]
#                                                    -> TEST_OUT / <weights hash>[_steps<N>] / <study>.pt and meta.json
#        python -m src.test_set chain <recon.pt | zero_filled | fully_sampled> <sr.pt | zero_pad> [steps]
#                                                    -> TEST_OUT / chain / <recon hash>_<sr hash>[_steps<N>] / <study>.pt, meta.json
# Each run is done once (a finished meta.json or refs file is never redone; delete it to redo).

TEST_REG = ROOT / "data" / "multicoil_test_cc_reg"
TEST_CC = ROOT / "data" / "multicoil_test_cc"  # unregistered: the noise std (Scan.noise_std, repetitions 1 and 2)
TEST_OUT = OUTPUTS / "test"
CONTRAST, TEST_REP = "T2", 3
RECON_GRID = dict(kspace_crop=[160, 160], image_crop=[150, 136])
RECON_MASK = dict(pattern="variable_density", dim="W", acceleration=2, center_fraction=0.12, density_power=2)
SR_GRID = dict(kspace_crop=[-1, -1], image_crop=[240, 218], block=[150, 136])
FG_THRESHOLD = 0.14
SNRAWARE = dict(size="large", scaling=1.0)
CORNER = 16
PHASE_LOWPASS = 24  # side of the central k-space block (both grids span the same 225 mm FOV) giving the smooth phase
REF_NAMES = ("x1", "cavg", "x0")
OUTER = 0.75  # output_std: a model's filled-in noise is measured outside the central 75% of k-space along either axis
DC_TOL = 1e-4  # of the max |k| of the input; float32 FFT round-off is ~1e-7
DEVICE = "cuda"
ZERO_FILLED, FULLY_SAMPLED, ZERO_PAD = "zero_filled", "fully_sampled", "zero_pad"  # chain without a recon model (R2 / R1) / without an SR model


def studies():
    return sorted(p.name for p in TEST_REG.iterdir() if (p / f"{p.name}_{CONTRAST}01.h5").exists())


def load(study):
    # (registered Scan, noise std per complex k-space sample)
    sigma = m4raw.load_subject(TEST_CC / study)[CONTRAST].noise_std()[0].item()
    return m4raw.load_subject(TEST_REG / study)[CONTRAST], sigma


def recon_data(scan, sigma, first_idx):
    # first_idx: test-set index of the scan's first slice (mask seeds)
    cropped = scan.kspace_crop(tuple(RECON_GRID["kspace_crop"]))
    std = noise_std_real(sigma, cropped.kspace[TEST_REP - 1, :, 0])
    k = cropped.image_crop(tuple(RECON_GRID["image_crop"])).kspace[:, :, 0]  # (repetitions, S, H, W)
    S, W = k.shape[1], k.shape[-1]
    m = RECON_MASK
    mask = torch.stack([along(variable_density_mask(W, m["acceleration"], m["center_fraction"], m["density_power"],
                                                    torch.Generator().manual_seed(2 * (first_idx + s) + 1)), -1)
                        for s in range(S)]).float()  # (S, 1, W)
    k1 = k[TEST_REP - 1]
    return dict(k=k, x1=ifft2c(k1), x0=ifft2c(k1 * mask), mask=mask, std_x1=std, std_x0=noise_std_real(sigma, k1 * mask))


def sr_data(scan, sigma):
    k = scan.image_crop(tuple(SR_GRID["image_crop"])).kspace[:, :, 0]  # (repetitions, S, H, W)
    mask = center_block_mask(*SR_GRID["image_crop"], tuple(SR_GRID["block"])).float()  # (H, W)
    k1 = k[TEST_REP - 1]
    std_x1 = noise_std_real(sigma, scan.kspace[TEST_REP - 1, :, 0])  # the image crop keeps the noise per pixel
    std_x0 = noise_std_real(sigma, mask)  # the block is fully acquired
    return dict(k=k, x1=ifft2c(k1), x0=ifft2c(k1 * mask), mask=mask, std_x1=std_x1, std_x0=std_x0)


def corners(x):
    # (S, H, W) -> the four CORNER x CORNER corners of every slice, (S, 4 CORNER, CORNER)
    c = CORNER
    return torch.cat([x[:, :c, :c], x[:, :c, -c:], x[:, -c:, :c], x[:, -c:, -c:]], dim=1)


def corner_std_complex(x):
    # (S, H, W) complex mean -> noise std per real component: the std of the corners' real and imaginary parts
    c = corners(x)
    return torch.cat([c.real, c.imag]).std().item()


def complex_average(images, reps):
    # images (repetitions, S, H, W) complex, reps: the repetitions (0-based) to average. Every repetition's smooth phase
    # (the inverse FFT of its central PHASE_LOWPASS x PHASE_LOWPASS k-space block) relative to that of TEST_REP is
    # removed, then the complex mean over reps. TEST_REP itself is unchanged.
    k = fft2c(images)
    H, W = k.shape[-2:]
    n = PHASE_LOWPASS // 2
    block = torch.zeros(H, W)
    block[H // 2 - n:H // 2 + n, W // 2 - n:W // 2 + n] = 1
    smooth = ifft2c(k * block)
    aligned = images * torch.exp(-1j * torch.angle(smooth * smooth[TEST_REP - 1].conj()))
    return aligned[reps].mean(0)


def denoise(x, std):
    return snraware(x.to(torch.complex64), std, SNRAWARE["size"], SNRAWARE["scaling"], DEVICE)


def output_std(x, x1, mask, std_in, std_x1):
    # noise std per real component of a model output (S, H, W) for SNRAware: the measured samples keep the input's
    # noise (std_in, hard DC), the unmeasured ones hold whatever the model filled in. That part is measured as
    # rho^2 = power of x / power of the acquired x1 on the unmeasured samples outside the central OUTER of k-space along
    # either axis (where x1 is mostly noise): rho = 1 gives x1's noise std_x1, rho = 0 (nothing filled in, e.g.
    # zero-padding) the input's std_in. mask: (H, W) or (S, 1, W), 1 = measured.
    H, W = x.shape[-2:]
    ky, kx = (torch.arange(H) - H // 2).abs()[:, None], (torch.arange(W) - W // 2).abs()[None]
    region = ((mask == 0) & ((ky > OUTER * H / 2) | (kx > OUTER * W / 2))).expand(x.shape)
    rho2 = (fft2c(x)[region].abs() ** 2).mean().item() / (fft2c(x1)[region].abs() ** 2).mean().item()
    return (std_in ** 2 + (std_x1 ** 2 - std_in ** 2) * rho2) ** 0.5


def references(d):
    reps = ifft2c(d["k"])
    cavg = complex_average(reps, list(range(reps.shape[0])))
    fg = torch.stack([foreground_mask(a, FG_THRESHOLD) for a in reps.abs().mean(0)]).float()  # (S, H, W)
    images = dict(x1=d["x1"], cavg=cavg, x0=d["x0"])
    std = dict(x1=d["std_x1"], cavg=corner_std_complex(cavg), x0=d["std_x0"])
    assert tuple(images) == REF_NAMES
    return dict(images=images, snraware={n: denoise(x, std[n]) for n, x in images.items()}, std=std, fg=fg,
                mask=d["mask"])


def run_refs():
    out = TEST_OUT / "refs"
    out.mkdir(parents=True, exist_ok=True)
    idx = 0
    for study in tqdm(studies()):
        scan, sigma = load(study)
        S = scan.kspace.shape[1]
        f = out / f"{study}.pt"
        if not f.exists():
            torch.save(dict(recon=references(recon_data(scan, sigma, idx)), sr=references(sr_data(scan, sigma)),
                            sigma=sigma), f)
        idx += S


def dc_checks(x0, x, mask):
    # fails unless the input has no data where the mask says missing and the output keeps the measured data
    k0, k = fft2c(x0), fft2c(x)
    peak = k0.abs().max()
    out = dict(data_in_missing=(((1 - mask) * k0).abs().max() / peak).item(),
               measured_changed=((mask * (k - k0)).abs().max() / peak).item())
    assert out["data_in_missing"] < DC_TOL and out["measured_changed"] < DC_TOL, f"DC mask inconsistent with the data: {out}"


def task_of(cfg):
    return "sr" if cfg["undersampling"]["pattern"] == "center_block" else "recon"


def check_cfg(cfg, task):
    d, u = cfg["data"], cfg["undersampling"]
    if task == "recon":
        m = RECON_MASK
        assert [d["kspace_crop"], d["image_crop"]] == [RECON_GRID["kspace_crop"], RECON_GRID["image_crop"]], d
        assert (u["pattern"], u["dim"], u["center_fraction"], u["density_power"]) == \
            (m["pattern"], m["dim"], m["center_fraction"], m["density_power"]) and m["acceleration"] in u["accelerations"], u
    else:
        assert [d["kspace_crop"], d["image_crop"], u["block"]] == [SR_GRID["kspace_crop"], SR_GRID["image_crop"], SR_GRID["block"]], (d, u)


def with_steps(cfg, steps):
    # cfg with sampling.steps replaced by steps (None: the cfg's own), and the output folder suffix
    if steps is None:
        return cfg, ""
    c = copy.deepcopy(cfg)
    c["sampling"]["steps"] = steps
    return c, f"_steps{steps}"


def run_model(net, cfg, task, d, sigma, generator):
    x0, mask = d["x0"], d["mask"]
    S = x0.shape[0]
    scale = normalization.scale(x0, sigma, cfg["normalization"])  # (S, 1, 1), per slice
    m = mask.expand(S, *mask.shape[-2:]) if task == "sr" else mask
    cond = torch.full((S, 1), 1 / RECON_MASK["acceleration"] if task == "recon" else mask.mean().item(), device=DEVICE)
    proj = lambda v: flow.project(v, m.to(DEVICE))
    x = reconstruct(net, to_channels(x0 / scale).to(DEVICE), proj, True, cond, cfg, cfg["sampling"]["solver"],
                    cfg["sampling"]["steps"], generator)
    dc_checks(x0 / scale, to_complex(x).cpu(), m)
    return to_complex(x).cpu() * scale


@torch.no_grad()
def run_checkpoint(path, steps):
    path = Path(path).resolve()
    net, cfg, iteration = load_checkpoint(path, DEVICE)
    cfg, suffix = with_steps(cfg, steps)
    out = TEST_OUT / (weights_hash(path) + suffix)
    if (out / "meta.json").exists():
        print(f"cached: {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    task = task_of(cfg)
    check_cfg(cfg, task)
    g = torch.Generator(DEVICE).manual_seed(0)  # one generator over all subjects, in order
    idx = 0
    for study in tqdm(studies()):
        scan, sigma = load(study)
        d = recon_data(scan, sigma, idx) if task == "recon" else sr_data(scan, sigma)
        x = run_model(net, cfg, task, d, sigma, g)
        std = output_std(x, d["x1"], d["mask"], d["std_x0"], d["std_x1"])
        torch.save(dict(x=x.to(torch.complex64), snraware=denoise(x, std)), out / f"{study}.pt")
        idx += scan.kspace.shape[1]
    meta = dict(path=str(path.relative_to(ROOT)), experiment=cfg["experiment"]["name"], iteration=iteration, task=task,
                solver=cfg["sampling"]["solver"], steps=cfg["sampling"]["steps"], seed=0, studies=studies())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def chain_input_std(recon, rh, study):
    # noise std per real component of a chain's SR input: the recon stage's output_std on the recon grid (the R2 input
    # x0 itself for ZERO_FILLED), spread over the SR grid by the zero-padding (* sqrt(block area / grid area), as
    # sr_data's std_x0); FULLY_SAMPLED: sr_data's std_x0
    refs = torch.load(TEST_OUT / "refs" / f"{study}.pt")
    if recon == FULLY_SAMPLED:
        return refs["sr"]["std"]["x0"]
    r = refs["recon"]
    x = r["images"]["x0"] if recon == ZERO_FILLED else torch.load(TEST_OUT / rh / f"{study}.pt")["x"]
    (H, W), (h, w) = SR_GRID["image_crop"], SR_GRID["block"]
    return output_std(x, r["images"]["x1"], r["mask"], r["std"]["x0"], r["std"]["x1"]) * (h * w / (H * W)) ** 0.5


def sr_output_std(x, study, std_in):
    # output_std of an SR grid output against the subject's acquired 0.94 mm scan, std_in: its input's noise std
    r = torch.load(TEST_OUT / "refs" / f"{study}.pt")["sr"]
    return output_std(x, r["images"]["x1"], r["mask"], std_in, r["std"]["x1"])


@torch.no_grad()
def run_chain(recon, sr, steps):
    # recon: a recon checkpoint, ZERO_FILLED or FULLY_SAMPLED, sr: an SR checkpoint or ZERO_PAD, steps: the SR model's
    # sampling steps (None: its cfg's)
    rh = recon if recon in (ZERO_FILLED, FULLY_SAMPLED) else weights_hash(Path(recon).resolve())
    sh = ZERO_PAD if sr == ZERO_PAD else weights_hash(Path(sr).resolve())
    assert recon in (ZERO_FILLED, FULLY_SAMPLED) or (TEST_OUT / rh / "meta.json").exists(), f"{recon} has no test outputs: python -m src.test_set {recon}"
    assert sr != ZERO_PAD or steps is None
    suffix = ""
    if sr != ZERO_PAD:
        net, cfg, iteration = load_checkpoint(Path(sr).resolve(), DEVICE)
        assert task_of(cfg) == "sr", f"{sr} is not a super-resolution model"
        check_cfg(cfg, "sr")
        cfg, suffix = with_steps(cfg, steps)
    out = TEST_OUT / "chain" / f"{rh}_{sh}{suffix}"
    if (out / "meta.json").exists():
        print(f"cached: {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    (H, W), block = SR_GRID["image_crop"], tuple(SR_GRID["block"])
    mask = center_block_mask(H, W, block)
    g = torch.Generator(DEVICE).manual_seed(0)  # one generator over all subjects, in order
    for study in tqdm(studies()):
        scan, sigma = load(study)
        if recon == FULLY_SAMPLED:
            d = sr_data(scan, sigma)  # the SR models' own test input (run_checkpoint)
        else:
            x_recon = torch.load(TEST_OUT / "refs" / f"{study}.pt")["recon"]["images"]["x0"] if recon == ZERO_FILLED \
                else torch.load(TEST_OUT / rh / f"{study}.pt")["x"]
            k = fft2c(x_recon)  # (S, 150, 136)
            assert tuple(k.shape[1:]) == block, k.shape
            big = torch.zeros(k.shape[0], H, W, dtype=k.dtype)
            big[:, mask] = k.reshape(k.shape[0], -1)  # row-major on both sides: DC lands on DC
            d = dict(x0=ifft2c(big), mask=mask.float())
        x = d["x0"] if sr == ZERO_PAD else run_model(net, cfg, "sr", d, sigma, g)
        std = sr_output_std(x, study, chain_input_std(recon, rh, study))
        torch.save(dict(x=x.to(torch.complex64), snraware=denoise(x, std)), out / f"{study}.pt")
    rel = lambda p, zero: p if p in zero else str(Path(p).resolve().relative_to(ROOT))
    meta = dict(recon=rel(recon, (ZERO_FILLED, FULLY_SAMPLED)), sr=rel(sr, (ZERO_PAD,)), sr_iteration=None if sr == ZERO_PAD else iteration,
                solver=None if sr == ZERO_PAD else cfg["sampling"]["solver"],
                steps=None if sr == ZERO_PAD else cfg["sampling"]["steps"], seed=0, studies=studies())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "refs":
        run_refs()
    elif sys.argv[1] == "chain":
        run_chain(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        run_checkpoint(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
