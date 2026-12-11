import copy
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
import wandb
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import diffusion, flow, resshift
from src.fft_module import to_channels, to_complex
from src.m4raw.dataset import SliceDataset
from src.metrics import Metrics
from src.nets import build_model
from src.snraware import snraware

# Trains one experiment from its config. Every evaluation.every iterations the EMA weights are scored on data.val
# (evaluate), per R in evaluation.accelerations; wandb groups:
#   val_highlight/   val loss, dc psnr / ssim / lpips / haarpsi
#   val_dc/          the other dc metrics (dc = sampling with P in every step)
#   val_nodc/        sampling without P, only with "none" in sampling.data_consistency
#   val_zerofilled/  the zero-filled x0
#   val_*_snraware/  the same after SNRAware on both images (snraware_scores)
#   val_images/      evaluation.image_slices
# Names end in _R{R} only with more than one evaluation R.
# Output logging.out_dir/<experiment.name>/: checkpoint_<it>.pt every logging.checkpoint_every, and checkpoint_best.pt +
# best.yaml for the best evaluation.select_best.
# Usage: python -m src.train configs/bridge_sr_snr_m4raw_cc.yaml

DC = {"hard": ("dc", True), "none": ("nodc", False)}  # sampling.data_consistency -> (method name, P in flow.sample)
HIGHLIGHT = ["psnr", "ssim", "lpips", "haarpsi"]


def r_suffix(R, cfg):
    return f"_R{R}" if len(cfg["evaluation"]["accelerations"]) > 1 else ""


def prepare(batch, device):
    # a loader batch on the device and its DC projection
    batch = {k: v.to(device) for k, v in batch.items()}
    return batch, lambda v: flow.project(v, batch["mask"])


def train_loss(net, batch, proj, cfg, generator):
    # flow.loss (flow and regression: draws t, then the source), diffusion.loss (method.t_sampling ddpm: draws k, then
    # eps) or resshift.loss (method.t_sampling resshift: draws t, then eps). generator None = the global RNG (training)
    m, multiple = cfg["method"], cfg["data"]["pad_to_multiple"]
    x0 = batch["x0"]
    if m["t_sampling"] == "resshift":
        t = torch.randint(0, m["timesteps"], (x0.shape[0],), device=x0.device, generator=generator)
        eps = torch.randn(x0.shape, device=x0.device, generator=generator)
        return resshift.loss(net, batch, t, eps, m, multiple, proj)
    if m["t_sampling"] == "ddpm":
        k = torch.randint(0, m["timesteps"], (x0.shape[0],), device=x0.device, generator=generator)
        eps = torch.randn(x0.shape, device=x0.device, generator=generator)
        return diffusion.loss(net, batch, k, eps, m["timesteps"], m["noise_std"], multiple, proj)
    t = flow.draw_t(m["t_sampling"], x0.shape[0], x0.device, generator)
    x_src = flow.draw_source(x0, proj, m["source"], m["noise_std"], generator)
    return flow.loss(net, batch, x_src, t, multiple, proj, m["data_consistency"] == "hard")


def reconstruct(net, x0, proj, hard, cond, cfg, solver, steps, generator):
    # flow.sample from a fresh source draw (euler / heun), diffusion.sample (ddim, hard DC only) or resshift.sample
    # (resshift, hard DC only, all method.timesteps steps)
    m, multiple = cfg["method"], cfg["data"]["pad_to_multiple"]
    if solver == "resshift":
        assert hard and steps == m["timesteps"]
        return resshift.sample(net, x0, proj, cond, m, multiple, generator)
    if solver == "ddim":
        assert hard
        return diffusion.sample(net, x0, proj, cond, steps, m["timesteps"], m["noise_std"], multiple, generator)
    x_src = flow.draw_source(x0, proj, m["source"], m["noise_std"], generator)
    return flow.sample(net, x_src, proj, hard, cond, steps, multiple, solver)


def reconstructions(net, batch, cfg, generator, proj):
    # {method: x}: one sampling per sampling.data_consistency, each from a fresh source draw, and the zero-filled x0
    s = cfg["sampling"]
    out = {}
    for dc in s["data_consistency"]:
        name, project = DC[dc]
        out[name] = reconstruct(net, batch["x0"], proj, project, batch["cond"], cfg, s["solver"], s["steps"], generator)
    out["zerofilled"] = batch["x0"]
    return out


def collect(volumes, dataset, start, batch, recons):
    # Adds a val batch to volumes: (scan index, R) -> {method / "x1" / "foreground": per-slice list} in scanner units on
    # the CPU. start: index in dataset.items of the batch's first slice (the val loader is not shuffled).
    for b in range(batch["x1"].shape[0]):
        i, rep, sl, R = dataset.items[start + b]
        v = volumes[i, R]
        for method, x in recons.items():
            v[method].append((x[b] * batch["scale"][b]).cpu())
        v["x1"].append((batch["x1"][b] * batch["scale"][b]).cpu())
        v["foreground"].append(batch["foreground"][b].cpu())


def snraware_scores(volumes, dataset, cfg, metrics, cache, device):
    # Per val volume, every reconstruction and x1 denoised by SNRAware (evaluation.snraware) in scanner units with the
    # noise std of the scan's x1 (dataset.image_noise), then scored on the same foreground. The denoised x1 and
    # zero-filled x0 never change, so they are kept in cache. Returns ({(method_snraware, R, metric): per-slice
    # values}, {(scan index, R): {method / "x1": (slices, 2, H, W)}}).
    sn = cfg["evaluation"]["snraware"]
    scores = defaultdict(list)
    denoised = defaultdict(dict)
    for (i, R), v in tqdm(volumes.items(), desc="SNRAware", disable=not sys.stderr.isatty()):
        std = dataset.image_noise[i]
        denoise = lambda x: to_channels(snraware(to_complex(torch.stack(x)), std, sn["size"], sn["scaling"], device))
        if (i, R, "x1") not in cache:
            cache[i, R, "x1"] = denoise(v["x1"])
        denoised[i, R]["x1"] = cache[i, R, "x1"]
        ref, fg = cache[i, R, "x1"].to(device), torch.stack(v["foreground"]).to(device)
        for method in [m for m in v if m not in ("x1", "foreground")]:
            if method == "zerofilled":
                if (i, R, method) not in cache:
                    cache[i, R, method] = denoise(v[method])
                x = cache[i, R, method]
            else:
                x = denoise(v[method])
            denoised[i, R][method] = x
            for name, values in metrics(x.to(device), ref, fg).items():
                scores[f"{method}_snraware", R, name] += values.tolist()
    return scores, denoised


@torch.no_grad()
def evaluate(net, loader, cfg, metrics, device, cache):
    # Val loss (train_loss, t / k from a generator seeded with 0, mean over slices) and the metrics per slice, raw and after
    # SNRAware (cache: see snraware_scores).
    # Returns ({(method, R, metric): mean}, loss, volumes, denoised).
    g = torch.Generator(device).manual_seed(0)
    loss_sum, n = 0.0, 0
    scores = defaultdict(list)
    volumes = defaultdict(lambda: defaultdict(list))
    for batch in tqdm(loader, desc="val", disable=not sys.stderr.isatty()):
        batch, proj = prepare(batch, device)
        B = batch["x0"].shape[0]
        loss_sum += train_loss(net, batch, proj, cfg, g).item() * B
        recons = reconstructions(net, batch, cfg, g, proj)
        for method, x in recons.items():
            for name, values in metrics(x, batch["x1"], batch["foreground"]).items():
                for R, v in zip(batch["R"].tolist(), values.tolist()):
                    scores[method, R, name].append(v)
        collect(volumes, loader.dataset, n, batch, recons)
        n += B
    snr_scores, denoised = snraware_scores(volumes, loader.dataset, cfg, metrics, cache, device)
    scores |= snr_scores
    return {key: float(np.mean(v)) for key, v in scores.items()}, loss_sum / n, volumes, denoised


def log_of(scores, loss, cfg):
    log = {"val_highlight/loss": loss}
    for (method, R, name), v in sorted(scores.items()):
        group = "highlight" if method == "dc" and name in HIGHLIGHT else method
        log[f"val_{group}/{name}{r_suffix(R, cfg)}"] = v
    return log


def image_row(cols, error_max):
    # cols: {name: (x, ref)} complex (H, W). Top |x| / max |raw reference| on [0, 1] (the first ref is the raw one),
    # bottom |x - ref| / that max, "hot" on [0, error_max]. Returns (2H, n W, 3) in [0, 1].
    peak = next(iter(cols.values()))[1].abs().max()
    top = torch.cat([x.abs() / peak for x, _ in cols.values()], dim=1).clamp(0, 1)[..., None].repeat(1, 1, 3)
    err = torch.cat([(x - ref).abs() / peak for x, ref in cols.values()], dim=1) / error_max
    bottom = torch.from_numpy(matplotlib.colormaps["hot"](err.clamp(0, 1).cpu().numpy())[..., :3]).float()
    return torch.cat([top.cpu(), bottom], dim=0)


def image_columns(volumes, denoised, dataset, cfg):
    # {(scan, slice, R): image_row columns} for evaluation.image_slices: every method, the reference, then the first
    # method (dc) and the reference after SNRAware (against the denoised reference)
    ev = cfg["evaluation"]
    index = {dataset.scans[i].name: i for i, rep, sl, R in dataset.items}
    out = {}
    for scan, sl in ev["image_slices"]:
        for R in ev["accelerations"]:
            v, d = volumes[index[scan], R], denoised[index[scan], R]
            methods = [m for m in v if m not in ("x1", "foreground")]
            cols = {m: (v[m][sl], v["x1"][sl]) for m in methods} | {"reference": (v["x1"][sl], v["x1"][sl])}
            cols |= {f"{methods[0]}_snraware": (d[methods[0]][sl], d["x1"][sl]), "reference_snraware": (d["x1"][sl], d["x1"][sl])}
            out[scan, sl, R] = {name: (to_complex(x), to_complex(ref)) for name, (x, ref) in cols.items()}
    return out


def images(volumes, denoised, dataset, cfg):
    out = {}
    for (scan, sl, R), cols in image_columns(volumes, denoised, dataset, cfg).items():
        caption = f"{' | '.join(cols)}. Top: |x|, bottom: |x - reference| on [0, {cfg['evaluation']['error_max']}] of the reference max"
        rgb = image_row(cols, cfg["evaluation"]["error_max"])
        out[f"val_images/{scan}_s{sl}{r_suffix(R, cfg)}"] = wandb.Image((255 * rgb).round().byte().numpy(), caption=caption)
    return out


def save_checkpoint(path, net, ema, opt, it, cfg):
    torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), iteration=it, cfg=cfg), path)


def keep_best(log, best, out, run, net, ema, opt, it, cfg):
    # On a new best evaluation.select_best (higher is better): checkpoint_best.pt, best.yaml and the wandb summary
    key = cfg["evaluation"]["select_best"]
    if log[key] <= best:
        return best
    save_checkpoint(out / "checkpoint_best.pt", net, ema, opt, it, cfg)
    yaml.safe_dump({"iteration": it, "select_best": key, "scores": {k: float(v) for k, v in log.items()}},
                   open(out / "best.yaml", "w"), sort_keys=False)
    run.summary["best/iteration"] = it
    run.summary[f"best/{key}"] = float(log[key])
    print(f"new best {key} {log[key]:.4f} at iteration {it}")
    return float(log[key])


def learning_rate(it, tr):
    # constant lr until decay_start * iterations, then cosine decay to lr_min at the last iteration
    start = tr["decay_start"] * tr["iterations"]
    if it <= start:
        return tr["lr"]
    progress = (it - start) / (tr["iterations"] - start)
    return tr["lr_min"] + (tr["lr"] - tr["lr_min"]) * 0.5 * (1 + math.cos(math.pi * progress))


def main(config_path):
    cfg = yaml.safe_load(open(config_path))
    exp, d, m, tr, lg = cfg["experiment"], cfg["data"], cfg["method"], cfg["training"], cfg["logging"]
    assert m["data_consistency"] in ("hard", "none") and cfg["sampling"]["solver"] in ("euler", "heun", "ddim", "resshift")
    assert (m["t_sampling"] == "ddpm") == (cfg["sampling"]["solver"] == "ddim"), "diffusion trains with ddpm, samples with ddim"
    assert m["t_sampling"] != "ddpm" or m["data_consistency"] == "hard", "diffusion.loss is hard DC only"
    assert (m["t_sampling"] == "resshift") == (cfg["sampling"]["solver"] == "resshift"), "resshift trains and samples together"
    assert m["t_sampling"] != "resshift" or m["data_consistency"] == "hard", "resshift.loss is hard DC only"

    torch.manual_seed(exp["seed"])
    np.random.seed(exp["seed"])
    random.seed(exp["seed"])
    device = "cuda"
    out = Path(lg["out_dir"]) / exp["name"]
    out.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(SliceDataset(d["train"], cfg, train=True), batch_size=tr["batch_size"], shuffle=True,
                              num_workers=tr["num_workers"], drop_last=True, persistent_workers=True)
    val_loader = DataLoader(SliceDataset(d["val"], cfg, train=False), batch_size=cfg["evaluation"]["batch_size"],
                            num_workers=tr["num_workers"])
    net = build_model(cfg["model"]).to(device)
    # EMA: parameters and float buffers (BatchNorm stats) averaged, integer buffers copied; eval mode, so evaluations
    # never change it
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=tr["lr"], betas=tr["betas"], weight_decay=tr["weight_decay"])  # float32
    metrics = Metrics(device)
    run = wandb.init(project=lg["wandb_project"], name=exp["name"], config=cfg, mode=lg["wandb_mode"], dir=out)
    print(f"{len(train_loader.dataset)} train samples, {len(val_loader.dataset.items)} scored val slices, "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")

    batches = iter(train_loader)
    grad_norms = []
    best = -math.inf
    snraware_cache = {}
    for it in range(1, tr["iterations"] + 1):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(train_loader)
            batch = next(batches)
        batch, proj = prepare(batch, device)
        loss = train_loss(net, batch, proj, cfg, None)
        opt.zero_grad()
        loss.backward()
        max_norm = tr["grad_clip"] if tr["grad_clip"] is not None else math.inf  # inf: only measures the norm
        grad_norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm).item())
        for group in opt.param_groups:
            group["lr"] = learning_rate(it, tr)
        opt.step()
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), net.parameters()):
                p_ema.lerp_(p, 1 - tr["ema_decay"])
            for b_ema, b in zip(ema.buffers(), net.buffers()):
                b_ema.lerp_(b, 1 - tr["ema_decay"]) if b.is_floating_point() else b_ema.copy_(b)

        if it % lg["log_every"] == 0:
            run.log({"train/loss": loss.item(), "train/lr": learning_rate(it, tr),
                     "train/grad_norm_mean": np.mean(grad_norms), "train/grad_norm_max": np.max(grad_norms)}, step=it)
            grad_norms = []
        if it % cfg["evaluation"]["every"] == 0:
            scores, val_loss, volumes, denoised = evaluate(ema, val_loader, cfg, metrics, device, snraware_cache)
            log = log_of(scores, val_loss, cfg)
            run.log(log | images(volumes, denoised, val_loader.dataset, cfg), step=it)
            print(it, {k: round(v, 4) for k, v in log.items() if k.startswith("val_highlight")})
            best = keep_best(log, best, out, run, net, ema, opt, it, cfg)
        if it % lg["checkpoint_every"] == 0:
            save_checkpoint(out / f"checkpoint_{it}.pt", net, ema, opt, it, cfg)
    run.finish()


if __name__ == "__main__":
    main(sys.argv[1])
