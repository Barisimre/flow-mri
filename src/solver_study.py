import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src.checkpoint import ROOT, load_checkpoint, weights_hash
from src.fft_module import to_channels
from src.metrics import Metrics
from src.test_set import DEVICE, TEST_OUT, check_cfg, denoise, load, output_std, run_model, sr_data, studies, task_of

# Number of sampling steps (paper appendix) of one super-resolution flow matching or diffusion checkpoint on the M4Raw
# test set: every (solver, steps) of SETTINGS for its kind (the checkpoint's sampling.solver: euler / heun = flow,
# ddim = diffusion), exactly test_set.run_checkpoint (sr task: same input, normalization, hard DC, one generator seeded
# 0 over the subjects in order, so every setting starts from the same source draws) with only sampling.solver and
# sampling.steps replaced. Heun takes 2 network evaluations per step (flow.sample), Euler and DDIM 1.
# Cases: all 25 test subjects, every slice. Scores as the paper's SR table: raw against repetition 3 (x1, raw), after
# SNRAware (output_std, as run_checkpoint) against each of REFS after SNRAware (repetition 3, the complex average
# of all 6 repetitions; test_set refs), on the refs' foreground, the metrics per slice, mean per subject, then mean
# and std over the subjects. src/tables.py reads results.json for the table and its significance.
# Usage: python -m src.solver_study <checkpoint.pt>   -> OUT / <weights hash> / <solver>_<steps> / <study>.pt (x, snraware)
#                                                         and OUT / <weights hash> / results.json
# A setting whose folder has a done.json for the same subjects is not re-run.

OUT = TEST_OUT / "solver_study"
STEPS = (1, 5, 10, 25, 100)
SETTINGS = {"flow": [("euler", n) for n in STEPS], "diffusion": [("ddim", n) for n in STEPS]}  # (solver, steps)
KIND = {"euler": "flow", "heun": "flow", "ddim": "diffusion"}
RAW_REF, REFS = "x1", ("x1", "cavg")
METRICS = ("psnr", "ssim", "lpips", "haarpsi")


@torch.no_grad()
def run_setting(net, cfg, solver, steps, folder, subjects):
    if (folder / "done.json").exists() and json.loads((folder / "done.json").read_text())["subjects"] == subjects:
        return
    folder.mkdir(parents=True, exist_ok=True)
    c = copy.deepcopy(cfg)
    c["sampling"]["solver"], c["sampling"]["steps"] = solver, steps
    g = torch.Generator(DEVICE).manual_seed(0)  # one generator over the subjects, in order (as test_set)
    for study in subjects:
        scan, sigma = load(study)
        d = sr_data(scan, sigma)
        x = run_model(net, c, "sr", d, sigma, g)
        std = output_std(x, d["x1"], d["mask"], d["std_x0"], d["std_x1"])
        torch.save(dict(x=x.to(torch.complex64), snraware=denoise(x, std)), folder / f"{study}.pt")
        print(f"{solver} {steps}: {study}", flush=True)
    (folder / "done.json").write_text(json.dumps(dict(solver=solver, steps=steps, subjects=subjects)))


@torch.no_grad()
def score(folder, subjects, metrics):
    # {"raw" or "snraware vs <ref>": {metric: [mean, std] over subjects}} and the per-subject means
    cases = [("raw", "x", "images", RAW_REF)] + [(f"snraware vs {ref}", "snraware", "snraware", ref) for ref in REFS]
    per = {c[0]: [] for c in cases}
    for study in subjects:
        out, r = torch.load(folder / f"{study}.pt"), torch.load(TEST_OUT / "refs" / f"{study}.pt")["sr"]
        fg = r["fg"][:, None].to(DEVICE)
        for name, key, part, ref in cases:
            v = metrics(to_channels(out[key]).to(DEVICE), to_channels(r[part][ref]).to(DEVICE), fg)
            per[name].append({m: v[m].mean().item() for m in METRICS})
    stats = {d: {m: [float(np.mean([p[m] for p in per[d]])), float(np.std([p[m] for p in per[d]]))] for m in METRICS} for d in per}
    return stats, per


def main(path):
    path = Path(path).resolve()
    h = weights_hash(path)
    net, cfg, iteration = load_checkpoint(path, DEVICE)
    assert task_of(cfg) == "sr", "a super-resolution checkpoint"
    kind = KIND[cfg["sampling"]["solver"]]
    check_cfg(cfg, "sr")
    subjects = studies()
    for solver, steps in SETTINGS[kind]:
        run_setting(net, cfg, solver, steps, OUT / h / f"{solver}_{steps}", subjects)
    metrics = Metrics(DEVICE)
    rows = []
    for solver, steps in SETTINGS[kind]:
        stats, per = score(OUT / h / f"{solver}_{steps}", subjects, metrics)
        rows.append(dict(solver=solver, steps=steps, nfe=steps * (2 if solver == "heun" else 1), stats=stats, subjects=per))
    result = dict(checkpoint=str(path.relative_to(ROOT)), iteration=iteration, raw_ref=RAW_REF, refs=REFS, subjects=subjects, rows=rows)
    (OUT / h / "results.json").write_text(json.dumps(result, indent=1))
    for d in rows[0]["stats"]:
        print(f"\n{d if d != 'raw' else f'raw vs {RAW_REF}'}, mean ± std over {len(subjects)} subjects")
        print("solver steps NFE  " + "  ".join(f"{m:>14}" for m in METRICS))
        for r in rows:
            print(f"{r['solver']:>6} {r['steps']:>5} {r['nfe']:>3}  " + "  ".join(f"{r['stats'][d][m][0]:7.4f} ±{r['stats'][d][m][1]:.4f}" for m in METRICS))


if __name__ == "__main__":
    main(sys.argv[1])
