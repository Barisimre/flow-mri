import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from src.checkpoint import ROOT, weights_hash
from src.fft_module import to_channels
from src.metrics import Metrics
from src import solver_study
from src.test_set import FULLY_SAMPLED, TEST_OUT, ZERO_FILLED, ZERO_PAD, studies

# The paper's tables from the test-set outputs of src/test_set.py and src/solver_study.py (README: which runs).
# Scores: per slice on the foreground of the refs (test_set), the Metrics on magnitudes / max |reference| of the slice,
# then the mean over a subject's slices; mean and std (np.std) over the 25 subjects. Raw outputs are scored against the
# raw reference, outputs after SNRAware against the reference after SNRAware.
# Best and significance, per block and metric: the best mean among the competing rows; against every other competing
# row a two-sided Wilcoxon signed-rank test on the paired per-subject values, Holm-corrected over those comparisons (one
# family per block and metric); significant (*) when every corrected p < ALPHA.
#   sr        Table "Super-resolution": blocks raw vs x1 (repetition 3), SNRAware vs x1, SNRAware vs cavg (complex
#             average of all 6 repetitions). Rows: the input (Low resolution), the SR models of SR, and in the cavg
#             block the acquired 0.94 mm repetition 3 (Single repetition). Competing: the SR models.
#   pipeline  Table "Ablation": R2 -> RECON -> Ours, scored raw vs x1 and SNRAware vs cavg, all six R2 rows competing
#             as one family; then, after SNRAware vs cavg only, repetition 3 at 1.5 mm (no SR, zero-padded), at 1.5 mm
#             through Ours, and at 0.94 mm as acquired
#   steps     Appendix "Number of sampling steps": src/solver_study.py's results.json of Ours and Diffusion, blocks as sr,
#             every row of a block competing
# Usage: python -m src.tables

SR = {  # paper name -> checkpoint, in table order
    "ISTA-Net+": "outputs/baseline_ista_net_sr_snr_m4raw_cc/checkpoint_best.pt",
    "T2Net": "outputs/baseline_t2net_sr_snr_m4raw_cc/checkpoint_best.pt",
    "Res-SRDiff": "outputs/res_srdiff_sr_snr_m4raw_cc/checkpoint_best.pt",
    "Regression": "outputs/regression_sr_snr_m4raw_cc/checkpoint_best.pt",
    "Diffusion": "outputs/diffusion_sr_snr_m4raw_cc/checkpoint_best.pt",
    "Ours": "outputs/bridge_sr_snr_m4raw_cc/checkpoint_best.pt",
}
RECON = "outputs/baseline_ista_net_snr_m4raw_cc/checkpoint_best.pt"  # ISTA-Net+, the pipeline's reconstruction
METRICS = ("psnr", "ssim", "lpips", "haarpsi")
BETTER = {"psnr": 1, "ssim": 1, "lpips": -1, "haarpsi": 1}  # +1: higher is better
ALPHA = 0.05
BLOCKS = [("x1", False), ("x1", True), ("cavg", True)]  # (reference, after SNRAware)
DEVICE = "cuda"


def image(study, source, denoised):
    # an SR-grid image: "ref:<name>" (test_set refs: x0 = the SR input, x1, cavg), "<weights hash>" (test_set output)
    # or "chain:<recon>_<sr>" (test_set chain output)
    if source.startswith("ref:"):
        return torch.load(TEST_OUT / "refs" / f"{study}.pt")["sr"]["snraware" if denoised else "images"][source[4:]]
    folder = TEST_OUT / "chain" / source[6:] if source.startswith("chain:") else TEST_OUT / source
    return torch.load(folder / f"{study}.pt")["snraware" if denoised else "x"]


def scores(source, ref, denoised, metrics):
    # {study: {metric: mean over the study's slices}}
    out = {}
    for study in studies():
        fg = torch.load(TEST_OUT / "refs" / f"{study}.pt")["sr"]["fg"][:, None].to(DEVICE)
        x, r = image(study, source, denoised), image(study, f"ref:{ref}", denoised)
        v = metrics(to_channels(x).to(DEVICE), to_channels(r).to(DEVICE), fg)
        out[study] = {m: v[m].mean().item() for m in METRICS}
    return out


def stats(per):
    # {metric: (mean, std) over the subjects}
    return {m: (np.mean([p[m] for p in per.values()]), np.std([p[m] for p in per.values()])) for m in METRICS}


def holm(ps):
    # Holm-adjusted p-values, in the given order
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = running
    return adj


def best(per):
    # per: {row: {study: {metric: value}}} of the competing rows. Returns {metric: (best row, significant)}.
    out = {}
    for m in METRICS:
        mean = {r: np.mean([v[m] for v in per[r].values()]) for r in per}
        b = max(per, key=lambda r: BETTER[m] * mean[r])
        ps = [wilcoxon([per[b][s][m] for s in per[b]], [per[r][s][m] for s in per[b]], alternative="two-sided").pvalue
              for r in per if r != b]
        out[m] = (b, float(holm(ps).max()) < ALPHA)
    return out


def show(title, rows, bests):
    # rows: [(name, per or None)], bests: {metric: (row name, significant)}
    print(f"\n{title}")
    print(f"{'':28}" + "".join(f"{m:>22}" for m in METRICS))
    for name, per in rows:
        s = stats(per)
        cells = []
        for m in METRICS:
            mark = ("*" if bests[m][1] else "+") if bests[m][0] == name else " "
            cells.append(f"{s[m][0]:.5g} ± {s[m][1]:.2g}{mark}".rjust(22))
        print(f"{name:28}" + "".join(cells))


def sr_table(metrics):
    h = {name: weights_hash(ROOT / p) for name, p in SR.items()}
    for ref, denoised in BLOCKS:
        per = {name: scores(h[name], ref, denoised, metrics) for name in SR}
        rows = [("Low resolution", scores("ref:x0", ref, denoised, metrics))] + list(per.items())
        if ref == "cavg":
            rows.append(("Single repetition", scores("ref:x1", ref, denoised, metrics)))
        show(f"SR, reference {ref}{', after SNRAware' if denoised else ', raw'}", rows, best(per))


def pipeline_table(metrics):
    rh, sh = weights_hash(ROOT / RECON), weights_hash(ROOT / SR["Ours"])
    r2 = {"R2": f"chain:{ZERO_FILLED}_{ZERO_PAD}", "R2 + recon": f"chain:{rh}_{ZERO_PAD}", "R2 + recon + SR": f"chain:{rh}_{sh}"}
    per = {}
    for denoised, ref in ((False, "x1"), (True, "cavg")):
        for name, source in r2.items():
            per[name + (" + SNRAware" if denoised else "")] = scores(source, ref, denoised, metrics)
    r1 = {"R1 1.5 mm + SNRAware": f"chain:{FULLY_SAMPLED}_{ZERO_PAD}", "R1 1.5 mm + SR + SNRAware": sh,
          "R1 0.94 mm + SNRAware": "ref:x1"}
    rows = list(per.items()) + [(name, scores(source, "cavg", True, metrics)) for name, source in r1.items()]
    show("Pipeline ablation, raw rows vs x1, SNRAware rows vs cavg (significance over the six R2 rows)", rows, best(per))


def steps_table():
    for ref, denoised in BLOCKS:
        case = f"snraware vs {ref}" if denoised else "raw"
        per = {}
        for name in ("Ours", "Diffusion"):
            r = json.loads((solver_study.OUT / weights_hash(ROOT / SR[name]) / "results.json").read_text())
            assert r["subjects"] == studies()
            for row in r["rows"]:
                per[f"{name}, steps {row['steps']}"] = dict(zip(r["subjects"], row["subjects"][case]))
        show(f"Sampling steps, reference {ref}{', after SNRAware' if denoised else ', raw'}", list(per.items()), best(per))


if __name__ == "__main__":
    print(f"mean ± std over {len(studies())} subjects; * best and significant (Wilcoxon, Holm, p < {ALPHA}), + best")
    metrics = Metrics(DEVICE)
    sr_table(metrics)
    pipeline_table(metrics)
    steps_table()
