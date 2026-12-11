import hashlib
from pathlib import Path

import torch

from src.nets import build_model

# Checkpoints: src/train.py writes outputs/<experiment>/checkpoint_<it>.pt and checkpoint_best.pt (net, ema, opt,
# iteration, cfg). Inference uses the EMA weights and the cfg stored in the checkpoint. Outputs are cached under the
# first 12 hex of the checkpoint file's sha256.

ROOT = Path(__file__).parent.parent
OUTPUTS = ROOT / "outputs"


def weights_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu")
    net = build_model(ckpt["cfg"]["model"]).to(device)
    net.load_state_dict(ckpt["ema"])
    return net.eval(), ckpt["cfg"], ckpt["iteration"]
