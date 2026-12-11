from src.nets.baselines.ista_net import ISTANet
from src.nets.baselines.res_srdiff import ResSRDiffUNet
from src.nets.baselines.t2net import T2Net

# The baseline models, one file per model, all with the shared interface documented in
# common.py: forward(x, t, cond, measured) -> (B, 2, H, W). Selected by the "name" key of a config's model section
# (src/nets/__init__.py build_model).

MODELS = {
    "ista_net": ISTANet,
    "t2net": T2Net,
    "res_srdiff": ResSRDiffUNet,
}
