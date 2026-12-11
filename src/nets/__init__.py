from src.nets.unet import UNet
from src.nets.baselines import MODELS as BASELINES

MODELS = {"unet_flex": UNet, **BASELINES}


def build_model(cfg):
    # cfg: the config's model section. "name" selects the class from MODELS, the remaining keys are its kwargs.
    cfg = dict(cfg)
    return MODELS[cfg.pop("name")](**cfg)
