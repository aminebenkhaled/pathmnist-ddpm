"""Build models from a config, and load trained checkpoints."""

from pathlib import Path

import torch

from .diffusion import GaussianDiffusion
from .unet import UNet


def build_model(config: dict, device: torch.device) -> UNet:
    return UNet(**config["model"], image_size=config["data"]["image_size"]).to(device)


def build_diffusion(config: dict, device: torch.device) -> GaussianDiffusion:
    return GaussianDiffusion(**config["diffusion"], device=device)


def load_for_sampling(
    path: str | Path, device: torch.device
) -> tuple[UNet, GaussianDiffusion, dict]:
    """Return the network with its EMA weights, the diffusion process and the training config."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = build_model(config, device)
    model.load_state_dict(checkpoint["ema"])
    return model.eval(), build_diffusion(config, device), config
