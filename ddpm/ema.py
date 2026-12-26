"""Exponential moving average of the weights, used for sampling."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn


class EMA:
    """Keep a smoothed copy of the model's parameters.

    >>> ema.update(model)                 # after each optimizer step
    >>> with ema.average_weights(model):  # to generate images
    ...     ...
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {name: p.detach().clone() for name, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            self.shadow[name].mul_(self.decay).add_(param, alpha=1 - self.decay)

    @contextmanager
    def average_weights(self, model: nn.Module) -> Iterator[None]:
        """Temporarily put the averaged weights in the model."""
        original = {name: p.detach().clone() for name, p in model.named_parameters()}
        self._copy(self.shadow, model)
        try:
            yield
        finally:
            self._copy(original, model)

    @staticmethod
    @torch.no_grad()
    def _copy(weights: dict[str, Tensor], model: nn.Module) -> None:
        for name, param in model.named_parameters():
            param.copy_(weights[name])

    def state_dict(self) -> dict[str, Tensor]:
        return {name: value.cpu() for name, value in self.shadow.items()}

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        for name, value in state.items():
            self.shadow[name].copy_(value)
