"""Gaussian diffusion: forward process, training loss, DDPM and DDIM samplers.

Conventions
-----------
* ``t = 0`` is the least noisy level and ``t = num_timesteps - 1`` is almost pure noise.
* The network predicts the noise ``eps``, not the clean image.
* Images are scaled to [-1, 1].
* Guidance follows Ho & Salimans (2022): ``w = 0`` is the plain conditional model.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from tqdm import tqdm


def linear_beta_schedule(num_timesteps: int, start: float = 1e-4, end: float = 0.02) -> Tensor:
    """Schedule of Ho et al. (2020)."""
    return torch.linspace(start, end, num_timesteps)


def cosine_beta_schedule(num_timesteps: int, s: float = 0.008) -> Tensor:
    """Schedule of Nichol & Dhariwal (2021)."""
    t = torch.linspace(0, num_timesteps, num_timesteps + 1) / num_timesteps
    alpha_bar = torch.cos((t + s) / (1 + s) * torch.pi / 2) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    return torch.clip(1 - alpha_bar[1:] / alpha_bar[:-1], 1e-4, 0.9999)


def _at(values: Tensor, t: Tensor) -> Tensor:
    """Pick one coefficient per image, shaped (B, 1, 1, 1) for broadcasting."""
    return values[t].view(-1, 1, 1, 1)


class GaussianDiffusion:
    """Holds the noise schedule. It has no learned parameters."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: torch.device | str = "cpu",
    ):
        if schedule == "linear":
            betas = linear_beta_schedule(num_timesteps, beta_start, beta_end)
        elif schedule == "cosine":
            betas = cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"unknown schedule: {schedule!r}")

        self.num_timesteps = num_timesteps
        self.device = device

        # Products of 1000 factors: computed in float64, stored in float32.
        betas = betas.to(device).double()
        alphas = 1 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
        posterior_variance = betas * (1 - alpha_bar_prev) / (1 - alpha_bar)

        self.alpha_bar = alpha_bar.float()
        self.sqrt_alpha_bar = alpha_bar.sqrt().float()
        self.sqrt_one_minus_alpha_bar = (1 - alpha_bar).sqrt().float()
        self.sqrt_recip_alpha_bar = (1 / alpha_bar).sqrt().float()
        self.sqrt_recip_alpha_bar_minus_one = (1 / alpha_bar - 1).sqrt().float()
        self.posterior_std = posterior_variance.sqrt().float()
        self.posterior_coef_x0 = (betas * alpha_bar_prev.sqrt() / (1 - alpha_bar)).float()
        self.posterior_coef_xt = ((1 - alpha_bar_prev) * alphas.sqrt() / (1 - alpha_bar)).float()

    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """Noise clean images straight to level t: sqrt(ab) * x0 + sqrt(1 - ab) * eps."""
        return _at(self.sqrt_alpha_bar, t) * x0 + _at(self.sqrt_one_minus_alpha_bar, t) * noise

    def predict_x0(self, x_t: Tensor, t: Tensor, eps: Tensor) -> Tensor:
        """Invert ``q_sample`` for a given noise."""
        return (
            _at(self.sqrt_recip_alpha_bar, t) * x_t
            - _at(self.sqrt_recip_alpha_bar_minus_one, t) * eps
        )

    def training_loss(
        self, model: nn.Module, x0: Tensor, y: Tensor, label_dropout: float = 0.1
    ) -> Tensor:
        """Mean squared error between the true and the predicted noise.

        A fraction ``label_dropout`` of the labels is replaced by the null class, so that one
        network learns both the conditional and the unconditional prediction.
        """
        batch = x0.shape[0]
        t = torch.randint(0, self.num_timesteps, (batch,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        if label_dropout > 0:
            dropped = torch.rand(batch, device=x0.device) < label_dropout
            y = torch.where(dropped, model.num_classes, y)
        return F.mse_loss(model(x_t, t, y), noise)

    @staticmethod
    def _guided_eps(model: nn.Module, x: Tensor, t: Tensor, y: Tensor, guidance: float) -> Tensor:
        """Return (1 + w) * eps(x, y) - w * eps(x, null), using a single doubled batch."""
        if guidance == 0:
            return model(x, t, y)
        null = torch.full_like(y, model.num_classes)
        out = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
        conditional, unconditional = out.chunk(2)
        return (1 + guidance) * conditional - guidance * unconditional

    @torch.no_grad()
    def sample_ddpm(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        y: Tensor,
        guidance: float = 1.0,
        progress: bool = False,
    ) -> Tensor:
        """Ancestral sampling of Ho et al. (2020): one network call per noise level."""
        x = torch.randn(shape, device=self.device)
        steps = reversed(range(self.num_timesteps))
        for i in tqdm(steps, total=self.num_timesteps, desc="DDPM", disable=not progress):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            eps = self._guided_eps(model, x, t, y, guidance)
            x0 = self.predict_x0(x, t, eps).clamp(-1, 1)
            mean = _at(self.posterior_coef_x0, t) * x0 + _at(self.posterior_coef_xt, t) * x
            x = mean + _at(self.posterior_std, t) * torch.randn_like(x)  # std is 0 at t = 0
        return x

    @torch.no_grad()
    def sample_ddim(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        y: Tensor,
        num_steps: int = 50,
        eta: float = 0.0,
        guidance: float = 1.0,
        progress: bool = False,
    ) -> Tensor:
        """Sampling of Song et al. (2021) on a subset of levels; deterministic when eta = 0.

        The last step lands on level 0, whose alpha_bar is 0.9999 and not exactly 1. The leftover
        noise (std 0.01) is invisible, and is kept so that the published FID stays reproducible.
        """
        levels = torch.linspace(0, self.num_timesteps - 1, num_steps + 1).long().flip(0).tolist()
        pairs = list(zip(levels[:-1], levels[1:], strict=True))

        x = torch.randn(shape, device=self.device)
        for current, following in tqdm(pairs, desc="DDIM", disable=not progress):
            t = torch.full((shape[0],), current, device=self.device, dtype=torch.long)
            eps = self._guided_eps(model, x, t, y, guidance)
            ab, ab_next = self.alpha_bar[current], self.alpha_bar[following]

            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            sigma = eta * ((1 - ab_next) / (1 - ab)).sqrt() * (1 - ab / ab_next).sqrt()
            x = ab_next.sqrt() * x0 + (1 - ab_next - sigma**2).clamp(min=0).sqrt() * eps
            if eta > 0:
                x = x + sigma * torch.randn_like(x)
        return x
