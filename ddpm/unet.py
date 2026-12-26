"""U-Net that predicts the noise in an image, given the noise level and the class."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def timestep_embedding(timesteps: Tensor, dim: int, max_period: int = 10_000) -> Tensor:
    """Encode integer noise levels as cosines and sines: (B,) -> (B, dim)."""
    half = dim // 2
    exponents = torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    frequencies = torch.exp(-math.log(max_period) * exponents)
    angles = timesteps[:, None].float() * frequencies[None]
    embedding = torch.cat([angles.cos(), angles.sin()], dim=-1)
    return F.pad(embedding, (0, dim % 2))


class ResBlock(nn.Module):
    """Two convolutions with a residual connection, shifted by the (t, y) embedding."""

    def __init__(self, in_channels: int, out_channels: int, emb_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Multi-head self-attention between all spatial positions."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        if channels % num_heads:
            raise ValueError(f"{channels} channels cannot be split into {num_heads} heads")
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        head_dim = c // self.num_heads
        q, k, v = (
            part.view(b, self.num_heads, head_dim, h * w)
            for part in self.qkv(self.norm(x)).chunk(3, dim=1)
        )
        scores = torch.einsum("bhcn,bhcm->bhnm", q, k) * head_dim**-0.5
        out = torch.einsum("bhnm,bhcm->bhcn", scores.softmax(dim=-1), v)
        return x + self.proj(out.reshape(b, c, h, w))


class Downsample(nn.Module):
    """Halve the spatial size with a strided convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Double the spatial size by nearest-neighbour copy, then smooth with a convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """Noise predictor eps(x_t, t, y).

    Label ``num_classes`` is the "null" class: it stands for "no label" and is what
    classifier-free guidance uses for its unconditional prediction.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        attention_resolutions: Sequence[int] = (16,),
        dropout: float = 0.1,
        num_classes: int = 9,
        time_emb_dim: int = 256,
        image_size: int = 32,
    ):
        super().__init__()
        stride = 2 ** (len(channel_mults) - 1)
        if image_size % stride:
            raise ValueError(f"image_size must be a multiple of {stride}, got {image_size}")
        self.num_classes = num_classes
        self.base_channels = base_channels

        self.class_emb = nn.Embedding(num_classes + 1, time_emb_dim)
        with torch.no_grad():
            self.class_emb.weight[num_classes].zero_()
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        def make_block(in_ch: int, out_ch: int, resolution: int) -> nn.ModuleList:
            layers = nn.ModuleList([ResBlock(in_ch, out_ch, time_emb_dim, dropout)])
            if resolution in attention_resolutions:
                layers.append(AttnBlock(out_ch))
            return layers

        channels, resolution = base_channels, image_size
        skip_channels = [channels]  # channels of every feature map kept for the way up

        self.down_blocks = nn.ModuleList()
        for level, mult in enumerate(channel_mults):
            for _ in range(num_res_blocks):
                self.down_blocks.append(make_block(channels, base_channels * mult, resolution))
                channels = base_channels * mult
                skip_channels.append(channels)
            if level < len(channel_mults) - 1:
                self.down_blocks.append(nn.ModuleList([Downsample(channels)]))
                skip_channels.append(channels)
                resolution //= 2

        self.mid_block1 = ResBlock(channels, channels, time_emb_dim, dropout)
        self.mid_attn = AttnBlock(channels)
        self.mid_block2 = ResBlock(channels, channels, time_emb_dim, dropout)

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            for _ in range(num_res_blocks + 1):  # one more, to use up every skip
                in_ch = channels + skip_channels.pop()
                self.up_blocks.append(make_block(in_ch, base_channels * mult, resolution))
                channels = base_channels * mult
            if level > 0:
                self.up_blocks.append(nn.ModuleList([Upsample(channels)]))
                resolution *= 2

        self.norm_out = nn.GroupNorm(32, channels)
        self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)  # the untrained network predicts zero noise
        nn.init.zeros_(self.conv_out.bias)

    @staticmethod
    def _run(block: nn.ModuleList, h: Tensor, emb: Tensor) -> Tensor:
        for layer in block:
            h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)
        return h

    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
        """Map noisy images (B, C, H, W), levels (B,) and labels (B,) to predicted noise."""
        emb = self.time_mlp(timestep_embedding(t, self.base_channels)) + self.class_emb(y)

        h = self.conv_in(x)
        skips = [h]
        for block in self.down_blocks:
            h = self._run(block, h, emb)
            skips.append(h)

        h = self.mid_block1(h, emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, emb)

        for block in self.up_blocks:
            if not isinstance(block[0], Upsample):
                h = torch.cat([h, skips.pop()], dim=1)
            h = self._run(block, h, emb)

        return self.conv_out(F.silu(self.norm_out(h)))
