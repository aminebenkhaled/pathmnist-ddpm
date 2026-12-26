"""Fast CPU tests: shapes, closed-form identities and sampler correctness."""

import pytest
import torch
from torch import nn

from ddpm import EMA, GaussianDiffusion, UNet
from ddpm.data import to_images
from ddpm.unet import AttnBlock, ResBlock, timestep_embedding


@pytest.fixture(scope="module")
def diffusion():
    return GaussianDiffusion()


class PerfectModel(nn.Module):
    """Returns the exact noise when the data set holds a single known image."""

    num_classes = 9

    def __init__(self, x0, diffusion):
        super().__init__()
        self.x0, self.alpha_bar = x0, diffusion.alpha_bar

    def forward(self, x, t, y):
        ab = self.alpha_bar[t].view(-1, 1, 1, 1)
        return (x - ab.sqrt() * self.x0) / (1 - ab).sqrt()


class LabelModel(nn.Module):
    """Outputs its label, to observe what the diffusion code passes to the network."""

    num_classes = 9

    def forward(self, x, t, y):
        return y.view(-1, 1, 1, 1).float().expand_as(x)


def test_timestep_embedding_at_zero():
    emb = timestep_embedding(torch.tensor([0, 1]), 64)
    assert emb.shape == (2, 64)
    assert torch.equal(emb[0], torch.cat([torch.ones(32), torch.zeros(32)]))


def test_blocks_keep_spatial_size():
    x = torch.randn(2, 64, 16, 16)
    assert ResBlock(64, 128, 256, 0.1)(x, torch.randn(2, 256)).shape == (2, 128, 16, 16)
    assert AttnBlock(64)(x).shape == x.shape


def test_unet_predicts_zero_noise_before_training():
    model = UNet()
    x = torch.randn(2, 3, 32, 32)
    out = model(x, torch.tensor([0, 999]), torch.tensor([3, 9]))
    assert out.shape == x.shape
    assert out.abs().max() == 0


def test_unet_rejects_sizes_that_do_not_halve_cleanly():
    with pytest.raises(ValueError, match="multiple of 8"):
        UNet(image_size=28)


def test_alpha_bar_matches_ho_et_al(diffusion):
    assert diffusion.alpha_bar[0].item() == pytest.approx(0.9999, abs=1e-6)
    assert diffusion.alpha_bar[499].item() == pytest.approx(0.0786, abs=1e-4)
    assert diffusion.alpha_bar[-1].item() == pytest.approx(4.04e-5, abs=1e-6)


def test_predict_x0_inverts_q_sample(diffusion):
    x0, noise = torch.randn(3, 3, 8, 8), torch.randn(3, 3, 8, 8)
    t = torch.tensor([0, 200, 500])
    x_t = diffusion.q_sample(x0, t, noise)
    torch.testing.assert_close(diffusion.predict_x0(x_t, t, noise), x0, atol=1e-4, rtol=0)


@pytest.mark.parametrize("sampler", ["sample_ddpm", "sample_ddim"])
def test_samplers_recover_the_image_with_a_perfect_model(diffusion, sampler):
    x0 = torch.rand(1, 3, 8, 8) * 2 - 1
    model = PerfectModel(x0, diffusion)
    out = getattr(diffusion, sampler)(model, x0.shape, torch.tensor([0]))
    assert (out - x0).abs().max() < 0.06


def test_loss_is_one_for_a_model_that_predicts_zero(diffusion):
    loss = diffusion.training_loss(UNet(), torch.zeros(32, 3, 32, 32), torch.zeros(32).long())
    assert loss.item() == pytest.approx(1.0, abs=0.03)


def test_guidance_formula():
    x, t, y = torch.zeros(1, 3, 4, 4), torch.tensor([5]), torch.tensor([2])
    guided = GaussianDiffusion._guided_eps(LabelModel(), x, t, y, 3.0)
    assert guided.unique().item() == (1 + 3) * 2 - 3 * 9
    assert GaussianDiffusion._guided_eps(LabelModel(), x, t, y, 0.0).unique().item() == 2


def test_ema_update_and_restore():
    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)
    ema = EMA(model, decay=0.9)
    nn.init.ones_(model.weight)
    ema.update(model)
    with ema.average_weights(model):
        assert model.weight.item() == pytest.approx(0.1)
    assert model.weight.item() == 1


def test_to_images_crops_and_rescales():
    images = to_images(torch.full((1, 3, 32, 32), -1.5))
    assert images.shape == (1, 3, 28, 28)
    assert images.unique().item() == 0
