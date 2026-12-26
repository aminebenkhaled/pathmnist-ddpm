# Generating synthetic histopathology images with diffusion

Medical images are hard to share: privacy rules keep most of them inside hospitals. A generative
model offers a possible way around this, by learning what tissue looks like and then drawing new
images that belong to no patient.

This project builds such a model from its basic parts in PyTorch. Starting from pure noise, it
draws colon tissue of a chosen type, among nine: tumor, normal mucosa, lymphocytes, and so on.

![Generated tissue, one row per class, after 45 and 75 epochs](assets/samples.png)

*Every image above is generated. Each row is one tissue type.*

## The idea

Destroying an image is easy: add a little noise, a thousand times. The model learns the way back.

```mermaid
flowchart LR
    A[Real image] -->|add noise, level t| B[Noisy image]
    B --> C[U-Net]
    D[Level t and tissue type] --> C
    C --> E[Predicted noise]
    E -->|compare with the noise added| F[Loss]
```

Any noise level can be reached in one step, which makes training a simple regression:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon
\qquad
L = \mathbb{E}\,\lVert \varepsilon - \varepsilon_\theta(x_t, t, y) \rVert^2$$

To create an image, the network starts from random noise and removes a bit of it at each step,
while being told which tissue to draw.

## What the experiments show

**1. Exaggerating the class makes the images more realistic.** The network predicts the noise twice,
with and without the tissue label, and the difference is amplified by a factor `w`
(classifier-free guidance). This cuts the FID, a distance between real and generated images, by 40%.

| Guidance `w` | FID ↓ |
|---|---|
| 0 | 24.58 |
| **1** | **14.77** |

**2. The loss does not tell when to stop.** Between epochs 42 and 75 it only moves from 0.0233 to
0.0227. Over almost the same period, glands, muscle fibres and tumor structures become much
sharper, as the figure shows. Stopping on the loss plateau would have given a far worse model.

**3. The evaluation has to respect the class mix.** PathMNIST has 7,886 images of normal mucosa but
12,885 of tumor. Generating as many images of each type would compare two different mixtures, so
the generated set reuses the labels of the real one.

<details>
<summary>Evaluation protocol</summary>

10,000 random training images against 10,000 generated images with the same labels, both at 28×28;
50 deterministic DDIM steps; averaged (EMA) weights; Inception features from `pytorch-fid`. FID
depends on all of these choices, so compare it only with scores measured the same way. The figure
at the top uses `w = 3`, which gives sharper but less varied images. Raw values are in
[`results/fid.csv`](results/fid.csv).

</details>

## Under the hood

- **Network.** A U-Net with residual blocks and self-attention. The noise level and the tissue type
  are turned into vectors and injected in every block.
- **One network, two predictions.** During training the label is hidden 10% of the time, so the same
  network learns to work with and without it. This is what makes guidance possible.
- **Two samplers.** DDPM follows the 1000 steps with some randomness. DDIM takes 50 larger,
  deterministic steps, for 20 times fewer network calls.
- **Tested on a case with a known answer.** If the data set held a single image, the perfect noise
  predictor would have an exact formula. The tests plug it in and check that both samplers
  recover that image.

## Usage

```bash
pip install -r requirements.txt

# train; PathMNIST is downloaded on first use
python train.py --config configs/pathmnist28.yaml

# generate 16 images of one class, saved to outputs/samples.png
python sample.py --checkpoint outputs/latest.pt --tissue tumor -n 16

# compute the FID for two guidance values
python evaluate.py --checkpoint outputs/latest.pt --guidance 0 1

# run the tests (pip install pytest)
pytest
```

One GPU is enough to train; sampling also works on a CPU. Trained weights are not included.

```
train.py, sample.py, evaluate.py    command-line entry points
ddpm/unet.py                        noise-prediction network
ddpm/diffusion.py                   schedules, loss, DDPM and DDIM samplers
ddpm/ema.py                         moving average of the weights
ddpm/data.py                        PathMNIST loading and image conversion
ddpm/checkpoint.py                  building and loading models
ddpm/fid.py                         FID between two folders
configs/                            settings of the published run
tests/                              shapes, closed-form identities, sampler checks
results/                            measured scores
team/                               earlier team results at 128×128
```

## Limitations

- One training run with one seed, and only two guidance values evaluated.
- The FID reference is the training set. A low FID does not rule out memorisation, and no
  nearest-neighbour check has been done.
- Inception features were learned on natural photographs, so FID is only a relative guide here.
- No pathologist has reviewed the images. They must not be used for any clinical purpose.

## Earlier team work at 128×128

This project grew out of AMIG, a semester-long team project at CentraleSupélec (2026) on synthetic
histopathology images, by Mohamed Amine Ben Khaled, Matthieu Costa, Antoine De Parcevaux, Adrien
Nauche, Mohamed Rahali and Valentin Faudemer. The team trained a diffusion model on PathMNIST at
128×128 on the school's DGX server:

![Team model at 128×128 after 5, 15, 30 and 50 epochs](team/overview.jpg)

These images come from a **separate model**: the FID above does not apply to them. All grids, every
five epochs, are in [`team/`](team).

## Credits

The code started from the team's CIFAR-10 implementation. It was adapted to PathMNIST and
refactored with the help of an AI assistant (Claude). Data: [MedMNIST v2](https://medmnist.com)
(Yang et al., 2023).

## References

- Ho, Jain & Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020
- Song, Meng & Ermon, [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), 2020
- Ho & Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598), 2022
