# Class-conditional DDPM for histopathology images

A PyTorch diffusion model that generates 28×28 colon tissue images for the nine classes of
PathMNIST. A U-Net with 9M parameters, trained for 4 h 13 on one Kaggle T4 GPU, reaches an
**FID of 14.77**.

![Generated tissue, one row per class, after 45 and 75 epochs](assets/samples.png)

*Generated images, eight per class (EMA weights, 50 DDIM steps, guidance 3).*

## Results

| Guidance `w` | FID ↓ |
|---|---|
| 0 (class label only) | 24.58 |
| **1** | **14.77** |

- Classifier-free guidance lowers the FID by 40%.
- The training loss is almost flat from epoch 42 (0.0233) to epoch 75 (0.0227), yet the images
  keep improving, as the figure shows. The loss alone is a poor stopping criterion here.

**Protocol.** 10,000 random training images against 10,000 generated images with the same labels,
both at 28×28; 50 deterministic DDIM steps; Inception features from `pytorch-fid`. FID depends on
all of these choices, so compare it only with scores measured the same way. Raw values are in
[`results/fid.csv`](results/fid.csv).

## Method

- **Forward process and loss.** Linear schedule with 1000 noise levels. The network predicts the
  noise and is trained with the simplified loss of [Ho et al. (2020)](https://arxiv.org/abs/2006.11239).
- **Network.** U-Net with residual blocks, group normalisation, and self-attention at 16×16 and at
  the bottleneck. The noise level and the class are embedded, summed, and added in every block.
- **Guidance.** Labels are dropped 10% of the time, so one network provides both the conditional
  and the unconditional prediction ([Ho & Salimans, 2022](https://arxiv.org/abs/2207.12598)).
- **Sampling.** Ancestral DDPM (1000 steps) or [DDIM](https://arxiv.org/abs/2010.02502) (50 steps),
  with an exponential moving average of the weights.
- **Data.** Images are padded from 28×28 to 32×32 by reflection, flipped at random, and cropped
  back after sampling.

## Usage

```bash
pip install -r requirements.txt

# train (75 epochs); PathMNIST is downloaded on first use
python train.py --config configs/pathmnist28.yaml

# generate 16 images of one class, saved to outputs/samples.png
python sample.py --checkpoint outputs/latest.pt --tissue tumor -n 16

# compute the FID for two guidance values
python evaluate.py --checkpoint outputs/latest.pt --guidance 0 1

# run the tests (pip install pytest)
pytest
```

Training needs a GPU; sampling also works on a CPU. Trained weights are not included.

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
