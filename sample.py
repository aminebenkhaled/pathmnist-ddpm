"""Generate a grid of images from a trained checkpoint.

python sample.py --checkpoint outputs/latest.pt                     # one row per class
python sample.py --checkpoint outputs/latest.pt --tissue tumor -n 16
python sample.py --checkpoint outputs/latest.pt --sampler ddpm      # 1000 steps, slower
"""

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from ddpm.checkpoint import load_for_sampling
from ddpm.data import CLASSES, to_images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/samples.png"))
    parser.add_argument("--tissue", choices=CLASSES, help="default: every class")
    parser.add_argument("-n", "--num-images", type=int, default=8, help="images per class")
    parser.add_argument("--guidance", type=float, default=1.0, help="0 = no extra guidance")
    parser.add_argument("--sampler", choices=("ddim", "ddpm"), default="ddim")
    parser.add_argument("--steps", type=int, default=50, help="DDIM steps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, diffusion, config = load_for_sampling(args.checkpoint, device)

    labels = [CLASSES.index(args.tissue)] if args.tissue else list(range(len(CLASSES)))
    y = torch.tensor(labels, device=device).repeat_interleave(args.num_images)
    size = config["data"]["image_size"]
    shape = (len(y), 3, size, size)
    if args.sampler == "ddim":
        samples = diffusion.sample_ddim(
            model, shape, y, num_steps=args.steps, guidance=args.guidance, progress=True
        )
    else:
        samples = diffusion.sample_ddpm(model, shape, y, guidance=args.guidance, progress=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(to_images(samples), args.output, nrow=8)
    print(f"{len(y)} images saved to {args.output}")


if __name__ == "__main__":
    main()
