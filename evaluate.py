"""Compute the FID for one or several guidance scales and numbers of DDIM steps.

    python evaluate.py --checkpoint outputs/latest.pt --guidance 0 1
    python evaluate.py --checkpoint outputs/latest.pt --guidance 1 --steps 10 20 50 100

Protocol: N training images drawn at random (seed 0) against N generated images with the same
labels, both at 28x28. PathMNIST is not balanced, so sharing the labels keeps the class mix equal.
"""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image
from tqdm import tqdm

from ddpm.checkpoint import load_for_sampling
from ddpm.data import load_dataset, to_images
from ddpm.fid import compute_fid


def write_real_images(folder: Path, data_dir: str, num_images: int) -> torch.Tensor:
    """Save random training images, and return their labels."""
    dataset = load_dataset(data_dir)
    indices = np.random.default_rng(0).choice(len(dataset), num_images, replace=False)
    folder.mkdir()
    for i, index in enumerate(indices):
        Image.fromarray(dataset.imgs[index]).save(folder / f"{i:06d}.png")
    return torch.as_tensor(dataset.labels[indices, 0].astype("int64"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.0])
    parser.add_argument("--steps", type=int, nargs="+", default=[50])
    parser.add_argument("--num-images", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output", type=Path, default=Path("outputs/fid.csv"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dims", type=int, default=2048, help="Inception features; 2048 = FID")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, diffusion, config = load_for_sampling(args.checkpoint, device)
    size = config["data"]["image_size"]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp, args.output.open("w", newline="") as f:
        real_dir = Path(tmp, "real")
        labels = write_real_images(real_dir, args.data_dir, args.num_images)
        table = csv.writer(f)
        table.writerow(["guidance", "ddim_steps", "num_images", "fid"])

        for guidance in args.guidance:
            for steps in args.steps:
                torch.manual_seed(args.seed)
                fake_dir = Path(tmp, f"w{guidance}_s{steps}")
                fake_dir.mkdir()
                count = 0
                for y in tqdm(labels.split(args.batch_size), desc=f"w={guidance}, {steps} steps"):
                    samples = diffusion.sample_ddim(
                        model,
                        (len(y), 3, size, size),
                        y.to(device),
                        num_steps=steps,
                        guidance=guidance,
                    )
                    for image in to_images(samples):
                        save_image(image, fake_dir / f"{count:06d}.png")
                        count += 1
                fid = compute_fid(real_dir, fake_dir, str(device), args.dims)
                print(f"guidance {guidance}  steps {steps}  FID {fid:.2f}")
                table.writerow([guidance, steps, args.num_images, f"{fid:.4f}"])
                f.flush()


if __name__ == "__main__":
    main()
