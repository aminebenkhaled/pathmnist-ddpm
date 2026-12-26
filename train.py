"""Train the class-conditional DDPM.

python train.py --config configs/pathmnist28.yaml
python train.py --config configs/pathmnist28.yaml --resume outputs/latest.pt
"""

import argparse
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision.utils import save_image

from ddpm import EMA, GaussianDiffusion, UNet
from ddpm.checkpoint import build_diffusion, build_model
from ddpm.data import make_train_loader, to_images

log = logging.getLogger("train")
PREVIEW_PER_CLASS = 8


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def save_preview(
    path: Path, model: UNet, ema: EMA, diffusion: GaussianDiffusion, config: dict
) -> None:
    """Save a grid with one row per class, generated with the averaged weights."""
    y = torch.arange(model.num_classes, device=diffusion.device)
    y = y.repeat_interleave(PREVIEW_PER_CLASS)
    size = config["data"]["image_size"]
    model.eval()
    with ema.average_weights(model):
        samples = diffusion.sample_ddim(
            model,
            (len(y), 3, size, size),
            y,
            num_steps=config["preview"]["ddim_steps"],
            guidance=config["preview"]["guidance"],
        )
    save_image(to_images(samples), path, nrow=PREVIEW_PER_CLASS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/pathmnist28.yaml"))
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    config = yaml.safe_load(args.config.read_text())
    settings = config["training"]
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = settings["use_amp"] and device.type == "cuda"
    output_dir = Path(settings["output_dir"])
    (output_dir / "previews").mkdir(parents=True, exist_ok=True)

    loader = make_train_loader(
        config["data"]["data_dir"], settings["batch_size"], config["data"]["num_workers"]
    )
    model = build_model(config, device)
    ema = EMA(model, settings["ema_decay"])
    diffusion = build_diffusion(config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epochs_done = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        epochs_done = checkpoint["epochs_done"]

    num_params = sum(p.numel() for p in model.parameters())
    log.info("%d images, %d steps per epoch", len(loader.dataset), len(loader))
    log.info("%.1fM parameters on %s, %d epochs done", num_params / 1e6, device, epochs_done)

    start = time.monotonic()
    for epoch in range(epochs_done + 1, settings["num_epochs"] + 1):
        epoch_start = time.monotonic()
        total_loss = 0.0
        model.train()
        for step, (x, y) in enumerate(loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = diffusion.training_loss(model, x, y, settings["label_dropout"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            total_loss += loss.item()
            if step % settings["log_every_steps"] == 0:
                log.info("epoch %d  step %d/%d  loss %.4f", epoch, step, len(loader), loss.item())

        mean_loss = total_loss / len(loader)
        now = time.monotonic()
        log.info("epoch %d  mean loss %.4f  %.2f h", epoch, mean_loss, (now - start) / 3600)

        loss_file = output_dir / "loss.csv"
        if not loss_file.exists():
            loss_file.write_text("epoch,loss\n")
        with loss_file.open("a") as f:
            f.write(f"{epoch},{mean_loss:.5f}\n")

        next_epoch_end = now - start + 1.2 * (now - epoch_start)
        out_of_time = next_epoch_end > settings["max_hours"] * 3600
        last = epoch == settings["num_epochs"] or out_of_time
        if epoch % settings["save_every_epochs"] == 0 or last:
            state = {
                "epochs_done": epoch,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": config,
            }
            torch.save(state, output_dir / "latest.pt")
            preview = output_dir / "previews" / f"epoch_{epoch:04d}.png"
            save_preview(preview, model, ema, diffusion, config)
        if last:
            log.info("done after %d epochs", epoch)
            break


if __name__ == "__main__":
    main()
