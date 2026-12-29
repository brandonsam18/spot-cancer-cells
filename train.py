"""Train a cancer / no-cancer classifier on PatchCamelyon with transfer learning.

Usage:
    python train.py --trial      # quick check on part of the validation set
    python train.py --download   # full training (first run downloads 6.4 GB)
    python train.py              # full training, data already downloaded
    python train.py --center     # same, but the model gives the center extra weight
    python train.py --stain      # same, but with stronger color variation

A trial only shows that the code works. Its patches for training and checking can
come from the same slides, so its scores say nothing reliable about the model.
"""

import argparse
import json
import os
import time
from pathlib import Path

import certifi

# Some Python installs on macOS can't find certificates for the weights download.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from preview_data import ROOT, TRAIN_IMAGES, TRAIN_LABELS, download
from preview_data import IMAGES as VALID_IMAGES
from preview_data import LABELS as VALID_LABELS

BLOCK = 32  # patches are stored in blocks of 32, so read whole blocks
BLOCKS_PER_GROUP = 64  # blocks held in memory and mixed together
TRIAL_TRAIN_BLOCKS = 128  # 4,096 patches
TRIAL_CHECK_BLOCKS = 32  # 1,024 patches

# Color statistics of the images the pretrained model learned from.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# How much red, green and blue light each dye absorbs (Ruifrok and Johnston, 2001):
# hematoxylin (purple), eosin (pink), and a third direction for everything else.
STAINS = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
UNMIX = torch.linalg.inv(STAINS)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CenterAndAveragePool(nn.Module):
    """Summarize a feature grid as its center cell plus the average of all cells.

    A 96x96 patch becomes a 3x3 grid, whose center cell lines up with the 32x32
    square that sets the label. Plain averaging gives that cell no extra weight.
    """

    def forward(self, features):
        height, width = features.shape[2:]
        center = features[:, :, height // 2, width // 2]
        return torch.cat([center, features.mean(dim=(2, 3))], dim=1)


def build_model(pretrained=True, center=False):
    """ResNet-18 with its last layer replaced by a single cancer score."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    inputs = model.fc.in_features
    if center:
        model.avgpool = CenterAndAveragePool()
        inputs *= 2
    model.fc = nn.Linear(inputs, 1)
    return model


def load_model(path):
    """Load a model saved by this script, ready to make predictions."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(pretrained=False, center=saved.get("center", False))
    model.load_state_dict(saved["model"])
    return model.eval()


class Patches:
    """Chosen blocks of one PatchCamelyon split, served in batches."""

    def __init__(self, images_path, labels_path, blocks=None):
        self.images = h5py.File(images_path)["x"]
        with h5py.File(labels_path) as file:
            self.labels = file["y"][:].reshape(-1)
        if len(self.images) != len(self.labels):
            raise SystemExit("The image and label files don't match.")
        if blocks is None:
            blocks = np.arange(-(-len(self.labels) // BLOCK))
        self.blocks = np.asarray(blocks)

    def __len__(self):
        starts = self.blocks * BLOCK
        return int(np.minimum(BLOCK, len(self.labels) - starts).sum())

    def batches(self, batch_size, rng=None):
        """Yield (images, labels). Pass rng to shuffle."""
        blocks = self.blocks if rng is None else rng.permutation(self.blocks)
        for first in range(0, len(blocks), BLOCKS_PER_GROUP):
            starts = blocks[first : first + BLOCKS_PER_GROUP] * BLOCK
            images = np.concatenate([self.images[s : s + BLOCK] for s in starts])
            labels = np.concatenate([self.labels[s : s + BLOCK] for s in starts])
            order = np.arange(len(labels)) if rng is None else rng.permutation(len(labels))
            for start in range(0, len(order), batch_size):
                pick = order[start : start + batch_size]
                yield torch.from_numpy(images[pick]), torch.from_numpy(labels[pick])


def vary_stain(x):
    """Randomly change each patch's dye strengths, brightness and contrast.

    Labs stain slides differently. Changing the dyes themselves, rather than red,
    green and blue, gives colors that a real slide could have.
    """
    n, device = len(x), x.device

    def between(low, high, *shape):
        return low + (high - low) * torch.rand(n, *shape, device=device)

    absorbed = -torch.log(x.clamp_min(1 / 255))
    dyes = torch.einsum("nchw,cd->ndhw", absorbed, UNMIX.to(device))
    dyes = dyes * between(0.65, 1.35, 3, 1, 1) + between(-0.04, 0.04, 3, 1, 1)
    x = torch.exp(-torch.einsum("ndhw,dc->nchw", dyes, STAINS.to(device)))
    middle = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - middle) * between(0.8, 1.2, 1, 1, 1) + middle * between(0.85, 1.15, 1, 1, 1)
    return x.clamp(0, 1)


def prepare(images, device, augment=False, stain=False):
    """Turn raw patches into model input, optionally with random variations."""
    x = images.to(device).permute(0, 3, 1, 2).float() / 255
    if augment:
        n = len(x)

        def coin():
            return torch.rand(n, 1, 1, 1, device=device) < 0.5

        # Tissue has no "right way up": flips and turns keep the label the same,
        # and keep the center square in the center.
        x = torch.where(coin(), x.flip(3), x)
        x = torch.where(coin(), x.flip(2), x)
        x = torch.where(coin(), x.transpose(2, 3), x)
        # Slides differ in staining, so vary the strength and tint of colors.
        if stain:
            x = vary_stain(x)
        else:
            gain = 1 + 0.2 * (torch.rand(n, 3, 1, 1, device=device) - 0.5)
            shift = 0.1 * (torch.rand(n, 3, 1, 1, device=device) - 0.5)
            x = (x * gain + shift).clamp(0, 1)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def evaluate(model, data, batch_size, device):
    model.eval()
    scores, labels = [], []
    with torch.inference_mode():
        for images, batch_labels in data.batches(batch_size):
            scores.append(model(prepare(images, device)).squeeze(1).float().cpu())
            labels.append(batch_labels)
    scores = torch.cat(scores)
    labels = torch.cat(labels).float()
    called_cancer = scores > 0
    is_cancer = labels == 1
    return {
        "loss": nn.functional.binary_cross_entropy_with_logits(scores, labels).item(),
        "accuracy": (called_cancer == is_cancer).float().mean().item(),
        "auc": float(roc_auc_score(labels.numpy(), scores.numpy())),
        "cancer_patches": int(is_cancer.sum()),
        "missed_cancers": int((is_cancer & ~called_cancer).sum()),
        "healthy_patches": int((~is_cancer).sum()),
        "false_alarms": int((~is_cancer & called_cancer).sum()),
    }


def load_data(args):
    if args.trial:
        images = download(VALID_IMAGES, args.data_dir)
        labels = download(VALID_LABELS, args.data_dir)
        with h5py.File(labels) as file:
            count = len(file["y"]) // BLOCK
        needed = TRIAL_TRAIN_BLOCKS + TRIAL_CHECK_BLOCKS
        blocks = np.random.default_rng(args.seed).permutation(count)[:needed]
        return (
            Patches(images, labels, blocks[:TRIAL_TRAIN_BLOCKS]),
            Patches(images, labels, np.sort(blocks[TRIAL_TRAIN_BLOCKS:])),
        )

    names = (TRAIN_LABELS, TRAIN_IMAGES, VALID_LABELS, VALID_IMAGES)
    missing = [name for name in names if not (args.data_dir / name).exists()]
    if missing and not args.download:
        raise SystemExit(
            "Missing data: " + ", ".join(missing) + "\n"
            "Add --download to fetch it (the training images are 6.4 GB)."
        )
    paths = {name: download(name, args.data_dir) for name in names}
    return (
        Patches(paths[TRAIN_IMAGES], paths[TRAIN_LABELS]),
        Patches(paths[VALID_IMAGES], paths[VALID_LABELS]),
    )


def main():
    parser = argparse.ArgumentParser(description="Train a tissue patch classifier.")
    parser.add_argument("--trial", action="store_true", help="quick run on a small sample")
    parser.add_argument("--download", action="store_true", help="fetch missing data")
    parser.add_argument(
        "--center", action="store_true", help="give the center of each patch extra weight"
    )
    parser.add_argument(
        "--stain", action="store_true", help="vary colors more strongly in training"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--epochs", type=int, default=3, help="passes over the data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("--epochs must be at least 1 and --batch-size at least 2")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device()
    train_data, check_data = load_data(args)
    print(f"Device: {device}")
    print(f"Training on {len(train_data):,} patches, checking on {len(check_data):,}")

    model = build_model(center=args.center).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    # Batches are cut per group, so count them the same way batches() does.
    group = BLOCK * BLOCKS_PER_GROUP
    full, rest = divmod(len(train_data), group)
    steps = full * -(-group // args.batch_size) + -(-rest // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=steps * args.epochs
    )

    run = "trial" if args.trial else "resnet18"
    if args.center:
        run += "_center"
    if args.stain:
        run += "_stain"
    model_path = ROOT / "models" / f"{run}.pt"
    history_path = ROOT / "outputs" / f"{run}_history.json"
    model_path.parent.mkdir(exist_ok=True)
    history_path.parent.mkdir(exist_ok=True)

    history = []
    best_auc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        total_loss = seen = 0
        for step, (images, labels) in enumerate(
            train_data.batches(args.batch_size, rng), start=1
        ):
            optimizer.zero_grad()
            x = prepare(images, device, augment=True, stain=args.stain)
            scores = model(x).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                scores, labels.to(device).float()
            )
            loss.backward()
            optimizer.step()
            scheduler.step()
            # .item() waits for the GPU, which also keeps the timing honest.
            total_loss += loss.item() * len(labels)
            seen += len(labels)
            if step % 200 == 0:
                rate = seen / (time.perf_counter() - started)
                print(f"  {seen:,}/{len(train_data):,} ({rate:,.0f} patches/s)", flush=True)
        seconds = time.perf_counter() - started

        result = {
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "train_seconds": seconds,
            "patches_per_second": seen / seconds,
            **evaluate(model, check_data, args.batch_size, device),
        }
        history.append(result)
        history_path.write_text(json.dumps(history, indent=2) + "\n")
        print(
            f"Epoch {epoch}: train loss {result['train_loss']:.3f}, "
            f"check loss {result['loss']:.3f}, accuracy {result['accuracy']:.1%}, "
            f"AUC {result['auc']:.3f}, "
            f"missed {result['missed_cancers']}/{result['cancer_patches']} cancers, "
            f"{result['false_alarms']}/{result['healthy_patches']} false alarms, "
            f"{result['patches_per_second']:,.0f} patches/s",
            flush=True,
        )
        if result["auc"] > best_auc:
            best_auc = result["auc"]
            torch.save(
                {"model": model.state_dict(), "center": args.center, "result": result},
                model_path,
            )

    print(f"Saved the best model to {model_path}")
    if args.trial:
        print("This was a trial: the scores only show that the code works.")


if __name__ == "__main__":
    main()
