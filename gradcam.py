"""Show where the model looks, using Grad-CAM heatmaps on validation patches.

Usage:
    python gradcam.py                          # uses models/resnet18.pt
    python gradcam.py --model models/trial.pt  # uses the trial model
    python gradcam.py --seed 1                 # different patches

Red areas pushed the model toward the answer it gave, whether that answer was
"cancer" or "no cancer". Each heatmap is scaled to its own strongest area, so
colors can't be compared between patches.

This uses the HiResCAM form of Grad-CAM, which keeps track of where each feature
mattered instead of averaging that away. For the standard model at layer4 the two
are identical. The --center model needs it, because it treats the center specially.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from preview_data import CENTER_SIZE, IMAGES, LABELS, PATCH_SIZE, ROOT, download, plt
from preview_data import Rectangle, positive_int
from train import BLOCK, Patches, load_model, pick_device, prepare

GROUPS = (
    # title, is it cancer, did the model say cancer
    ("Cancer, caught", True, True),
    ("Cancer, MISSED", True, False),
    ("No cancer, correct", False, False),
    ("No cancer, FALSE ALARM", False, True),
)
EXAMPLES = 4  # per group


def grad_cam(model, layer, x):
    """Return (scores, heatmaps) for a batch. Heatmaps are PATCH_SIZE square, 0 to 1."""
    captured = []
    hook = layer.register_forward_hook(lambda _m, _i, output: captured.append(output))
    try:
        scores = model(x).squeeze(1)
    finally:
        hook.remove()
    features = captured[0]
    # A positive score means "cancer". Flip the sign for patches the model called
    # "no cancer", so every heatmap explains the answer that was given.
    answer = torch.where(scores > 0, scores, -scores)
    gradients = torch.autograd.grad(answer.sum(), features)[0]
    heat = (gradients * features).sum(dim=1, keepdim=True).relu()
    heat = nn.functional.interpolate(
        heat, size=(PATCH_SIZE, PATCH_SIZE), mode="bilinear", align_corners=False
    ).squeeze(1)
    heat = heat / heat.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return scores.detach().cpu(), heat.detach().cpu()


def center_share(heat):
    """Fraction of each heatmap that falls inside the square that sets the label."""
    start = (PATCH_SIZE - CENTER_SIZE) // 2
    inside = heat[:, start : start + CENTER_SIZE, start : start + CENTER_SIZE]
    return inside.sum(dim=(1, 2)) / heat.sum(dim=(1, 2)).clamp_min(1e-8)


def save_figure(images, heat, scores, ids, picks, title, output):
    figure, axes = plt.subplots(
        len(GROUPS), 2 * EXAMPLES, figsize=(16, 9.4), layout="constrained"
    )
    for axis in axes.flat:
        axis.axis("off")
    start = (PATCH_SIZE - CENTER_SIZE) / 2 - 0.5
    for row, ((name, _, _), chosen) in enumerate(zip(GROUPS, picks)):
        if len(chosen) == 0:
            axes[row, 0].set_title(f"{name}: none in this sample", fontsize=10, loc="left")
        for position, i in enumerate(chosen):
            left, right = axes[row, 2 * position], axes[row, 2 * position + 1]
            left.imshow(images[i])
            right.imshow(images[i])
            right.imshow(heat[i], cmap="turbo", alpha=0.45, vmin=0, vmax=1)
            left.set_title(f"{name}\n#{ids[i]}", fontsize=9)
            chance = torch.sigmoid(scores[i]).item()
            right.set_title(f"model's cancer\nscore: {chance:.0%}", fontsize=9)
            for axis in (left, right):
                axis.add_patch(
                    Rectangle(
                        (start, start),
                        CENTER_SIZE,
                        CENTER_SIZE,
                        fill=False,
                        edgecolor="yellow",
                        linewidth=1.2,
                    )
                )
    figure.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Make Grad-CAM heatmaps.")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "resnet18.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "gradcam.png")
    parser.add_argument(
        "--layer",
        choices=("layer3", "layer4"),
        default="layer4",
        help="layer4 (default): standard but coarse, 3x3; layer3: finer, 6x6",
    )
    parser.add_argument(
        "--sample", type=positive_int, default=2048, help="patches to look through"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.model.exists():
        raise SystemExit(f"No model at {args.model}. Train one first with train.py.")

    device = pick_device()
    model = load_model(args.model).to(device)

    images_path = download(IMAGES, args.data_dir)
    labels_path = download(LABELS, args.data_dir)
    rng = np.random.default_rng(args.seed)
    data = Patches(images_path, labels_path)
    blocks = -(-args.sample // BLOCK)
    data.blocks = np.sort(rng.permutation(data.blocks)[:blocks])
    ids = np.concatenate([np.arange(b * BLOCK, (b + 1) * BLOCK) for b in data.blocks])

    images, labels, scores, heat = [], [], [], []
    for batch, batch_labels in data.batches(128):
        batch_scores, batch_heat = grad_cam(
            model, getattr(model, args.layer), prepare(batch, device)
        )
        images.append(batch)
        labels.append(batch_labels)
        scores.append(batch_scores)
        heat.append(batch_heat)
    images, labels = torch.cat(images), torch.cat(labels)
    scores, heat = torch.cat(scores), torch.cat(heat)

    is_cancer = labels == 1
    called_cancer = scores > 0
    share = center_share(heat)
    even = (CENTER_SIZE / PATCH_SIZE) ** 2
    print(f"Looked at {len(labels):,} validation patches")
    print(f"Heat inside the center square (evenly spread would be {even:.0%}):")
    picks = []
    for name, cancer, called in GROUPS:
        members = torch.nonzero((is_cancer == cancer) & (called_cancer == called))
        members = members.squeeze(1).numpy()
        average = f"{share[members].mean():.0%}" if len(members) else "-"
        print(f"  {name:<24}{len(members):>6,} patches   {average:>4}")
        # Random picks, so the picture isn't a hand-picked best case.
        picks.append(rng.permutation(members)[:EXAMPLES])

    title = (
        f"Grad-CAM for {args.model.name} ({args.layer}): red areas pushed the model "
        "toward its answer (box = area that sets the label)"
    )
    save_figure(images, heat, scores, ids, picks, title, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
