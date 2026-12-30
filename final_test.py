"""Score the chosen model once on the held-out test set.

Usage:
    python final_test.py                # downloads 0.8 GB the first time
    python final_test.py --validation   # check this script on the validation set

The model and cutoff below were chosen on the validation set, before any test
score was seen. Changing them because of a test score would make it unfair.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score

from preview_data import IMAGES, LABELS, ROOT, TEST_IMAGES, TEST_LABELS, download
from train import Patches, load_model, pick_device, prepare

MODEL = ROOT / "models" / "resnet18_stain.pt"
CUTOFF = 0.10  # call it cancer above this score
STANDARD_CUTOFF = 0.50  # reported for comparison only


def score_all(model, data, device):
    scores = []
    with torch.inference_mode():
        for images, _ in data.batches(256):
            scores.append(model(prepare(images, device)).squeeze(1).float().cpu())
    return torch.cat(scores)


def at_cutoff(scores, is_cancer, cutoff):
    # Scores are before the sigmoid, so convert the cutoff to match.
    called = scores > math.log(cutoff / (1 - cutoff))
    missed = int((is_cancer & ~called).sum())
    false_alarms = int((~is_cancer & called).sum())
    return {
        "cutoff": cutoff,
        "accuracy": (called == is_cancer).float().mean().item(),
        "missed_cancers": missed,
        "missed_rate": missed / int(is_cancer.sum()),
        "false_alarms": false_alarms,
        "false_alarm_rate": false_alarms / int((~is_cancer).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Final test of the chosen model.")
    parser.add_argument("--validation", action="store_true", help="check this script")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    if not MODEL.exists():
        raise SystemExit(f"No model at {MODEL}. Train it with: python train.py --stain")

    names = (LABELS, IMAGES) if args.validation else (TEST_LABELS, TEST_IMAGES)
    labels_path, images_path = (download(name, args.data_dir) for name in names)
    data = Patches(images_path, labels_path)
    is_cancer = torch.from_numpy(data.labels) == 1
    device = pick_device()
    scores = score_all(load_model(MODEL).to(device), data, device)

    result = {
        "split": "validation" if args.validation else "test",
        "model": MODEL.name,
        "patches": len(is_cancer),
        "cancer_patches": int(is_cancer.sum()),
        "auc": float(roc_auc_score(is_cancer.numpy(), scores.numpy())),
        "chosen_cutoff": at_cutoff(scores, is_cancer, CUTOFF),
        "standard_cutoff": at_cutoff(scores, is_cancer, STANDARD_CUTOFF),
    }
    output = ROOT / "outputs" / f"final_{result['split']}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")

    print(f"{result['split'].title()} set: {result['patches']:,} patches")
    print(f"AUC: {result['auc']:.4f}")
    for name in ("chosen_cutoff", "standard_cutoff"):
        r = result[name]
        print(
            f"Cutoff {r['cutoff']:.0%}: accuracy {r['accuracy']:.1%}, "
            f"missed {r['missed_cancers']:,} cancers ({r['missed_rate']:.1%}), "
            f"{r['false_alarms']:,} false alarms ({r['false_alarm_rate']:.1%})"
        )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
