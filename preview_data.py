"""Download the PatchCamelyon validation set and save a picture of example patches.

Usage:
    python preview_data.py              # 8 cancer and 8 no-cancer patches
    python preview_data.py --seed 1     # a different random pick

The first run downloads about 0.8 GB into data/. Later runs reuse it.
"""

import argparse
import gzip
import hashlib
import shutil
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import requests
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
BASE_URL = "https://zenodo.org/records/2546921/files"

IMAGES = "camelyonpatch_level_2_split_valid_x.h5"
LABELS = "camelyonpatch_level_2_split_valid_y.h5"
TRAIN_IMAGES = "camelyonpatch_level_2_split_train_x.h5"
TRAIN_LABELS = "camelyonpatch_level_2_split_train_y.h5"
TEST_IMAGES = "camelyonpatch_level_2_split_test_x.h5"
TEST_LABELS = "camelyonpatch_level_2_split_test_y.h5"

# MD5 of each .gz file, as listed by Zenodo. The PatchCamelyon GitHub page lists
# the validation and test checksums the other way round.
CHECKSUMS = {
    IMAGES: "d5b63470df7cfa627aeec8b9dc0c066e",
    LABELS: "2b85f58b927af9964a4c15b8f7e8f179",
    TRAIN_IMAGES: "1571f514728f59376b705fc836ff4b63",
    TRAIN_LABELS: "35c2d7259d906cfc8143347bb8e05be7",
    TEST_IMAGES: "d8c2d60d490dbd479f8199bdfa0cf6ec",
    TEST_LABELS: "60a7035772fbdb7f34eb86d4420cf66a",
}

MAX_FAILURES = 8  # tries in a row without progress before giving up
RETRY_SECONDS = 2  # doubles after each failed try, up to a minute

PATCH_SIZE = 96
CENTER_SIZE = 32  # only tumor inside this central square makes a patch "cancer"


def fetch(url, archive, label):
    """Download url to archive, continuing from whatever is already there.

    If the connection drops, reconnect and carry on. Give up only after
    MAX_FAILURES tries in a row that bring in nothing new.
    """
    failures = 0
    last_percent = -1
    while True:
        done = archive.stat().st_size if archive.exists() else 0
        before = done
        try:
            headers = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(url, headers=headers, stream=True, timeout=60) as response:
                if done and response.status_code == 416:
                    return  # nothing left to fetch
                response.raise_for_status()
                if done and response.status_code != 206:
                    done = 0  # the server ignored the resume request
                total = done + int(response.headers.get("Content-Length", 0))
                with open(archive, "ab" if done else "wb") as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        file.write(chunk)
                        done += len(chunk)
                        percent = 100 * done // total if total else 0
                        if percent != last_percent:
                            print(f"\rDownloading {label}: {percent}%", end="", flush=True)
                            last_percent = percent
            if done >= total:
                print()
                return
            problem = "connection closed early"
        except requests.RequestException as error:
            response = error.response
            if response is not None and response.status_code < 500:
                if response.status_code != 429:  # 429 means "slow down"
                    raise
            problem = type(error).__name__

        size = archive.stat().st_size if archive.exists() else 0
        failures = 0 if size > before else failures + 1
        if failures >= MAX_FAILURES:
            raise SystemExit(
                f"\nDownload stopped ({problem}). Run again to continue from "
                f"{size / 1e9:.2f} GB."
            )
        wait = min(60, RETRY_SECONDS * 2**failures)
        print(f"\n{problem} at {size / 1e9:.2f} GB, resuming in {wait:g} s", flush=True)
        time.sleep(wait)


def download(name, data_dir):
    """Download, verify and unpack one file, unless it is already there."""
    target = data_dir / name
    if target.exists():
        print(f"Already have {name}")
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f"{name}.gz.part"
    unpacked = data_dir / f"{name}.part"
    # The partial download is kept on failure, so running again continues it.
    fetch(f"{BASE_URL}/{name}.gz?download=1", archive, name)

    with open(archive, "rb") as file:
        checksum = hashlib.file_digest(file, "md5").hexdigest()
    if checksum != CHECKSUMS[name]:
        archive.unlink()
        raise SystemExit(f"{name} was damaged during download. Please run again.")

    print(f"Unpacking {name}")
    try:
        with gzip.open(archive, "rb") as source, open(unpacked, "wb") as destination:
            shutil.copyfileobj(source, destination, 1024 * 1024)
        # Rename last, so a file with the final name is always complete.
        unpacked.rename(target)
    finally:
        unpacked.unlink(missing_ok=True)
    archive.unlink()
    return target


def pick_examples(labels, per_class, seed):
    """Return random patch numbers: first the cancer ones, then no cancer."""
    rng = np.random.default_rng(seed)
    picks = []
    for value, title in ((1, "cancer"), (0, "no cancer")):
        choices = np.flatnonzero(labels == value)
        if len(choices) < per_class:
            raise SystemExit(f"Only {len(choices)} '{title}' patches are available.")
        picks.append(rng.choice(choices, per_class, replace=False))
    return picks


def save_preview(images, picks, output):
    """Draw cancer patches on top and no-cancer patches below, center marked."""
    columns = 4
    rows_per_class = -(-len(picks[0]) // columns)
    figure, axes = plt.subplots(
        2 * rows_per_class,
        columns,
        figsize=(2.4 * columns, 2.7 * 2 * rows_per_class),
        squeeze=False,
        layout="constrained",
    )
    for axis in axes.flat:
        axis.axis("off")

    start = (PATCH_SIZE - CENTER_SIZE) / 2 - 0.5
    for group, (indices, title) in enumerate(zip(picks, ("Cancer", "No cancer"))):
        for position, index in enumerate(indices):
            row = group * rows_per_class + position // columns
            axis = axes[row, position % columns]
            axis.imshow(images[int(index)])
            axis.set_title(f"{title} (#{index})", fontsize=10)
            axis.add_patch(
                Rectangle(
                    (start, start),
                    CENTER_SIZE,
                    CENTER_SIZE,
                    fill=False,
                    edgecolor="yellow",
                    linewidth=1.5,
                )
            )

    figure.suptitle("PatchCamelyon validation patches (box = area that sets the label)")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main():
    parser = argparse.ArgumentParser(
        description="Download the PatchCamelyon validation set and preview patches."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / "example_patches.png"
    )
    parser.add_argument(
        "--per-class", type=positive_int, default=8, help="patches per label (default 8)"
    )
    parser.add_argument("--seed", type=int, default=0, help="change for other patches")
    args = parser.parse_args()

    # Labels first: they are tiny, so any connection problem shows up quickly.
    labels_path = download(LABELS, args.data_dir)
    images_path = download(IMAGES, args.data_dir)

    with h5py.File(labels_path) as labels_file, h5py.File(images_path) as images_file:
        labels = labels_file["y"][:].reshape(-1)
        images = images_file["x"]
        if images.shape != (len(labels), PATCH_SIZE, PATCH_SIZE, 3):
            raise SystemExit(f"Unexpected image data shape: {images.shape}")

        cancer = int((labels == 1).sum())
        print(f"Patches:   {len(labels):,}")
        print(f"Cancer:    {cancer:,} ({cancer / len(labels):.1%})")
        print(f"No cancer: {len(labels) - cancer:,}")

        picks = pick_examples(labels, args.per_class, args.seed)
        save_preview(images, picks, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
