# Spot Cancer Cells in Tissue Slides

An image classifier that looks at a small patch of lymph node tissue and
predicts whether it contains cancer, then shows which parts of the image led to
that prediction.

The second half matters as much as the first: in medicine, a model you can't
explain is a model nobody will trust.

## Status

Early days. There are scripts to preview example patches, train a model and make
Grad-CAM heatmaps. They have only been tried on a small sample, so there are no
real results yet.

## Plan

- [ ] Download PatchCamelyon and look through example patches
- [ ] Train a CNN using transfer learning (start from a pretrained model)
- [ ] Measure it on the held-out test set: accuracy, AUC, and missed cancers
- [ ] Add Grad-CAM heatmaps to see where the model is looking
- [ ] Review the heatmaps, including for patches the model gets wrong
- [ ] Write up the results here

## Data

[PatchCamelyon (PCam)](https://github.com/basveeling/pcam) has 327,680 color
patches, each 96 x 96 pixels, taken from scans of lymph node sections.

| Split | Patches |
| --- | --- |
| Training | 262,144 |
| Validation | 32,768 |
| Test | 32,768 |

Each split is balanced 50/50 between cancer and no cancer, and no slide appears
in more than one split.

A patch is labeled as cancer if its **center 32 x 32 pixels** contain at least
one pixel of tumor. Tumor only in the outer area doesn't count, which is worth
remembering when reading the Grad-CAM heatmaps.

The data is not stored in this repository. The compressed download is about
8 GB; put it in `data/`, and trained models in `models/`. Git ignores both.

## Getting started

```bash
git clone https://github.com/brandonsam18/spot-cancer-cells.git
cd spot-cancer-cells
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the validation set (about 0.8 GB, first run only) and save a picture of
example patches to `outputs/example_patches.png`:

```bash
python preview_data.py
```

Add `--seed 1` (or any number) to see different patches.

Try the training script on a small sample (about a minute on an Apple M5):

```bash
python train.py --trial
```

The trial trains and checks on patches from the validation set, which can come
from the same slides. Its scores only show that the code works.

Train on the full training set (downloads 6.4 GB the first time):

```bash
python train.py --download
```

This fine-tunes a ResNet-18 that was pretrained on everyday photos. The best
model is saved in `models/` and the scores after each pass in `outputs/`.

Make Grad-CAM heatmaps for the trained model, saved to `outputs/gradcam.png`:

```bash
python gradcam.py
```

Add `--model models/trial.pt` to use the trial model instead. The picture shows
random validation patches the model got right and wrong. Red areas pushed it
toward its answer, whether that was "cancer" or "no cancer".

The heatmaps are coarse: by default the model only sees a 3 x 3 grid at the layer
used, stretched to fit the patch. `--layer layer3` gives a finer 6 x 6 grid from
an earlier layer. Either way, they hint at where the model looked, not at the
exact outline of a tumor.

## Links

- [PatchCamelyon dataset](https://github.com/basveeling/pcam)
- [Kaggle: Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection)
- [fastai walkthrough](https://towardsdatascience.com/histopathological-cancer-detection-with-deep-neural-networks-3399be879671)

## Credits

- B. S. Veeling, J. Linmans, J. Winkens, T. Cohen, M. Welling.
  [Rotation Equivariant CNNs for Digital Pathology](https://arxiv.org/abs/1806.03962), 2018.
- B. Ehteshami Bejnordi et al.
  [Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer](https://doi.org/10.1001/jama.2017.14585).
  JAMA 318(22), 2199–2210.

## Disclaimer

This is a learning project, not a medical device. Do not use it for diagnosis or
treatment decisions.
