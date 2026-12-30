# Spot Cancer Cells in Tissue Slides

An image classifier that looks at a small patch of lymph node tissue and
predicts whether it contains cancer, then shows which parts of the image led to
that prediction.

The second half matters as much as the first: in medicine, a model you can't
explain is a model nobody will trust.

## Status

Complete. The final model scores an AUC of **0.950** on 32,768 held-out test
patches. With the cutoff chosen beforehand, it misses 9.4% of cancers and raises false
alarms on 16.8% of healthy patches.

## Plan

- [x] Download PatchCamelyon and look through example patches
- [x] Train a CNN using transfer learning (start from a pretrained model)
- [x] Measure it on the held-out test set: accuracy, AUC, and missed cancers
- [x] Add Grad-CAM heatmaps to see where the model is looking
- [x] Review the heatmaps, including for patches the model gets wrong
- [x] Write up the results here

## Final results

The model with stronger color variation was tested once on the test set. The model
and the 10% cutoff were chosen on the validation set, before any test score was
seen. The 50% cutoff is shown for comparison.

| Measure | Validation | Test |
| --- | --- | --- |
| AUC | 0.964 | **0.950** |
| Missed cancers, 10% cutoff | 4.9% | **9.4%** |
| False alarms, 10% cutoff | 19.6% | **16.8%** |
| Accuracy, 10% cutoff | 87.7% | **86.9%** |
| Missed cancers, 50% cutoff | 14.8% | **23.9%** |
| False alarms, 50% cutoff | 6.0% | **4.4%** |
| Accuracy, 50% cutoff | 89.6% | **85.9%** |

AUC is the chance that a random cancer patch scores higher than a random healthy
one: 1.0 is perfect and 0.5 is guessing. The cutoff is the score above which a
patch is called cancer.

- **The ranking held up fairly well on new slides**, with a small drop in AUC.
- **The cutoff did not carry over exactly.** On the test slides the model was more
  reluctant to say "cancer", so it missed about twice as many cancers as expected
  at the 10% cutoff, with fewer false alarms. Real use would need the cutoff
  checked on each new source of slides.
- **Accuracy hides this.** At the 50% cutoff, accuracy is 85.9%, yet nearly a quarter
  of cancers are missed.

### Where the model looks

![Grad-CAM heatmaps from the final model: four patches each of cancers caught, cancers missed, correct "no cancer" answers and false alarms](images/gradcam.jpg)

Randomly picked validation patches, each next to its heatmap. Red areas pushed the
model toward the answer it gave, and the yellow box marks the area that sets the
label. Caught, missed and false alarm here use the 50% cutoff. In several false
alarms the model reacted mostly to areas outside the box.

Tissue patches are from [PatchCamelyon](https://github.com/basveeling/pcam) (CC0).

### Limits

- The model judges small patches, not whole slides or patients.
- All the slides come from one dataset collected at two centers. Results elsewhere
  could be worse.
- It still misses about 1 in 10 cancer patches at the chosen cutoff.
- Grad-CAM heatmaps are a rough guide to where the model looked, not proof that it
  uses the right features.

## How the model was chosen

Scores on the 32,768 validation patches, which come from slides not used in
training. Each model is a ResNet-18 trained for three passes over the 262,144
training patches, keeping the pass with the best AUC.

| Model | AUC | Accuracy | Missed cancers | False alarms | Missed cancers at 20% false alarms |
| --- | --- | --- | --- | --- | --- |
| Standard | 0.961 | 88.5% | 19.2% | 3.8% | 6.1% |
| Extra weight on the center (`--center`) | 0.959 | 88.8% | 18.8% | 3.7% | 6.5% |
| **Stronger color variation (`--stain`)** | **0.964** | **89.6%** | **14.8%** | 6.0% | **4.8%** |

Accuracy, missed cancers and false alarms use a cutoff of 50% except in the last
column.

The cutoff matters more than the choice of model. For the best model:

| Call it cancer above | Missed cancers | False alarms | Accuracy |
| --- | --- | --- | --- |
| 50% | 14.8% | 6.0% | 89.6% |
| 20% | 8.4% | 12.6% | 89.5% |
| 10% | 4.9% | 19.6% | 87.7% |
| 5% | 3.0% | 28.8% | 84.1% |

What the experiments showed:

- **Varying the stain colors helped a little.** Labs stain slides differently, so
  training randomly changes the strength of each dye.
- **Focusing on the center didn't help.** Heatmaps showed the standard model paid
  little extra attention to the center square that sets the label: 15% of the heat
  for caught cancers, where evenly spread heat would give 11%. Giving the center
  extra weight raised that to 41%, but predictions didn't improve.
- **All three models overfit.** By the last pass, loss was about 0.11 on training
  patches and about 0.30 on validation patches.

Keep in mind:

- Each model was trained once, so small differences could be luck.
- The same validation patches were used to choose between models, passes and
  cutoffs, so these scores are slightly optimistic. The test scores above are the
  fair ones.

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

This fine-tunes a ResNet-18 that was pretrained on everyday photos, and takes
about 30 minutes on an Apple M5. The best model is saved in `models/` and the
scores after each pass in `outputs/`. Add `--stain` for stronger color variation
(the final model) or `--center` to give the center extra weight. Each option
saves to its own file.

Make Grad-CAM heatmaps for a trained model, saved to `outputs/gradcam.png`:

```bash
python gradcam.py --model models/resnet18_stain.pt
```

Leave out `--model` to use the standard model. The picture shows
random validation patches the model got right and wrong. Red areas pushed it
toward its answer, whether that was "cancer" or "no cancer".

The heatmaps are coarse: by default the model only sees a 3 x 3 grid at the layer
used, stretched to fit the patch. `--layer layer3` gives a finer 6 x 6 grid from
an earlier layer. Either way, they hint at where the model looked, not at the
exact outline of a tumor.

Score the final model on the test set (downloads 0.8 GB the first time):

```bash
python final_test.py
```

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
