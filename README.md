# Blood Cell Classifier

White blood cell classification from microscope images, with Grad-CAM explanations, whole-smear
analysis, PDF reports and an English/Arabic interface.

**Live demo:** https://menna-22-blood-cell-classifier.hf.space

By Menna Atef.

## What it does

- **Single cell** - upload a microscope image and get the predicted class (eosinophil, lymphocyte,
  monocyte, neutrophil), the confidence, a Grad-CAM heat map and a one-page PDF report.
- **Blood smear** - cells are located by stain-colour segmentation, each crop is classified, and the
  result comes back as an annotated image, a table, per-class counts and a PDF report. A field whose
  red cells carry the same purple stain as the white cells is refused with a short explanation
  instead of being marked up wrongly.
- **Rejection** - an image with no stained nucleus, or with a top confidence below the threshold you
  set, is rejected instead of being force-classified. This is a heuristic, not a guarantee.
- **Model metrics** tab - held-out results, confusion matrices, ROC curves and training curves.

Smear mode uses colour segmentation, not a trained detector.

## Models

| Model | Trained on | Held-out accuracy | Held-out F1 | ROC-AUC (macro OvR) | Params |
| --- | --- | --- | --- | --- | --- |
| Custom CNN | Blood Cell Images (Paul Mooney) | 0.984 | 0.984 | 0.9996 | 1.24M |
| MobileNetV2 (fine-tuned) | Blood Cell Images (Paul Mooney) | 0.951 | 0.952 | 0.9954 | 2.26M |
| MobileNetV2 (Raabin-WBC) | Raabin-WBC | separate evaluation, see below | | | 2.26M |

The first two models were trained on the same dataset, so their numbers sit side by side. The third
was fine-tuned on a different dataset and is reported on its own below. Grad-CAM heat maps are
available for the first two models.

Full numbers for the first two are in [`model_comparison.csv`](model_comparison.csv).

## Raabin-WBC model (separate evaluation)

This model is a MobileNetV2 fine-tuned on Raabin-WBC, a published image collection from another
source. It is reported separately because it was trained and tested on different data.

- Test set: 3,292 cells from 11 slides held out whole (slide-level split, seed 42), so no cell from a
  training slide appears in the test.
- Accuracy: 90.1% · Macro F1: 0.834
- Neutrophil recall: 0.941, the class the fine-tune was aimed at.
- Eosinophil recall: 0.721, the weak spot.
- Validation slides (6 slides, 939 cells): accuracy 96.3%, macro F1 0.884. On Raabin's own test_a set
  (4,250 cells): accuracy 86.5%, macro F1 0.781.

These numbers are not comparable to the two models in the table above: Raabin-WBC images come from a
different microscope, lighting and stain, and the test set is different. The comparison that matters
is this model against itself on Raabin data, not against the Custom CNN or the MobileNetV2 trained on
the other dataset.

## Running it locally

```bash
pip install -r requirements.txt
python app.py
```

The three `.keras` model files are too large for this repository. `app.py` downloads them from the
Hugging Face Space on first run; to skip the download, put them next to `app.py` yourself:

- `custom_cnn_best.keras` (Custom CNN)
- `mobilenetv2_final.keras` (MobileNetV2)
- `raabin_best.keras` (MobileNetV2, Raabin-WBC) - optional; the model appears in the interface only
  when its weights are present

Download links:
https://huggingface.co/spaces/menna-22/blood-cell-classifier/tree/main

Arabic PDF reports need a Unicode font at `fonts/Amiri-Regular.ttf`. Without it the report falls
back to English.

## Data and limits

- Trained on the Blood Cell Images dataset (Paul Mooney), augmented from few original images, so
  scores may be optimistic on new slides.
- The 8 sample images in the repository root (`EOSINOPHIL_0.jpg` through `NEUTROPHIL_1.jpg`) come
  from that dataset; `app.py` picks them up for the Examples gallery.
- The custom CNN was the better model on this project's held-out test set and is the default for
  single-cell images.

Research and education only - not a diagnostic tool.
