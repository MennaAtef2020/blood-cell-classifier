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
| MobileNetV2 (Raabin-WBC) | Raabin-WBC | not comparable | not comparable | not comparable | 2.26M |

The first two models were trained on the same dataset, so their numbers sit side by side. The third
was fine-tuned on Raabin-WBC, a published image collection from another source, taken with a
different microscope, lighting and stain. Its numbers are not comparable to the other two, and it is
not scored on this project's held-out test set; it belongs on single-cell images from that source.
Grad-CAM heat maps are available for the first two models.

Full numbers are in [`model_comparison.csv`](model_comparison.csv).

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
