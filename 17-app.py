import json, os, tempfile, time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import gradio as gr
from matplotlib.figure import Figure

from matplotlib.backends.backend_pdf import PdfPages

try:
    import spaces

    @spaces.GPU(duration=5)
    def _gpu_probe():
        # ZeroGPU only starts the Space if it finds one of these. Everything runs on the CPU.
        return True

except Exception:
    pass

HERE = Path(os.environ.get("MODEL_DIR", Path(__file__).parent if "__file__" in globals() else "."))
CLASSES = json.load(open(HERE / "class_names.json"))
CFG = json.load(open(HERE / "preprocessing_config.json"))
IMG = int(CFG["img_size"])
MIN_NUC_FRAC = float(CFG.get("min_nucleus_fraction", 0.003))
DEFAULT_THR = float(CFG.get("default_rejection_threshold", 0.60))
CANDIDATES = {"Custom CNN": "custom_cnn_best.keras", "MobileNetV2": "mobilenetv2_final.keras"}
RAABIN_WEIGHTS = ["raabin_best.keras", "raabin_mobilenetv2.keras"]
WEIGHTS_URL = os.environ.get("MODEL_URL", "https://huggingface.co/spaces/menna-22/blood-cell-classifier/resolve/main")


def fetch_models():
    """The .keras files are too big for the repository, so pull them from the Space on first run."""
    import shutil
    from urllib.request import urlopen
    for name in CANDIDATES.values():
        target = HERE / name
        if target.exists():
            continue
        print(f"downloading {name} from {WEIGHTS_URL}")
        with urlopen(f"{WEIGHTS_URL}/{name}", timeout=300) as r, open(target, "wb") as fh:
            shutil.copyfileobj(r, fh)
        print(f"  saved {target} ({target.stat().st_size / 1e6:.1f} MB)")


if not all((HERE / f).exists() for f in CANDIDATES.values()):
    try:
        fetch_models()
    except Exception as e:
        print(f"could not download the model files ({e}); put them in {HERE} manually")

# the Raabin model is kept as a separate download, so offer it only when its weights are here
for name in RAABIN_WEIGHTS:
    if (HERE / name).exists():
        CANDIDATES["MobileNetV2 (Raabin-WBC)"] = name
        break

MODEL_FILES = {k: HERE / v for k, v in CANDIDATES.items() if (HERE / v).exists()}
assert MODEL_FILES, f"No .keras model found in {HERE} and the download did not work"
LCODE = {"English": "en", "العربية": "ar"}
MAX_SIDE = 1600
SHARE = os.environ.get("SHARE", "0") == "1"
print(f"model: {list(MODEL_FILES)[0]} | rejection threshold {DEFAULT_THR} | min nucleus fraction {MIN_NUC_FRAC}")

AR_NAMES = {"EOSINOPHIL": "الحمضية (Eosinophil)", "LYMPHOCYTE": "الليمفاوية (Lymphocyte)",
            "MONOCYTE": "وحيدة النواة (Monocyte)", "NEUTROPHIL": "العدلات (Neutrophil)"}
BOX_COLORS = {"EOSINOPHIL": (230, 57, 70), "LYMPHOCYTE": (42, 157, 143),
              "MONOCYTE": (233, 168, 38), "NEUTROPHIL": (69, 123, 157), "UNKNOWN": (120, 120, 120)}

T = {
 "en": {
  "title": "# Blood Cell Analyzer\nClassify white blood cells from microscope images, see where the model looked (Grad-CAM), and analyze full blood smears.\n\n*Research prototype, not a diagnostic tool.*",
  "upload": "1. Upload cell image", "model": "Model",
  "model_note": "**Custom CNN** built from scratch on the cell images, strongest on the held-out test set (F1 0.984). **MobileNetV2** pretrained on ImageNet then trained on the same images (F1 0.952). **MobileNetV2 (Raabin-WBC)** is fine-tuned on Raabin-WBC, a different dataset, so its scores are not comparable with the two above.",
  "raabin_block": "### Raabin-WBC model (separate evaluation)\nThis model is a MobileNetV2 fine-tuned on Raabin-WBC, a published image collection from another source. It is not in the table above because it was trained and tested on different data.\n\n- **Test set:** 3,292 cells from 11 slides held out whole (slide-level split, seed 42), so no cell from a training slide appears in the test.\n- **Accuracy:** 90.1% · **Macro F1:** 0.834\n- **Neutrophil recall:** 0.941, the class the fine-tune was aimed at.\n- **Eosinophil recall:** 0.721, the weak spot.\n- Validation slides (6 slides, 939 cells): accuracy 96.3%, macro F1 0.884. On Raabin's own test_a set (4,250 cells): accuracy 86.5%, macro F1 0.781.",
  "thr": "Rejection threshold (minimum confidence)",
  "analyze": "Analyze image", "pred": "2. Prediction and class probabilities",
  "cam": "3. Grad-CAM (warm colors = most influential regions)", "pdf": "PDF report",
  "smear_upload": "Upload blood smear image", "size": "Smallest cell to count (% of the biggest one)",
  "detect": "Detect and classify cells", "annotated": "Detected cells", "table": "Results",
  "unknown": "Unknown", "err_upload": "Please upload an image first.",
  "ok": "**{cls}** with {conf:.1%} confidence.",
  "low": "**Low confidence ({conf:.1%}).** The image may be unclear or may not be a white blood cell, so no prediction is shown. Try a clearer image.",
  "no_cell": "**No stained white blood cell found.** This does not look like a blood cell micrograph, so no prediction is made.",
  "no_smear": "**This does not look like a blood smear.** No stained cell nucleus is visible, so the model is not asked to name a cell. Upload a photo of a stained blood smear taken through a microscope, or pick one of the examples below.",
  "flat": "**This image has no detail to read.** It is flat or blurred, so the model is not asked to name a cell. Upload a sharp photo of a stained blood smear taken through a microscope.",
  "explain": "The percentage is how confident the model is in the class it picked, not a clinical certainty. The heat map marks the parts of the image that pushed that choice, with warm colours counting most.",
  "no_det": "No white blood cells were detected. Try lowering the minimum cell size or use a sharper image.",
  "no_sep": "**White cells cannot be separated in this photo.** The red cells are stained in almost the same colour as the white cells, so the colour filter cannot tell them apart. Upload a photo where the white cells stand out as dark purple against pale red cells.",
  "cam_na": "**Grad-CAM is not available for this model**, so no heat map is shown and the PDF report has no Grad-CAM panel.",
  "summary": "Detected **{n}** white blood cells: {parts}.",
  "about": "### About\n- **Task:** 4-class white blood cell classification (eosinophil, lymphocyte, monocyte, neutrophil).\n- **Models:** a custom CNN and a fine-tuned MobileNetV2, both trained on the same dataset, plus a MobileNetV2 fine-tuned on Raabin-WBC for neutrophils. Raabin-WBC is a published image collection from another source, taken with a different microscope, lighting and stain, so its numbers are not comparable to the other two. Grad-CAM heat maps are available for the first two.\n- **Smear mode:** cells are found by stain-color segmentation (not a trained detector), then each crop is classified.\n- **Rejection:** images with no stained nucleus, or with low model confidence, are rejected. This is a heuristic, not a guarantee.\n- **Reports:** PDF reports follow the interface language. Arabic reports need the bundled Unicode font; if it is missing the report falls back to English. Class names and the text drawn on the image stay in English.\n- **Limitations:** the training dataset is augmented from few original images, so scores may be optimistic on new slides.\n- **Disclaimer:** research and education only, not for clinical use.\n- **Demo image credit:** the blood smear photo in the demo screenshots is 'Peripheral blood smear' by Microrao, Wikimedia Commons, CC BY-SA 4.0 ([source file](https://commons.wikimedia.org/wiki/File:Peripheral_blood_smear.jpg))",
 },
 "ar": {
  "title": "# محلّل خلايا الدم\nصنّف خلايا الدم البيضاء من صور المجهر، واعرف أين ركّز الموديل (Grad-CAM)، وحلّل شرائح الدم الكاملة.\n\n*نموذج بحثي وليس أداة تشخيص.*",
  "upload": "١. ارفع صورة الخلية", "model": "الموديل",
  "model_note": "**Custom CNN** مبنية من الصفر على صور الخلايا، وهي الأفضل على بيانات الاختبار (F1 0.984). **MobileNetV2** مبنية على أوزان ImageNet ثم مدرَّبة على نفس الصور (F1 0.952). **MobileNetV2 (Raabin-WBC)** مدرَّب على Raabin-WBC، وهي بيانات مختلفة، لذلك نتائجه لا تُقارن بالموديلين السابقين.",
  "raabin_block": "### موديل Raabin-WBC (تقييم منفصل)\nالموديل ده MobileNetV2 مدرَّب على Raabin-WBC، وهي مجموعة صور منشورة من مصدر تاني. مش في الجدول اللي فوق لأن تدريبه واختباره على بيانات مختلفة.\n\n- **الاختبار:** 3,292 خلية من 11 شريحة محجوزة بالكامل (تقسيم على مستوى الشريحة، seed 42)، يعني مفيش خلية من شرائح التدريب دخلت في الاختبار.\n- **الدقة:** 90.1% · **Macro F1:** 0.834\n- **استدعاء العدلات:** 0.941، وهو النوع اللي اتعمل عشانه الـ fine-tune.\n- **استدعاء الحمضية:** 0.721، وده أضعف نقطة.\n- شرائح التحقق (6 شرائح، 939 خلية): دقة 96.3%، macro F1 0.884. وعلى اختبار Raabin نفسه test_a (4,250 خلية): دقة 86.5%، macro F1 0.781.",
  "thr": "حد الرفض (أقل نسبة ثقة)",
  "analyze": "حلّل الصورة", "pred": "٢. التوقع واحتمالات الأنواع",
  "cam": "٣. Grad-CAM (الألوان الدافئة = المناطق الأكثر تأثيراً)", "pdf": "تقرير PDF",
  "smear_upload": "ارفع صورة شريحة دم", "size": "أصغر خلية تُحسب (% من أكبر خلية)",
  "detect": "اكتشف وصنّف الخلايا", "annotated": "الخلايا المكتشفة", "table": "النتائج",
  "unknown": "غير معروف", "err_upload": "من فضلك ارفع صورة أولاً.",
  "ok": "النتيجة: **{cls}** بثقة {conf:.1%}.",
  "low": "**الثقة منخفضة ({conf:.1%}).** قد تكون الصورة غير واضحة أو ليست خلية دم بيضاء، لذلك لا يتم عرض توقع. جرّب صورة أوضح.",
  "no_cell": "**لم يتم العثور على خلية دم بيضاء مصبوغة.** الصورة لا تبدو صورة مجهرية لخلايا دم، لذلك لا يوجد توقع.",
  "no_smear": "**هذه الصورة لا تبدو شريحة دم.** لا تظهر فيها نواة خلية مصبوغة، لذلك لا يُطلب من الموديل تحديد نوع الخلية. ارفع صورة شريحة دم مصبوغة تحت المجهر، أو اختر أحد الأمثلة أدناه.",
  "flat": "**هذه الصورة لا تحتوي تفاصيل كافية.** تبدو مسطحة أو غير واضحة، لذلك لا يُطلب من الموديل تحديد نوع الخلية. ارفع صورة واضحة لشريحة دم مصبوغة تحت المجهر.",
  "explain": "النسبة تعبّر عن ثقة الموديل في النوع الذي اختاره، وليست يقيناً طبياً. الخريطة الحرارية تحدد المناطق التي دفعت هذا الاختيار، والألوان الدافئة هي الأكثر تأثيراً.",
  "no_det": "لم يتم اكتشاف خلايا دم بيضاء. جرّب تقليل أقل حجم للخلية أو استخدم صورة أوضح.",
  "no_sep": "**لا يمكن فصل الخلايا البيضاء في هذه الصورة.** كريات الدم الحمراء مصبوغة بلون قريب جداً من لون الخلايا البيضاء، لذلك لا يستطيع الفلتر اللوني التفريق بينها. ارفع صورة تظهر فيها الخلايا البيضاء بنفسجي غامق مقابل كريات حمراء فاتحة.",
  "cam_na": "**خريطة Grad-CAM غير متاحة لهذا الموديل**، لذلك لا يتم عرض خريطة حرارية ولا يحتوي تقرير PDF على لوحة Grad-CAM.",
  "summary": "تم اكتشاف **{n}** خلية دم بيضاء: {parts}.",
  "about": "### عن المشروع\n- **المهمة:** تصنيف خلايا الدم البيضاء إلى 4 أنواع (الحمضية، الليمفاوية، وحيدة النواة، العدلات).\n- **الموديلات:** CNN مبني من الصفر وMobileNetV2 مدرّب على نفس البيانات، بالإضافة إلى MobileNetV2 مدرّب على Raabin-WBC للعدلات. Raabin-WBC مجموعة صور منشورة من مصدر تاني، متصوّرة بميكروسكوب وإضاءة وصبغة مختلفين عن صور المشروع، عشان كده أرقامها متتقارنش بأرقام الموديلين التانيين. خريطة Grad-CAM متاحة للموديلين الأولين.\n- **وضع الشريحة:** تُكتشف الخلايا بتقسيم لوني للصبغة (وليس كاشفاً مدرّباً)، ثم تُصنَّف كل خلية.\n- **الرفض:** تُرفض الصور التي لا تحتوي نواة مصبوغة أو التي ثقة الموديل فيها منخفضة. هذه طريقة تقريبية وليست ضماناً.\n- **التقارير:** تقارير PDF تتبع لغة الواجهة. التقرير العربي يحتاج ملف الخط المرفق، وإذا لم يوجد يرجع التقرير إلى الإنجليزية. أسماء الأنواع والنص المرسوم على الصورة يبقيان بالإنجليزية.\n- **القيود:** بيانات التدريب متولدة بالـ augmentation من صور أصلية قليلة، فقد تكون الدقة متفائلة على شرائح جديدة.\n- **تنبيه:** للبحث والتعليم فقط وليس للاستخدام الطبي.\n- **Demo image credit:** the blood smear photo in the demo screenshots is 'Peripheral blood smear' by Microrao, Wikimedia Commons, CC BY-SA 4.0 ([source file](https://commons.wikimedia.org/wiki/File:Peripheral_blood_smear.jpg))",
 },
}

EXTRA = {
 "en": {"card_pred": "Prediction", "card_conf": "model confidence",
        "card_low": "Low confidence", "card_none": "No prediction",
        "card_lowcap": "below the confidence the app requires",
        "card_none_head": "No cell detected",
        "card_nonecap": "No stained white blood cell was found in this image.",
        "card_idle_head": "Ready when you are",
        "card_idlecap": "Upload a cell image, then press Analyze.",
        "crop_note": "Indicative only, not a diagnosis. The cell was cropped from a wider field, and the model was trained on single-cell images.",
        "chips_title": "Detected cells", "chips_none": "No cells detected yet",
        "chips_flag": "flagged for review"},
 "ar": {"card_pred": "التوقع", "card_conf": "ثقة الموديل",
        "card_low": "ثقة منخفضة", "card_none": "لا يوجد توقع",
        "card_lowcap": "أقل من نسبة الثقة التي يتطلبها التطبيق",
        "card_none_head": "لم يتم اكتشاف خلية",
        "card_nonecap": "لم يتم العثور على خلية دم بيضاء مصبوغة في هذه الصورة.",
        "card_idle_head": "جاهز",
        "card_idlecap": "ارفع صورة خلية ثم اضغط حلّل الصورة.",
        "crop_note": "إرشادي فقط وليس تشخيصًا. قُصّت الخلية من مجال أوسع، والنموذج دُرّب على صور خلايا مفردة.",
        "chips_title": "الخلايا المكتشفة", "chips_none": "لم يتم اكتشاف خلايا بعد",
        "chips_flag": "تحتاج مراجعة"},
}
for _lang, _extra in EXTRA.items():
    T[_lang].update(_extra)

def class_label(cls, lang):
    return AR_NAMES.get(cls, cls) if lang == "ar" else cls.title()

def rtl_block(text, lang):
    return f'<div dir="rtl" style="text-align:right">\n\n{text}\n\n</div>' if lang == "ar" else text

# Arabic in the PDF
LRE, PDFMARK = "\u202a", "\u202c"      # numbers and class names inside Arabic text stay left-to-right
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_AR_SHAPING = True
except Exception:
    HAS_AR_SHAPING = False
    print("arabic-reshaper / python-bidi missing: Arabic PDF reports fall back to English.")

AR_FONT, AR_FONT_PATH, AR_FONT_NOTE = None, None, ""

def load_arabic_font():
    """Register the bundled Arabic font with matplotlib."""
    global AR_FONT, AR_FONT_PATH, AR_FONT_NOTE
    import matplotlib.font_manager as fm
    candidates = [HERE / "fonts" / "Amiri-Regular.ttf", HERE / "Amiri-Regular.ttf",
                  HERE / "fonts" / "NotoNaskhArabic-Regular.ttf", HERE / "NotoNaskhArabic-Regular.ttf"]
    for p in candidates:
        if p.exists():
            try:
                fm.fontManager.addfont(str(p))
                AR_FONT = fm.FontProperties(fname=str(p)).get_name()
                AR_FONT_PATH = str(p)
                AR_FONT_NOTE = f"Arabic font: {p.name} registered as '{AR_FONT}'"
                return
            except Exception as e:
                AR_FONT_NOTE = f"could not register {p.name}: {e}"
    AR_FONT_NOTE = "no Arabic TTF next to app.py (looked for " + ", ".join(p.name for p in candidates) + ")"
    print(f"{AR_FONT_NOTE}: Arabic PDF reports fall back to English.")

load_arabic_font()
print(AR_FONT_NOTE)

def ar(text):
    """Reshape Arabic and put it in visual order, which is what matplotlib draws."""
    return get_display(arabic_reshaper.reshape(text)) if HAS_AR_SHAPING else text

def use_arabic(lang):
    return lang == "ar" and AR_FONT is not None and HAS_AR_SHAPING

PDF_LABELS = {
 "en": {"title_single": "Blood Cell Analysis Report", "title_smear": "Blood Smear Analysis Report",
        "model": "Model", "date": "Date", "cells": "Cells", "image": "Uploaded image", "cam": "Grad-CAM",
        "probs": "Class probabilities", "prediction": "Prediction", "confidence": "confidence",
        "no_cam": "Grad-CAM is not available for this model, so this report has no heat-map panel.",
        "disclaimer": "Research prototype for education only. Not a diagnostic tool.",
        "lang_note": "This report was generated in English."},
 "ar": {"title_single": "تقرير تحليل خلية دم", "title_smear": "تقرير تحليل شريحة دم",
        "model": "الموديل", "date": "التاريخ", "cells": "عدد الخلايا", "image": "الصورة المرفوعة", "cam": "Grad-CAM",
        "probs": "احتمالات الأنواع", "prediction": "التوقع", "confidence": "الثقة",
        "no_cam": "خريطة Grad-CAM غير متاحة لهذا الموديل، لذلك لا يحتوي هذا التقرير على لوحة حرارية.",
        "disclaimer": "نموذج بحثي للتعليم فقط، وليس أداة تشخيص.",
        "lang_note": "تم إنشاء هذا التقرير باللغة العربية."},
}

REPORTS = HERE / "reports"
try:
    REPORTS.mkdir(parents=True, exist_ok=True)
except OSError:
    REPORTS = Path(tempfile.gettempdir()) / "blood_cell_reports"
    REPORTS.mkdir(parents=True, exist_ok=True)
    print(f"WARNING: could not create reports/ next to app.py, writing reports to {REPORTS}")

def clear_old_reports(max_age_seconds=3600):
    """Drop report PDFs older than an hour so the folder does not fill up."""
    now, removed = time.time(), 0
    for p in REPORTS.glob("*.pdf"):
        try:
            if now - p.stat().st_mtime > max_age_seconds:
                p.unlink(); removed += 1
        except OSError:
            pass
    return removed

def report_path(kind):
    clear_old_reports()
    return str(REPORTS / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}.pdf")

def pdf_text(fig, x, y, s, ar_mode, size=10, weight="normal", color="#111111", ha="left", family=None):
    kw = dict(fontsize=size, weight=weight, color=color, ha=ha, va="baseline")
    if ar_mode:
        kw["family"] = AR_FONT
    elif family:
        kw["family"] = family
    fig.text(x, y, s, **kw)

# models
_models, _gradcam = {}, {}
GRADCAM_LAYERS = ("out_relu", "last_conv_act")

def find_layer(model, name):
    """Look for a layer on the model and inside any nested models."""
    try:
        return model.get_layer(name)
    except (ValueError, KeyError):
        pass
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            found = find_layer(layer, name)
            if found is not None:
                return found
    return None

def get_model(name):
    if name not in _models:
        m = keras.models.load_model(MODEL_FILES[name], compile=False)
        layer = None
        for candidate in GRADCAM_LAYERS:
            layer = find_layer(m, candidate)
            if layer is not None:
                print(f"{name}: Grad-CAM layer '{candidate}' found")
                break
        try:
            _gradcam[name] = keras.Model(m.inputs, [layer.output, m.output]) if layer is not None else None
        except Exception as e:
            print(f"WARNING: could not build the Grad-CAM model for {name}: {e}")
            _gradcam[name] = None
        if _gradcam[name] is None:
            print(f"WARNING: Grad-CAM is not available for {name}; the app will say so and omit the heat map.")
        _models[name] = m
    return _models[name], _gradcam[name]

def as_rgb(img):
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3].astype("uint8")
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:                     # big scans get shrunk first
        s = MAX_SIDE / float(max(h, w))
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return img

def model_input(rgb):
    return cv2.resize(rgb, (IMG, IMG)).astype("float32")

def predict_safe(rgb, model_name):
    """Grad-CAM needs the last conv layer of the base model, and a model that wraps its base in a nested graph does not always expose it."""
    try:
        return predict_with_cam(rgb, model_name)
    except Exception as e:
        print(f"Grad-CAM failed for {model_name} ({e}); using a plain prediction")
        _gradcam[model_name] = None
        model, _ = get_model(model_name)
        return model.predict(model_input(rgb)[None], verbose=0)[0], None


def predict_with_cam(rgb, model_name):
    model, gm = get_model(model_name)
    x = model_input(rgb)[None]
    if gm is None:
        return model.predict(x, verbose=0)[0], None
    with tf.GradientTape() as tape:
        conv, preds = gm(x)
        score = preds[:, int(tf.argmax(preds[0]))]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.squeeze(conv[0] @ w[..., None]))
    cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
    return preds.numpy()[0], cam

def overlay(rgb, cam):
    base = cv2.resize(rgb, (IMG * 2, IMG * 2))
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (IMG * 2, IMG * 2))), cv2.COLORMAP_JET)
    return np.uint8(0.6 * base + 0.4 * cv2.cvtColor(heat, cv2.COLOR_BGR2RGB))

def stain_mask(rgb):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    return (((h >= 105) & (h <= 165) & (s >= 50) & (v <= 235)) * 255).astype("uint8")

def stain_fraction(rgb):
    return float(cv2.countNonZero(stain_mask(rgb))) / (rgb.shape[0] * rgb.shape[1])

def smear_guard(rgb):
    """True when there is a stained nucleus of a plausible size, shape and colour.

    Works for a whole microscope field and for a tight crop of one cell. A crop has no
    pale red cells beside the nucleus and its background can be mostly white, so a
    light slide background counts as evidence there instead.
    """
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = (((h >= 100) & (h <= 175) & (s >= 35) & (v >= 70) & (v <= 240)) * 255).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    area = float(rgb.shape[0] * rgb.shape[1])
    best = None
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < 0.0002 * area:
            continue
        if best is None or a > best[1]:
            best = (i, a)
    if best is None:
        return False, "no_stain"
    i, a = best
    blob = lab == i
    frac = a / area
    hue = float(np.median(h[blob])); val = float(np.median(v[blob]))
    bw = max(1, int(st[i, cv2.CC_STAT_WIDTH])); bh = max(1, int(st[i, cv2.CC_STAT_HEIGHT]))
    extent = a / float(bw * bh)            # a nucleus is a solid blob, not a thin stroke
    if frac > 0.65 or not 100 <= hue <= 175 or val < 120:
        return False, "no_stain"
    if extent < 0.18 or max(bw, bh) > 6 * min(bw, bh):
        return False, "no_stain"
    pale = float(((h >= 140) & (h <= 179) & (s >= 15) & (s <= 160) & (v >= 110) & (v <= 245)).mean())
    light = float(((v >= 200) & (s <= 80)).mean())   # white slide background or pale cytoplasm
    if pale < 0.005 and light < 0.05:      # a smear shows pale red cells; a crop shows a light background
        return False, "no_stain"
    return True, ""

def field_crop(rgb):
    """Crop around the stained nucleus when the photo is a whole microscope field."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = (((h >= 105) & (h <= 165) & (s >= 50) & (v >= 70) & (v <= 235)) * 255).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    H, W = rgb.shape[:2]
    if min(H, W) < 600:                       # small uploads are already cell crops
        return rgb
    area = float(H * W)
    best = None
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < 0.0002 * area:
            continue
        if best is None or a > best[0]:
            best = (a, i)
    if best is None:
        return rgb
    i = best[1]
    x, y, w, hh = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
    if max(w, hh) >= 0.22 * min(H, W):        # already one cell filling the frame
        return rgb
    side = max(int(max(w, hh) * 2.4), int(0.10 * min(H, W)))
    side = min(side, min(H, W))
    cx, cy = x + w // 2, y + hh // 2
    x0 = max(0, min(W - side, cx - side // 2))
    y0 = max(0, min(H - side, cy - side // 2))
    return rgb[y0:y0 + side, x0:x0 + side]

# Stain segmentation
NUC_HUE = (125, 172)            # OpenCV hue 0-179: deep purple-blue of a stained nucleus
NUC_MIN_S, NUC_MAX_V = 90, 170  # red cells are pale and less saturated than a nucleus
MERGE_GAP = 9                   # px: pieces of one lobed nucleus are at most this far apart
STAIN_MAX_COVERAGE = 0.07       # above this the red cells carry the same colour as white cells

def nucleus_mask(rgb):
    """Pixels that carry the purple-blue stain of a white cell nucleus."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    m = ((h >= NUC_HUE[0]) & (h <= NUC_HUE[1]) & (s >= NUC_MIN_S) & (v <= NUC_MAX_V)).astype("uint8")
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

def stain_coverage(rgb):
    """Share of the frame covered by the nucleus stain."""
    return float(nucleus_mask(rgb).mean())

def cell_boxes(rgb, min_pct, cap=12):
    """White cells are the deep purple blobs of a stained smear; red cells are pink or orange.
    Lobes of one nucleus are merged into one cell, and sizes are read from the image itself,
    so a photo of a whole field and a small crop work with the same settings."""
    H, W = rgb.shape[:2]; area = float(H * W)
    m = nucleus_mask(rgb)
    if float(m.mean()) > STAIN_MAX_COVERAGE:    # red cells stained like white cells: no separation
        return []
    trim = max(1, int(0.01 * min(H, W)))
    m[:trim, :] = 0; m[-trim:, :] = 0; m[:, :trim] = 0; m[:, -trim:] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = [i for i in range(1, n)
             if max(0.00002 * area, 25) <= int(st[i, cv2.CC_STAT_AREA]) <= 0.25 * area]
    comps = sorted(comps, key=lambda i: -int(st[i, cv2.CC_STAT_AREA]))[:120]
    if not comps:
        return []
    box = {i: (int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
               int(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH]),
               int(st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT])) for i in comps}
    parent = {i: i for i in comps}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    k = np.ones((MERGE_GAP, MERGE_GAP), np.uint8)
    for x in range(len(comps)):                 # a lobed nucleus is several pieces close together
        for y in range(x + 1, len(comps)):
            a, b = box[comps[x]], box[comps[y]]
            if a[0] - MERGE_GAP > b[2] or b[0] - MERGE_GAP > a[2] or \
               a[1] - MERGE_GAP > b[3] or b[1] - MERGE_GAP > a[3]:
                continue
            x0 = max(0, min(a[0], b[0]) - MERGE_GAP); x1 = min(W, max(a[2], b[2]) + MERGE_GAP)
            y0 = max(0, min(a[1], b[1]) - MERGE_GAP); y1 = min(H, max(a[3], b[3]) + MERGE_GAP)
            sub = lab[y0:y1, x0:x1]
            ma = (sub == comps[x]).astype(np.uint8); mb = (sub == comps[y]).astype(np.uint8)
            if not ma.any() or not mb.any():
                continue
            if (cv2.dilate(ma, k) & mb).any():
                ra, rb = root(comps[x]), root(comps[y])
                if ra != rb:
                    parent[ra] = rb
    groups = {}
    for i in comps:
        groups.setdefault(root(i), []).append(i)
    blobs = []
    for ids in groups.values():
        a = sum(int(st[i, cv2.CC_STAT_AREA]) for i in ids)
        x1 = min(int(st[i, cv2.CC_STAT_LEFT]) for i in ids)
        y1 = min(int(st[i, cv2.CC_STAT_TOP]) for i in ids)
        x2 = max(int(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH]) for i in ids)
        y2 = max(int(st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT]) for i in ids)
        if max(x2 - x1, y2 - y1) > 0.5 * min(H, W):     # background or a merged mass
            continue
        blobs.append((a, x1, y1, x2 - x1, y2 - y1))
    if not blobs:
        return []
    biggest = float(max(b[0] for b in blobs))
    floor = max(0.00002 * area, biggest * float(min_pct))
    return sorted([b for b in blobs if b[0] >= floor], reverse=True)[:cap]

def detect_cells(rgb, min_pct):
    H, W = rgb.shape[:2]
    pad = int(0.5 * max(H, W))
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    if min(H, W) < 600:                         # already one cell filling the frame
        side = min(H, W)
        x0, y0 = (W - side) // 2 + pad, (H - side) // 2 + pad
        return [{"box": ((W - side) // 2, (H - side) // 2, (W + side) // 2, (H + side) // 2),
                 "crop": padded[y0:y0 + side, x0:x0 + side]}]
    out = []
    for _, x, y, w, h in cell_boxes(rgb, min_pct):
        side = max(int(max(w, h) * 1.9), 64)     # the cell keeps about half of the crop
        side = min(side, 2 * pad - 2)
        cx, cy = x + w // 2, y + h // 2
        x0, y0 = cx - side // 2 + pad, cy - side // 2 + pad
        crop = padded[y0:y0 + side, x0:x0 + side]
        if crop.size == 0:
            continue
        grow = max(6, int(0.10 * max(w, h)))       # box drawn on the cell, crop keeps more context
        out.append({"box": (max(0, x - grow), max(0, y - grow),
                            min(W - 1, x + w + grow), min(H - 1, y + h + grow)), "crop": crop})
    return out

# PDF reports
def make_pdf_single(rgb, ov, probs, model_name, lang="en"):
    a = use_arabic(lang)
    L = PDF_LABELS["ar" if a else "en"]
    fig = Figure(figsize=(8.27, 11.69))
    top = int(np.argmax(probs))
    stamp = f"{datetime.now():%Y-%m-%d %H:%M}"
    xh, hah = (0.92, "right") if a else (0.08, "left")
    pdf_text(fig, xh, 0.95, ar(L["title_single"]) if a else L["title_single"], a, size=20, weight="bold", ha=hah)
    meta = (ar(f"{L['date']} {LRE}{stamp}{PDFMARK}   |   {L['model']} {LRE}{model_name}{PDFMARK}") if a
            else f"{stamp}   |   Model: {model_name}")
    pdf_text(fig, xh, 0.925, meta, a, size=10, color="#555555", ha=hah)
    if ov is None:                                   # no heat map, so the image gets the full width
        a1 = fig.add_axes([0.08, 0.52, 0.84, 0.38])
        a1.imshow(cv2.resize(rgb, (IMG * 2, IMG * 2)))
        a1.set_title(ar(L["image"]) if a else L["image"], fontsize=11, **({"family": AR_FONT} if a else {}))
        a1.axis("off")
    else:
        a1 = fig.add_axes([0.08, 0.52, 0.40, 0.38])
        a1.imshow(cv2.resize(rgb, (IMG * 2, IMG * 2)))
        a1.set_title(ar(L["image"]) if a else L["image"], fontsize=11, **({"family": AR_FONT} if a else {}))
        a1.axis("off")
        a2 = fig.add_axes([0.52, 0.52, 0.40, 0.38])
        a2.imshow(ov)
        a2.set_title(ar(L["cam"]) if a else L["cam"], fontsize=11, **({"family": AR_FONT} if a else {}))
        a2.axis("off")
    a3 = fig.add_axes([0.22, 0.22, 0.70, 0.20])
    names = [c.title() for c in CLASSES]
    a3.barh(names, probs, color=["#d62728" if i == top else "#9aa0a6" for i in range(len(names))])
    a3.set_xlim(0, 1); a3.invert_yaxis()
    a3.set_title(ar(L["probs"]) if a else L["probs"], fontsize=11, **({"family": AR_FONT} if a else {}))
    pred = (ar(f"{L['prediction']}: {LRE}{CLASSES[top].title()}{PDFMARK} ({LRE}{probs[top]:.1%}{PDFMARK} {L['confidence']})") if a
            else f"Prediction: {CLASSES[top].title()} ({probs[top]:.1%} confidence)")
    pdf_text(fig, xh, 0.14, pred, a, size=14, weight="bold", ha=hah)
    if ov is None:
        pdf_text(fig, xh, 0.115, ar(L["no_cam"]) if a else L["no_cam"], a, size=9, color="#8a1c1c", ha=hah)
    foot = L["disclaimer"] + "   |   " + L["lang_note"]
    pdf_text(fig, xh, 0.08, ar(foot) if a else foot, a, size=9, color="#555555", ha=hah)
    path = report_path("single")
    with PdfPages(path) as pp:
        pp.savefig(fig)
    return path

def make_pdf_smear(annotated, rows_en, model_name, lang="en"):
    a = use_arabic(lang)
    L = PDF_LABELS["ar" if a else "en"]
    fig = Figure(figsize=(8.27, 11.69))
    stamp = f"{datetime.now():%Y-%m-%d %H:%M}"
    xh, hah = (0.92, "right") if a else (0.08, "left")
    pdf_text(fig, xh, 0.95, ar(L["title_smear"]) if a else L["title_smear"], a, size=20, weight="bold", ha=hah)
    meta = (ar(f"{L['date']} {LRE}{stamp}{PDFMARK}   |   {L['model']} {LRE}{model_name}{PDFMARK}   |   "
               f"{L['cells']} {LRE}{len(rows_en)}{PDFMARK}") if a
            else f"{stamp}   |   Model: {model_name}   |   Cells: {len(rows_en)}")
    pdf_text(fig, xh, 0.925, meta, a, size=10, color="#555555", ha=hah)
    ax = fig.add_axes([0.08, 0.42, 0.84, 0.48]); ax.imshow(annotated); ax.axis("off")
    lines = ["#   Class          Confidence"] + [f"{r[0]:<3} {r[1]:<14} {r[2]}" for r in rows_en[:22]]
    fig.text(0.08, 0.38, "\n".join(lines), fontsize=9, family="monospace", va="top")
    foot = L["disclaimer"] + "   |   " + L["lang_note"]
    pdf_text(fig, xh, 0.04, ar(foot) if a else foot, a, size=9, color="#555555", ha=hah)
    path = report_path("smear")
    with PdfPages(path) as pp:
        pp.savefig(fig)
    return path

# handlers
def analyze_single(image, model_name, lang_name):
    lang = LCODE[lang_name]; t = T[lang]; thr = DEFAULT_THR
    if image is None:
        raise gr.Error(t["err_upload"])
    rgb = as_rgb(image)
    ok, why = smear_guard(rgb)
    if not ok:
        return result_card("none", lang), None, None, rtl_block(t["no_smear"], lang), None
    view = field_crop(rgb)                   # a whole field gets cropped to the cell the model was trained on
    cropped = view.shape[:2] != rgb.shape[:2]
    crop_note = t["crop_note"] if cropped else None
    probs, cam = predict_safe(view, model_name)
    top = int(np.argmax(probs)); conf = float(probs[top])
    if conf < thr:
        return result_card("low", lang, conf=conf), None, None, rtl_block(t["low"].format(conf=conf), lang), None
    labels = {class_label(c, lang): float(p) for c, p in zip(CLASSES, probs)}
    ov = overlay(view, cam) if cam is not None else None
    note = t["ok"].format(cls=class_label(CLASSES[top], lang), conf=conf)
    if cam is None:
        note = note + "\n\n" + t["cam_na"]
    pdf = make_pdf_single(view, ov, probs, model_name, lang)
    return result_card("ok", lang, class_label(CLASSES[top], lang), conf, note=crop_note), labels, ov, rtl_block(note, lang), pdf

def analyze_smear(image, model_name, min_pct, lang_name):
    lang = LCODE[lang_name]; t = T[lang]; thr = DEFAULT_THR
    if image is None:
        raise gr.Error(t["err_upload"])
    rgb = as_rgb(image)
    ok, why = smear_guard(rgb)
    if not ok:
        return rgb, [], count_chips({}, lang), rtl_block(t["no_smear"], lang), None
    if stain_coverage(rgb) > STAIN_MAX_COVERAGE:      # red cells carry the same stain colour
        return rgb, [], count_chips({}, lang), rtl_block(t["no_sep"], lang), None
    cells = detect_cells(rgb, min_pct)
    if not cells:
        return rgb, [], count_chips({}, lang), rtl_block(t["no_det"], lang), None
    model, gcam = get_model(model_name)
    probs = model.predict(np.stack([model_input(c["crop"]) for c in cells]), verbose=0)
    ann = rgb.copy()
    scale = max(0.5, ann.shape[1] / 1000 * 0.9)
    rows, rows_en, counts = [], [], {}
    for i, (c, p) in enumerate(zip(cells, probs), start=1):
        k = int(np.argmax(p)); conf = float(p[k])
        key = CLASSES[k] if conf >= thr else "UNKNOWN"
        counts[key] = counts.get(key, 0) + 1
        name_en = key.title()
        name_show = t["unknown"] if key == "UNKNOWN" else class_label(key, lang)
        x0, y0, x1, y1 = c["box"]; col = BOX_COLORS[key]
        cv2.rectangle(ann, (x0, y0), (x1, y1), col, 2)
        txt = f"{i} {name_en} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        ty = max(th + 4, y0)
        cv2.rectangle(ann, (x0, ty - th - 4), (x0 + tw + 4, ty + 2), col, -1)
        cv2.putText(ann, txt, (x0 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append([i, name_show, f"{conf:.1%}"])
        rows_en.append([i, name_en, f"{conf:.1%}"])
    parts = ", ".join(f"{(t['unknown'] if k == 'UNKNOWN' else class_label(k, lang))}: {n}" for k, n in counts.items())
    pdf = make_pdf_smear(ann, rows_en, model_name, lang)
    summary = t["summary"].format(n=len(cells), parts=parts)
    if gcam is None:
        summary = summary + "\n\n" + t["cam_na"]
    return ann, rows, count_chips(counts, lang), rtl_block(summary, lang), pdf

# result cards, chips and styling
CLS_TONE = {"EOSINOPHIL": "#b91c1c", "LYMPHOCYTE": "#0f766e", "MONOCYTE": "#b45309", "NEUTROPHIL": "#1d4ed8"}

def result_card(state, lang, cls=None, conf=None, note=None):
    """Shows the class and confidence, or the reason there is no answer."""
    t = T[lang]
    rtl = ' dir="rtl"' if lang == "ar" else ""
    if state == "ok":
        tone, head = "ok", t["card_pred"]
        body = (f'<div class="bca-card-name" style="color:{CLS_TONE.get(str(cls).upper(), "#0f172a")}">{cls}</div>'
                f'<div class="bca-card-conf">{conf:.1%}</div>'
                f'<div class="bca-card-cap">{t["card_conf"]}</div>'
                f'<div class="bca-bar"><span style="width:{max(2.0, conf * 100):.1f}%"></span></div>')
    elif state == "low":
        tone, head = "warn", t["card_low"]
        body = (f'<div class="bca-card-name">{t["card_none"]}</div>'
                f'<div class="bca-card-conf">{conf:.1%}</div>'
                f'<div class="bca-card-cap">{t["card_lowcap"]}</div>')
    elif state == "none":
        tone, head = "mute", t["card_none_head"]
        body = (f'<div class="bca-card-name">{t["card_none"]}</div>'
                f'<div class="bca-card-cap">{t["card_nonecap"]}</div>')
    else:
        tone, head = "mute", t["card_idle_head"]
        body = f'<div class="bca-card-cap">{t["card_idlecap"]}</div>'
    if note:
        body = body + f'<div class="bca-card-note">{note}</div>'
    return f'<div class="bca-card bca-{tone}"{rtl}><div class="bca-card-head">{head}</div>{body}</div>'

def count_chips(counts, lang):
    """One chip per class found in a smear. Cells below the threshold get their own chip."""
    t = T[lang]
    rtl = ' dir="rtl"' if lang == "ar" else ""
    if not counts:
        return (f'<div class="bca-chips bca-chips-empty"{rtl}>'
                f'<span class="bca-chips-label">{t["chips_title"]}</span>'
                f'<span class="bca-chip bca-chip-idle">{t["chips_none"]}</span></div>')
    out = []
    for key, n in counts.items():
        if key == "UNKNOWN":
            out.append(f'<span class="bca-chip bca-chip-flag">{t["chips_flag"]} · {n}</span>')
        else:
            out.append(f'<span class="bca-chip">{class_label(key, lang)} · {n}</span>')
    return (f'<div class="bca-chips"{rtl}><span class="bca-chips-label">{t["chips_title"]}</span>'
            + "".join(out) + "</div>")

CSS = """
:root{--bca-ink:#0f1b2d;--bca-muted:#5b6b7f;--bca-line:#e2eaf3;--bca-surface:#ffffff;
      --bca-bg:#f7fafd;--bca-acc:#1d4ed8;--bca-acc-soft:#eaf1fd;--bca-amber:#b45309;--bca-amber-soft:#fef3c7;}
body,gradio-app,.gradio-container{background:var(--bca-bg) !important;}
.gradio-container{max-width:1240px !important;margin:auto !important;padding:20px 24px 44px !important;}
.gradio-container,.gradio-container *{font-family:'Inter','Noto Sans Arabic',ui-sans-serif,system-ui,sans-serif !important;}

/* header */
.bca-hero{background:linear-gradient(135deg,#1e3a8a 0%,#1d4ed8 58%,#1e40af 100%) !important;border-radius:20px !important;
  padding:30px 36px !important;margin:0 0 18px 0 !important;box-shadow:0 14px 34px rgba(29,78,216,.20) !important;}
.bca-hero h1{color:#ffffff !important;font-size:30px !important;font-weight:700 !important;line-height:1.25 !important;
  margin:0 0 10px 0 !important;letter-spacing:-.3px;}
.bca-hero p{color:#dbeafe !important;font-size:15.5px !important;line-height:1.6 !important;margin:0 !important;max-width:860px;}
.bca-hero em{display:inline-block;margin-top:14px;padding:4px 12px;border-radius:999px;font-style:normal !important;
  font-size:12px !important;color:#bfdbfe !important;border:1px solid rgba(191,219,254,.5);}
.bca-hero p a{color:#bfdbfe !important;}

/* language switch */
.bca-topbar{justify-content:flex-end;margin-bottom:12px;}
.bca-lang{background:#ffffff;border:1px solid var(--bca-line);border-radius:12px;padding:8px 12px;}
.bca-lang label{font-size:13px !important;color:var(--bca-muted) !important;}

/* panels */
.bca-panel{background:var(--bca-surface) !important;border:1px solid var(--bca-line) !important;border-radius:18px !important;
  padding:20px !important;box-shadow:0 8px 22px rgba(15,27,45,.05) !important;}
.bca-panel > *{margin-bottom:12px !important;}
.bca-panel .bca-panel{padding:0 !important;box-shadow:none !important;}

/* result card */
.bca-card{background:#ffffff;border:1px solid var(--bca-line);border-radius:16px;padding:20px 22px;margin-bottom:14px;}
.bca-card-head{font-size:11.5px;letter-spacing:.09em;text-transform:uppercase;color:var(--bca-muted);font-weight:600;margin-bottom:10px;}
.bca-card-name{font-size:26px;font-weight:700;line-height:1.2;color:var(--bca-ink);}
.bca-card-conf{font-size:34px;font-weight:700;line-height:1.1;margin-top:6px;color:var(--bca-acc);}
.bca-card-cap{font-size:13px;color:var(--bca-muted);margin-top:6px;line-height:1.5;}
.bca-card-note{font-size:12.5px;color:var(--bca-muted);margin-top:10px;padding-top:8px;line-height:1.55;border-top:1px solid #e3e8f0;}
.bca-ok{border-left:5px solid var(--bca-acc);background:linear-gradient(180deg,#f5f9ff,#ffffff);}
.bca-warn{border-left:5px solid var(--bca-amber);background:linear-gradient(180deg,#fffbeb,#ffffff);}
.bca-warn .bca-card-conf{color:var(--bca-amber);}
.bca-mute{border-left:5px solid #cbd5e1;background:#ffffff;}
.bca-mute .bca-card-name{font-size:19px;color:#475569;}
.bca-bar{height:9px;border-radius:999px;background:#eef3fa;overflow:hidden;margin-top:14px;}
.bca-bar span{display:block;height:100%;border-radius:999px;background:linear-gradient(90deg,#60a5fa,#1d4ed8);}

/* chips */
.bca-chips{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:#ffffff;border:1px solid var(--bca-line);
  border-radius:16px;padding:14px 18px;margin-bottom:14px;}
.bca-chips-label{font-size:11.5px;letter-spacing:.09em;text-transform:uppercase;color:var(--bca-muted);font-weight:600;margin-right:6px;}
.bca-chip{background:var(--bca-acc-soft);color:var(--bca-acc);border:1px solid #c7d9f8;border-radius:999px;
  padding:6px 14px;font-size:13px;font-weight:600;}
.bca-chip-flag{background:var(--bca-amber-soft);color:var(--bca-amber);border-color:#fcd34d;}
.bca-chip-idle{background:#f4f7fb;color:var(--bca-muted);border-color:var(--bca-line);font-weight:500;}

/* note strip */
.bca-note{background:#f8fafc !important;border:1px dashed #d8e3f0 !important;border-radius:14px !important;
  padding:12px 16px !important;font-size:13.5px !important;color:#334155 !important;}
.bca-note p{margin:0 !important;}

/* buttons and tabs */
.bca-btn{background:linear-gradient(135deg,#1d4ed8,#2563eb) !important;color:#ffffff !important;border:none !important;
  border-radius:12px !important;font-weight:600 !important;padding:12px 20px !important;
  box-shadow:0 8px 18px rgba(29,78,216,.22) !important;}
.bca-btn:hover{filter:brightness(1.07);}
.bca-tabs button[role="tab"]{font-weight:600 !important;padding:10px 14px !important;}
.bca-tabs button[role="tab"][aria-selected="true"]{color:var(--bca-acc) !important;}
.bca-cam img,.bca-upload img{border-radius:12px !important;}
footer{display:none !important;}
"""
HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700'
    '&family=Noto+Sans+Arabic:wght@400;600;700&display=swap" rel="stylesheet">'
)
FORCE_LIGHT = """() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.href = u.href; }
}"""
theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "sans-serif"])
kw = dict(theme=theme, css=CSS, js=FORCE_LIGHT, head=HEAD)
GRADIO_MAJOR = 4
try:
    GRADIO_MAJOR = int(str(gr.__version__).split(".")[0])
except Exception:
    pass
if GRADIO_MAJOR >= 6:
    blocks = gr.Blocks(title="Blood Cell Analyzer")      # Gradio 6 wants these at launch()
    launch_kw = kw
else:
    try:
        blocks = gr.Blocks(title="Blood Cell Analyzer", **kw)
        launch_kw = {}
    except TypeError:                                   # older Gradio only takes styling at launch()
        blocks = gr.Blocks(title="Blood Cell Analyzer")
        launch_kw = kw

en = T["en"]
with blocks as demo:
    with gr.Row(elem_classes=["bca-topbar"]):
        lang_radio = gr.Radio(list(LCODE), value="English", show_label=False, elem_classes=["bca-lang"])
    title = gr.Markdown(en["title"], elem_classes=["bca-hero"])
    default_model = list(MODEL_FILES)[0]
    with gr.Tabs(elem_classes=["bca-tabs"]):
        with gr.Tab("Single cell · خلية واحدة"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes=["bca-panel"]):
                    inp1 = gr.Image(type="numpy", label=en["upload"], elem_classes=["bca-upload"])
                    model1 = gr.Radio(list(MODEL_FILES), value=default_model, label=en["model"])
                    note_m1 = gr.Markdown(en["model_note"], elem_classes=["bca-note"])
                    btn1 = gr.Button(en["analyze"], variant="primary", elem_classes=["bca-btn"])
                with gr.Column(scale=6, elem_classes=["bca-panel"]):
                    verdict = gr.HTML(result_card("idle", "en"))
                    note1 = gr.Markdown(elem_classes=["bca-note"])
                    out_label = gr.Label(num_top_classes=len(CLASSES), label=en["pred"])
                    cam_out = gr.Image(label=en["cam"], interactive=False, elem_classes=["bca-cam"])
                    explain = gr.Markdown(en["explain"], elem_classes=["bca-note"])
                    pdf1 = gr.File(label=en["pdf"], interactive=False)
            btn1.click(analyze_single, [inp1, model1, lang_radio], [verdict, out_label, cam_out, note1, pdf1])
            examples = HERE / "examples"
            if examples.exists():
                files = sorted(str(p) for p in examples.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            else:                      # no examples/ folder, so pick the class-prefixed images beside app.py
                files = sorted(str(p) for p in HERE.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                               and p.stem.rsplit("_", 1)[0].upper() in CLASSES)
            if files:
                gr.Examples(files, inputs=inp1)
        with gr.Tab("Blood smear · شريحة دم"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes=["bca-panel"]):
                    inp2 = gr.Image(type="numpy", label=en["smear_upload"], elem_classes=["bca-upload"])
                    model2 = gr.Radio(list(MODEL_FILES), value=default_model, label=en["model"])
                    note_m2 = gr.Markdown(en["model_note"], elem_classes=["bca-note"])
                    size = gr.Slider(0.05, 1.0, value=0.20, step=0.05, label=en["size"])
                    btn2 = gr.Button(en["detect"], variant="primary", elem_classes=["bca-btn"])
                with gr.Column(scale=6, elem_classes=["bca-panel"]):
                    chips = gr.HTML(count_chips({}, "en"))
                    summary = gr.Markdown(elem_classes=["bca-note"])
                    ann_out = gr.Image(label=en["annotated"], interactive=False, elem_classes=["bca-cam"])
                    table = gr.Dataframe(headers=["#", "Class · النوع", "Confidence · الثقة"], interactive=False, label=en["table"])
                    pdf2 = gr.File(label=en["pdf"], interactive=False)
            btn2.click(analyze_smear, [inp2, model2, size, lang_radio], [ann_out, table, chips, summary, pdf2])
        with gr.Tab("Model metrics · تقييم الموديل"):
            gr.Markdown("**Holdout results (TEST copy, reported once after selection on validation) · نتائج بيانات الاختبار**")
            csv = HERE / "model_comparison.csv"
            if csv.exists():
                df = pd.read_csv(csv)
                num = df.select_dtypes("number").columns
                df[num] = df[num].round(4)
                gr.Dataframe(value=df, interactive=False, label="Model comparison · مقارنة الموديلات")
            else:
                gr.Markdown("`model_comparison.csv` not found next to app.py.")
            for fname, lab in [("confusion_matrices.png", "Confusion matrices · مصفوفة الالتباس"),
                               ("roc_curves.png", "ROC curves · منحنيات ROC"),
                               ("training_curves.png", "Training curves · منحنيات التدريب")]:
                if (HERE / fname).exists():
                    gr.Image(str(HERE / fname), label=lab, interactive=False)
            raabin_note = gr.Markdown(en["raabin_block"], elem_classes=["bca-note"])
        with gr.Tab("About · عن المشروع"):
            about = gr.Markdown(en["about"])

    LANG_MAP = [
        (title, "title", "value"), (about, "about", "value"),
        (inp1, "upload", "label"), (model1, "model", "label"), (note_m1, "model_note", "value"),
        (btn1, "analyze", "value"), (explain, "explain", "value"),
        (out_label, "pred", "label"), (cam_out, "cam", "label"), (pdf1, "pdf", "label"),
        (inp2, "smear_upload", "label"), (model2, "model", "label"), (note_m2, "model_note", "value"),
        (size, "size", "label"),
        (btn2, "detect", "value"), (ann_out, "annotated", "label"), (table, "table", "label"), (pdf2, "pdf", "label"),
        (raabin_note, "raabin_block", "value"),
    ]
    def set_lang(lang_name):
        lang = LCODE[lang_name]
        out = [gr.update(**{attr: (rtl_block(T[lang][key], lang) if key in ("title", "about", "raabin_block") else T[lang][key])})
               for _, key, attr in LANG_MAP]
        out += [gr.update(value=result_card("idle", lang)), gr.update(value=count_chips({}, lang))]
        return out
    lang_radio.change(set_lang, lang_radio, [c for c, _, _ in LANG_MAP] + [verdict, chips])

demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(share=SHARE, **launch_kw)
