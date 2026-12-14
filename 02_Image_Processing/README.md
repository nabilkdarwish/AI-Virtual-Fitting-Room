# 🎨 02_Image_Processing — (مسؤولية: محمد متولي)

أهلاً يا متولي! في هذا الجزء أنت مسؤول عن **قلب معالجة الصور الرقمية**:
تجهيز الصورة، عزل جسم الإنسان، وتحديد قناع (Mask) للملابس الحالية للشخص عشان نفرغ مكان التيشيرت أو القميص الجديد بدون المساس بالوجه أو الرقبة أو اليدين.

---

## ⚠️ متطلبات مهمة قبل التشغيل (للفريق كله)
1. **نسخة بايثون المطلوبة:** **Python 3.10 – 3.12** (متوافقة مع `01_Computer_Vision` وبقية وحدات المشروع).
2. **نسخة `mediapipe` الموحدة مع `01_Computer_Vision`:** `mediapipe>=0.10.0` و`numpy>=1.24.0` — متوافقة مع كل من MediaPipe Tasks API (`PoseLandmarker` عند يوسف و`ImageSegmenter` هنا) وإصدارات MediaPipe Legacy.
3. **تحميل ملفات الموديلات (`.tflite`):** هذه الملفات مستبعدة من GitHub عبر `.gitignore`؛ يجب تشغيل سكريبت التحميل مرة واحدة بعد عمل `git pull`:
   ```powershell
   python 02_Image_Processing\download_models.py
   ```
   أو تحميلهما يدوياً داخل `Models/pretrained/`:
   - [`selfie_segmenter.tflite`](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite)
   - [`selfie_multiclass_256x256.tflite`](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite)

---

## 🎯 وظيفتك باختصار
1. تحسين جودة الإطار القادم من الكاميرا وضبط الإضاءة والتباين.
2. عزل الشخص (Human Segmentation) عن خلفية المكان.
3. تحديد منطقة الملابس الحالية وعمل قناع تفريغ (Clothing-Agnostic Mask).
4. تنعيم حواف القناع (Feathering / Morphological operations) عشان لما نركب الملابس ميبقاش فيه حواف حادة مشوهة.
5. تسليم القناع المعزول لـ **نبيل** و **محمد علاء**.

---

## 📂 هيكل الملفات المنفذة:

1. `image_processing_config.py`: إعدادات الأبعاد المستهدفة، نوى الفلاتر، عتبات العزل، ومسارات الموديلات (`Models/pretrained/`).
2. `preprocessing.py`: توحيد الأبعاد مع الحفاظ على النسب (`resize_with_padding`)، تقليل الضوضاء (`Bilateral` / `Gaussian`)، تحسين الإضاءة (`CLAHE` على قناة `L`)، ودعم تلقائي لصيغ `keypoints_dict` (tuples أو `LandmarkPoint` من `01_Computer_Vision` أو dict).
3. `human_segmentation.py`: عزل الشخص عبر `MediaPipe Tasks ImageSegmenter` (`selfie_multiclass_256x256.tflite` و`selfie_segmenter.tflite`) بالإضافة لطرق المقارنة الكلاسيكية (`GrabCut`, `Otsu`).
4. `body_parsing.py`: تقسيم أجزاء الجسم (الرأس والرقبة، الجذع، الذراعين واليدين) لحماية الوجه والجلد من التغطية.
5. `clothing_segmentation.py`: عزل قطعة الملابس العلوية الحالية بدقة مع طرح مناطق الجلد والوجه.
6. `image_enhancement.py`: العمليات المورفولوجية (`Opening`, `Closing`, `Dilation`, `Erosion`) وتنعيم الحواف (`feather_mask_edges`).
7. `mask_generation.py`: إنشاء `clothing_agnostic_image` وتوفير الدالة الموحدة `process_frame(frame, keypoints_dict)` و`ImageProcessingPipeline`.
8. `download_models.py`: تحميل أوزان `.tflite` تلقائياً داخل `Models/pretrained/`.
9. `evaluate_experiments.py`: سكريبت التجارب العلمية لحساب مقاييس `PSNR`, `SSIM`, `IoU`, `Dice Score`, `Accuracy` وزمن التنفيذ وتوليد صور المقارنة داخل `experiments/`.

> **قابلية إعادة إنتاج النتائج:** ملف `experiments/metrics_summary.json` يسجل تقييمًا على 8 عينات. مجموعة الصور والأقنعة المرجعية المطابقة لهذه النتائج غير موجودة كاملة في نسخة `Dataset/Samples` الحالية؛ لذلك اعتبروا الأرقام المحفوظة نتائج تاريخية، ولا تستخدموها كتقييم قابل لإعادة الإنتاج قبل استعادة العينات والأقنعة نفسها.
10. `run_custom_images.py`: سكريبت تشغيل سريع لاختبار أي مجلد صور محفوظة لديك (`--input-dir`) وتوليد لوحات المقارنة والماسكات وتقارير `CSV/JSON`.
11. `__init__.py`: تصدير الواجهة الرسمية الموحّدة لكل المراحل الخمس لسهولة الربط مع الفريق.
12. `tests/`: اختبارات الوحدة والتكامل (`test_preprocessing.py`, `test_segmentation.py`).

---

## 🔗 واجهة الربط الموحدة للفريق (Standardized 5-Stage API)

لاستدعاء وحدة المعالجة من أي مجلد آخر (`03_AI_Models` عند علاء أو `04_Virtual_TryOn` عند نبيل):

```python
import importlib

ip = importlib.import_module("02_Image_Processing")

# 0. الربط المباشر مع 01_Computer_Vision (يوسف)
cv_mod = importlib.import_module("01_Computer_Vision")
# عبر (frame, keypoints_dict) من to_handoff_tuple() أو مباشرة عبر process_cv_result(cv_res):
# frame_rgb, keypoints_dict = cv_res.to_handoff_tuple()
# out = ip.process_cv_result(cv_res, catalog_clothing_type="Tops")

# 1. تحسين الإطار وضبط الإضاءة والتباين
enhanced, kp, info = ip.enhance_camera_frame(frame_rgb, keypoints_dict)

# 2. عزل الشخص عن الخلفية
seg = ip.isolate_person_from_background(enhanced)

# 3 & 4. تحديد الملابس + تنعيم الماسك + قناع التفريغ الكامل
out = ip.generate_clothing_agnostic_mask(frame_rgb, keypoints_dict)
refined_mask, alpha = ip.refine_and_feather_mask(out["clothing_mask"])

# 5. تسليم الحزمة المخصّصة لـ علاء (03_AI_Models) ونبيل (04_Virtual_TryOn)
ai_payload = ip.deliver_to_ai_models(frame_rgb, keypoints_dict, catalog_clothing_type="Tops")
tryon_payload = ip.deliver_to_virtual_tryon(frame_rgb, keypoints_dict, catalog_clothing_type="Tops")
```

| المهمة المطلوبة | الدوال المنظّمة المعتمدة | الملف |
|---|---|---|
| 1. تحسين جودة الإطار والإضاءة | `enhance_camera_frame` / `adjust_lighting_and_contrast` / `denoise_image` | `preprocessing.py` |
| 2. عزل الشخص عن الخلفية | `isolate_person_from_background` / `segment_human` | `human_segmentation.py` |
| 3. تحديد الملابس وقناع التفريغ | `detect_clothing_region` / `generate_clothing_agnostic_mask` | `clothing_segmentation.py` & `mask_generation.py` |
| 4. تنعيم حواف الماسك والمورفولوجي | `refine_and_feather_mask` / `refine_mask_morphology` / `feather_mask_edges` | `image_enhancement.py` |
| 5. تسليم القناع لـ نبيل وعلاء | `deliver_to_ai_models` / `deliver_to_virtual_tryon` / `format_payload_for_*` | `mask_generation.py` & `__init__.py` |

---

## 📥 عقد المدخلات والمخرجات (Interface Contract)

- **المدخل من `01_Computer_Vision` (يوسف) و`05_Frontend_Backend` (نور):**
  - `frame`: مصفوفة `np.ndarray` بصيغة `RGB` (`uint8`, `(H, W, 3)`).
  - `keypoints_dict`: قاموس إحداثيات المفاصل (اختياري؛ يقبل `(x, y)` tuples، أو كائنات `LandmarkPoint` من `01_Computer_Vision`، أو مخرجات `to_dict()`).
  - `target_part`: الجزء المطلوب تفعيل القناع عليه (`"auto"`, `"upper"`, `"lower"`, `"full"`).
  - `garment_mode`: نمط الطقم (`"auto"` لاكتشاف قطعة واحدة vs قطعتين تلقائياً، أو `"one_piece"`, `"two_piece"`).
- **المخرج إلى `04_Virtual_TryOn` (نبيل) و`03_AI_Models` (علاء) عبر `process_frame()`:**
  - `processed_frame`: الصورة المحسّنة والموحّدة الأبعاد.
  - `person_mask` / `person_alpha`: قناع الشخص عن الخلفية.
  - `clothing_mask` / `agnostic_mask` / `clothing_agnostic_image`: القناع والصورة المفرغة النشطة (عند اكتشاف **قطعة واحدة / فستان** يتفعّل تلقائياً على القطعة كاملة؛ أما في حالة **القطعتين** فلا يُطبق القناع الكامل أبداً ويُطبّق قناع الجزء العلوي أو السفلي فقط منعاً للتداخل).
  - `upper_clothing_mask` / `upper_agnostic_image`: قناع وصورة الجزء العلوي فقط.
  - `lower_clothing_mask` / `lower_agnostic_image`: قناع وصورة الجزء السفلي فقط.
  - `full_clothing_mask` / `full_agnostic_image`: قناع وصورة القطعة الواحدة (يكون فارغاً عند الطقم المكوّن من قطعتين لمنع تداخل العلوي مع السفلي).
  - `preserve_mask`: قناع حماية الوجه والشعر والرقبة واليدين والجلد المكشوف والأحذية (بدون أي تداخل مع لون البشرة).
  - `garment_structure` (`"one_piece"`, `"two_piece"`, `"upper_only"`)، `waist_split_y`، و`body_profile` (تقدير مقاس وبنية الجسم للرجال والنساء والشباب والأطفال).

---

## 🚀 التشغيل والاختبار محلياً

```powershell
# 1. إنشاء وتفعيل البيئة الافتراضية باستخدام Python 3.11
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. تثبيت المكتبات
pip install -r 02_Image_Processing\requirements.txt

# 3. تحميل موديلات MediaPipe (.tflite)
python 02_Image_Processing\download_models.py

# 4. تشغيل الاختبارات
pytest 02_Image_Processing\tests -v

# 5. تشغيل التجارب العلمية وحساب المقاييس وتوليد الصور المقارنة
python 02_Image_Processing\evaluate_experiments.py

# 6. اختبار مجموعة صور محفوظة لديك في أي مجلد وتوليد لوحة مقارنة لكل صورة
python 02_Image_Processing\run_custom_images.py --input-dir "C:\path\to\your\images" --save-masks
```

---

## 🛠️ أهم المكتبات المستخدمة:
- `opencv-python`: للعمليات المورفولوجية والفلترة ومعالجة البكسل وGrabCut.
- `mediapipe>=0.10.0`: عبر `ImageSegmenter` (`selfie_multiclass_256x256.tflite` / `selfie_segmenter.tflite`) ومتوافق بالكامل مع `01_Computer_Vision` (`PoseLandmarker` Tasks API و`mp.solutions.pose`).
- `albumentations` / `scikit-image`: لحساب المقاييس العلمية (`PSNR`, `SSIM`) والتحسينات.
- `pytest` & `matplotlib`: للاختبارات الآلية ورسم نتائج التجارب.
