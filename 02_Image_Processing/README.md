# 🎨 02_Image_Processing — (مسؤولية: محمد متولي)

أهلاً يا متولي! في هذا الجزء أنت مسؤول عن **قلب معالجة الصور الرقمية**:
تجهيز الصورة، عزل جسم الإنسان، وتحديد قناع (Mask) للملابس الحالية للشخص عشان نفرغ مكان التيشيرت أو القميص الجديد بدون المساس بالوجه أو الرقبة أو اليدين.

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
2. `preprocessing.py`: توحيد الأبعاد مع الحفاظ على النسب (`resize_with_padding`)، تقليل الضوضاء (`Bilateral` / `Gaussian`)، وتحسين الإضاءة (`CLAHE` على قناة `L`).
3. `human_segmentation.py`: عزل الشخص عبر `MediaPipe Tasks ImageSegmenter` (`selfie_multiclass_256x256.tflite` و`selfie_segmenter.tflite`) بالإضافة لطرق المقارنة الكلاسيكية (`GrabCut`, `Otsu`).
4. `body_parsing.py`: تقسيم أجزاء الجسم (الرأس والرقبة، الجذع، الذراعين واليدين) لحماية الوجه والجلد من التغطية.
5. `clothing_segmentation.py`: عزل قطعة الملابس العلوية الحالية بدقة مع طرح مناطق الجلد والوجه.
6. `image_enhancement.py`: العمليات المورفولوجية (`Opening`, `Closing`, `Dilation`, `Erosion`) وتنعيم الحواف (`feather_mask_edges`).
7. `mask_generation.py`: إنشاء `clothing_agnostic_image` وتوفير الدالة الموحدة `process_frame(frame, keypoints_dict)` و`ImageProcessingPipeline`.
8. `evaluate_experiments.py`: سكريبت التجارب العلمية لحساب مقاييس `PSNR`, `SSIM`, `IoU`, `Dice Score`, `Accuracy` وزمن التنفيذ وتوليد صور المقارنة داخل `experiments/`.
9. `tests/`: اختبارات الوحدة والتكامل (`test_preprocessing.py`, `test_segmentation.py`).

---

## 📥 عقد المدخلات والمخرجات (Interface Contract)

- **المدخل من `01_Computer_Vision` (يوسف):**
  - `frame`: مصفوفة `np.ndarray` بصيغة `RGB` (`uint8`, `(H, W, 3)`).
  - `keypoints_dict`: قاموس إحداثيات المفاصل (اختياري، مثل `left_shoulder`, `right_shoulder`, `left_elbow`, `right_elbow`, `left_wrist`, `right_wrist`, `left_hip`, `right_hip`).
- **المخرج إلى `04_Virtual_TryOn` (نبيل) و`03_AI_Models` (علاء) عبر `process_frame()`:**
  - `processed_frame`: الصورة المحسّنة والموحّدة الأبعاد.
  - `person_mask`: قناع ثنائي للشخص (`uint8` `0/255`).
  - `person_alpha`: قناع ناعم الحواف (`float32` `0..1`).
  - `clothing_mask`: قناع الملابس الحالية (`uint8` `0/255`).
  - `preserve_mask`: قناع حماية الوجه والرقبة واليدين.
  - `body_parse_map`: خريطة أجزاء الجسم الرقمية.
  - `agnostic_mask` / `agnostic_alpha`: قناع منطقة التلبيس المفرغة.
  - `clothing_agnostic_image`: صورة الشخص المفرغة وجاهزة للتلبيس.

---

## 🚀 التشغيل والاختبار محلياً

```powershell
# 1. تفعيل البيئة الافتراضية (Python 3.11)
.\.venv\Scripts\Activate.ps1

# 2. تثبيت المكتبات
pip install -r 02_Image_Processing\requirements.txt

# 3. تشغيل الاختبارات
pytest 02_Image_Processing\tests -v

# 4. تشغيل التجارب العلمية وحساب المقاييس وتوليد الصور المقارنة
python 02_Image_Processing\evaluate_experiments.py
```

---

## 🛠️ أهم المكتبات المستخدمة:
- `opencv-python`: للعمليات المورفولوجية والفلترة ومعالجة البكسل وGrabCut.
- `mediapipe`: عبر `ImageSegmenter` (`selfie_multiclass_256x256.tflite` / `selfie_segmenter.tflite`).
- `albumentations` / `scikit-image`: لحساب المقاييس العلمية (`PSNR`, `SSIM`) والتحسينات.
- `pytest` & `matplotlib`: للاختبارات الآلية ورسم نتائج التجارب.
