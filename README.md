# 🪞 AI-Powered Real-Time Virtual Fitting Room
### مشروع غرفة قياس الملابس الافتراضية الذكية بالذكاء الاصطناعي
> **Course:** ELE 261 - Image Processing | **Faculty of Engineering, New Ismailia National University**

---

## 💡 فكرة المشروع ببساطة (Project Overview)
المشروع عبارة عن **مرآة ذكية تفاعلية (Virtual Mirror) تعمل بالكامل على جهاز اللابتوب**:
يقف المستخدم أمام **كاميرا اللابتوب المدمجة** (أو يلتقط/يرفع صورة)، ويختار قطعة الملابس من الكتالوج (أو يرفع صورة لبس مخصصة)، فيتعرف النظام على نقاط جسمه، يعزل الشخص والوجه واليدين عن الملابس، ويلبّسه القطعة بمحاذاة دقيقة وانحناء طبيعي في الوقت الفعلي على **شاشة اللابتوب**.

> **ملاحظة معمارية:** تم إلغاء البروجيكتور وأي عتاد خارجي؛ المشروع أصبح **برنامجاً مستقلاً (Standalone Software)** يعمل 100% بكاميرا اللابتوب وشاشة اللابتوب لضمان سهولة وسرعة التشغيل في المناقشة.

---

## 👥 تقسيم المهام وحالة الموديولات (5 أعضاء)

| العضو | المجلد | الدور والمسؤولية | الحالة |
| :--- | :--- | :--- | :--- |
| **1. يوسف** | [`01_Computer_Vision/`](./01_Computer_Vision/) | **كاميرا اللابتوب وتتبع الجسم**: التقاط فيديو اللابتوب، قلب الإطار كمرآة، استخراج 33 نقطة للجسم (Pose)، وتنعيم الحركة (EMA / One-Euro). | ✅ مكتمل ومختبر |
| **2. محمد متولي** | [`02_Image_Processing/`](./02_Image_Processing/) | **معالجة الصورة والعزل**: ضبط الإضاءة (CLAHE)، العزل متعدد الفئات (MediaPipe Multiclass/Binary)، حماية الوجه والشعر واليدين (`preserve_mask`)، وتوليد قناع الملابس (`agnostic_mask`). | ✅ مكتمل ومختبر |
| **3. محمد علاء** | [`03_AI_Models/`](./03_AI_Models/) | **موديلات الذكاء الاصطناعي**: تكامل موديل **CatVTON Diffusion** (مع Fallback تلقائي على CPU)، أبحاث مقارنة الموديلات، وحساب مقاييس الجودة (PSNR / SSIM). | ✅ مكتمل ومختبر |
| **4. نبيل (Leader)** | [`04_Virtual_TryOn/`](./04_Virtual_TryOn/) | **محرك التلبيس والتكامل الرئيسي**: تحميل وعزل الملابس (بما في ذلك إزالة الموديل البشري من صور الكتالوج)، محاذاة الجسم، التشويه الهندسي (TPS / Perspective / Affine)، الإضاءة والتظليل ثلاثي الأبعاد، الدمج مع حماية الوجه واليدين، وربط كل الموديولات في `TryOnEngine`. | ✅ مكتمل ومختبر |
| **5. نور** | [`05_Frontend_Backend/`](./05_Frontend_Backend/) | **الواجهة والعرض على اللابتوب**: واجهة التطبيق التفاعلية (`frontend/app.py` بـ Streamlit)، تصفح وبحث الكتالوج، Live Mirror، والباك إند والأوامر الصوتية. | 🟡 الواجهة مكتملة / الباك إند قيد الاستكمال |

---

## 🔄 مسار تدفق البيانات (End-to-End Pipeline)

```text
[كاميرا اللابتوب / صورة مرفوعة]
       │
       ▼
1. 01_Computer_Vision (يوسف)
   - التقاط الإطار + قلب المرآة + استخراج نقاط الجسم (PoseLandmarker) + تنعيم الحركة.
       │
       ▼
2. 02_Image_Processing (محمد متولي)
   - Letterbox (512x512) + عزل الشخص + حماية الوجه/الشعر/اليدين (preserve_mask) + Agnostic Mask.
       │
       ▼
3. 04_Virtual_TryOn (نبيل)  ◄── أو وضع التوليد الاختياري: 03_AI_Models (محمد علاء)
   - قصّ وعزل قطعة الملابس + محاذاة الكتفين والخصر (مع تقدير تلقائي للخصر في اللقطات القريبة)
   - تشويه هندسي (TPS / Perspective / Affine) + مطابقة الإضاءة + تظليل أسطواني 3D
   - دمج مع حماية الوجه واليدين + استرجاع الدقة الأصلية (1280×720) بدون تشويه أبعاد.
       │
       ▼
4. 05_Frontend_Backend (نور)
   - عرض النتيجة لايف في واجهة Streamlit مع الكتالوج، معاينة الـ Pose Skeleton، وتحميل النتيجة PNG.
```

---

## 📁 هيكل المستودع (Repository Layout)

```text
AI-Virtual-Fitting-Room/
├── README.md                  # دليل المشروع الرئيسي
├── run.py                     # مشغّل بضغطة واحدة (واجهة الويب / كاميرا OpenCV / تجربة صورة)
├── requirements.txt           # المكتبات المطلوبة للمشروع
├── 01_Computer_Vision/        # شغل يوسف (كاميرا اللابتوب وتتبع وضعية الجسم)
├── 02_Image_Processing/       # شغل محمد متولي (العزل وتوليد الأقنعة + download_models.py)
├── 03_AI_Models/              # شغل محمد علاء (CatVTON + مقاييس PSNR/SSIM + نوتبوك البحث)
├── 04_Virtual_TryOn/          # شغل نبيل (محرك التلبيس الكامل وربط البايبلاين)
├── 05_Frontend_Backend/       # شغل نور (واجهة Streamlit + مجلد backend)
├── Dataset/                   # بيانات الكتالوج (Catalog metadata & instructions)
├── Models/pretrained/         # موديلات MediaPipe المحمّلة محلياً (مُستثناة من Git)
├── Tests/                     # اختبارات الوحدة والتكامل والنظام الكامل (Unit / Integration / System)
├── Hardware/                  # متطلبات اللابتوب والكاميرا
└── Documentation/             # التقارير والتوثيق البحثي
```

---

## 🚀 كيفية التجهيز والتشغيل (Quick Start)

### 1. تثبيت المكتبات (يُفضّل بيئة Python 3.10–3.12)
```bash
pip install -r requirements.txt
```

### 2. تحميل موديلات MediaPipe المطلوبة محلياً (مرة واحدة فقط)
```bash
python 02_Image_Processing/download_models.py
```
*(يقوم تلقائياً بتحميل `selfie_segmenter.tflite` و `selfie_multiclass_256x256.tflite` و `pose_landmarker_full.task` داخل `Models/pretrained/`).*

### 3. تشغيل المشروع (3 طرق سهلة عبر `run.py`)
```bash
# 1) تشغيل واجهة الويب الكاملة (Streamlit Virtual Fitting Room) على http://localhost:8501
python run.py

# 2) تشغيل المرآة اللايف مباشرة عبر نافذة OpenCV (بدون متصفح — اضغط Q للإغلاق)
python run.py --webcam

# 3) تجربة سريعة على صورة شخصية + صورة قطعة ملابس من سطر الأوامر
python run.py --photo person.jpg --garment shirt.jpg --out result.png
```

> **ملاحظة حول أوضاع التشغيل والأداء:**
> - **`Fast Real-Time Warp (04)` (الوضع الافتراضي والمُوصى به للابتوب):** يعمل بسلاسة في الوقت الفعلي على أي معالج CPU (بدون الحاجة لكارت شاشة كبير) ويجمع بين Pose + TPS Warping + 3D Shading + Occlusion.
> - **`AI Model (03_AI_Models)` (CatVTON Diffusion):** يتطلب كارت شاشة **≥8 GB VRAM** (مثل NVIDIA T4 على Google Colab). على الأجهزة ذات 4 GB VRAM أو CPU، ينتقل تلقائياً للوضع الأساسي (`baseline`) لتجنب أخطاء الذاكرة (OOM).

---

## 🧪 تشغيل الاختبارات الآلية (Automated Tests)

لتشغيل جميع اختبارات الوحدات والتكامل والنظام الكامل عبر الموديولات الأربعة:

```bash
pytest 01_Computer_Vision/tests 02_Image_Processing/tests 03_AI_Models/tests 04_Virtual_TryOn/tests Tests -v
```
