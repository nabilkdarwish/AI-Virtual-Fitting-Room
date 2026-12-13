# 🧥 04_Virtual_TryOn — (مسؤولية: نبيل — Team Leader)

أهلاً يا نبيل! هذا هو **محرك المشروع الرئيسي ومكان تجميع السحر كله (Integration & Virtual Try-On Core)**:
مسؤوليتك هنا هي أخذ نقاط الجسم من **يوسف**، والأقنعة من **متولي**، وموديل التوليد من **علاء**، وتطبيق التشويه الهندسي (Warping) على قطعة الملابس عشان تاخد مقاس جسم الشخص بالضبط، ودمجها بسلاسة فوق الفيديو.

---

## 🎯 وظيفتك باختصار
1. تحميل صورة قطعة الملابس المختارة من الكتالوج (قميص، تيشيرت، فستان).
2. محاذاة أبعاد الملابس مع أبعاد ومفاصل الشخص (أكتاف، صدر، خصر).
3. تطبيق التشويه الهندسي (Thin Plate Spline - TPS Warping أو Affine Transform) لتعديل زوايا القماش مع حركة الشخص.
4. دمج الطقم الجديد فوق صورة المستخدم الأصلية (Alpha Compositing & Seamless Blending) دون إخفاء اليدين أو الرقبة.
5. توفير مسار سريع (Real-Time Warping) ليعمل الفيديو لايف 30 FPS مع إمكانية استدعاء موديل **محمد علاء** لتوليد الدقة العالية عند الحاجة.
6. تسليم الصورة المركبة النهائية لـ **نور** لعرضها في الشاشة.

---

## 📂 ملفاتك والمطلوب كتابته في كل ملف:

1. `garment_loader.py`:
   - قراءة صورة الملابس من الكتالوج وعزل خلفيتها (RGBA مع قناة ألفا شفافة).
2. `garment_alignment.py`:
   - حساب المسافة بين الكتفين ونسبة التكبير/التصغير (Scaling & Rotation) لتطابق حجم المستخدم.
3. `garment_warping.py`:
   - تحريك نقاط زوايا الملابس لتلتف حول الصدر والجذع بدقة (TPS Warping).
4. `tryon_engine.py`:
   - المحرك المركزي: يستقبل مخرجات الجميع، ويقرر متى يعرض المحاكاة السريعة ومتى يستدعي موديل الـ AI.
5. `rendering.py`:
   - تعديل الإضاءة والظلال على قطعة الملابس لتتطابق مع إضاءة الغرفة التي يقف فيها الشخص.
6. `compositor.py`:
   - دمج طبقة الملابس الجديدة فوق الشخص مع استخدام الماسك للتأكد من ظهور الأيدي والشعر فوق الملابس وليس خلفها.
7. `tryon_config.py`:
   - معاملات التحجيم والمحاذاة وإعدادات الدمج.

---

## 📥 المدخلات والمخرجات:
- **المدخل لك:**
  - نقاط مفاصل الجسم من **يوسف** (`01_Computer_Vision`).
  - ماسك تفريغ الملابس وصورة الشخص المعزولة من **محمد متولي** (`02_Image_Processing`).
  - موديل الـ VTON من **محمد علاء** (`03_AI_Models`).
  - اختيار المستخدم لقطعة الملابس من **نور** (`05_Frontend_Backend`).
- **المخرج منك لـ نور:**
  - `final_tryon_frame`: الإطار النهائي الملبس بجودة عالية وجاهز للعرض المباشر.

---

## 🛠️ المكتبات المستخدمة:
- `opencv-python`: التشويه الهندسي، الدمج، واستعادة الدقة الأصلية.
- `numpy` و `scipy`: حسابات مصفوفات التحويل والـ Thin Plate Spline (TPS).
- `pillow`: تحميل الصور ومعالجة اتجاه EXIF.

---

## ✅ حالة التنفيذ والتشغيل

### ✅ المرحلة الكاملة (100% مكتمل ومربوط بـ `01_CV` + `02_IP` + `03_AI_Models`)
- ✅ `tryon_config.py`: إعدادات التحجيم والمحاذاة والتشويه الهندسي وفلاتر الحشمة والدمج بدقة الكاميرا الأصلية.
- ✅ `garment_loader.py`: تحميل كتالوج الملابس (`HD_Studio` + `Men/Women/Boys/Girls` + بناطيل + ملابس شتوي وأطفال)، عزل الخلفية (`RGBA`)، وتقسيم القطع تلقائيًا لـ 3 أجزاء مفصلية (`torso + 2 sleeves` أو `pelvis + 2 legs`).
- ✅ `garment_alignment.py`: محاذاة مفصلية تتبع حركة الذراعين والرجلين في أي وضع مع `Deadband + Adaptive EMA` لمنع الرعشة.
- ✅ `garment_warping.py`: تشويه هندسي بـ 3 أوضاع (`tps`, `perspective`, `affine`) مع ROI-bounded 3-part TPS warp بدون حواف سوداء.
- ✅ `ai_handoff.py`: واجهة التسليم القياسية لموديول **محمد علاء (`03_AI_Models`)**.
- ✅ `rendering.py`: تحسين تفاصيل القماش بعد الـ AI، مسار Geometric Fallback سريع بدون GPU، ودعم تلبيس **طقم كامل (تيشرت + بنطلون معًا)**.
- ✅ `compositor.py`: فك الـ Letterbox padding والدمج السلس بدقة الكاميرا الأصلية (`640×480` / HD) بدون شرائط سوداء، مع 3 أوضاع عرض (`mirror`, `split`, `side_by_side`).
- ✅ `tryon_engine.py`: المحرك الموحّد **`VirtualTryOnEngine`** (Async `02_IP` + `01_CV` + `03_AI_Models` + `04_TryOn`) جاهز مباشرة لموديول **نور (`05_Frontend_Backend`)**.
- ✅ `run_tryon_demo.py`: ملف تشغيل مباشر من زرار **Run ▶️** لتجربة المرآة الكاملة لايف!

### 🔗 واجهة التشغيل المباشر لـ نور (`05_Frontend_Backend`)

```python
import importlib

tryon = importlib.import_module("04_Virtual_TryOn")

with tryon.VirtualTryOnEngine(device="auto") as engine:
    # تلبيس قطعة واحدة أو طقم كامل (Top + Bottom معًا)
    out = engine.process_frame(
        frame_bgr,
        top_id="HDM_W01",
        bottom_id="HDM_B01",     # أو None لو قطعة واحدة بس
        live_mode=True,
        use_ai=True,
        view_mode="mirror",      # "mirror" | "split" | "side_by_side"
    )
    final_frame_bgr = out.output_bgr  # نفس أبعاد الكاميرا الأصلية بدون شرائط سوداء!
```

### 🔗 واجهة الاستلام القياسية لـ محمد علاء (`03_AI_Models`)

```python
import importlib

cv_mod = importlib.import_module("01_Computer_Vision")
tryon = importlib.import_module("04_Virtual_TryOn")

# 1. استلام مخرج يوسف (FrameResult) + اختيار قطعة ملابس من الكتالوج (مثلاً "HDM001" أو مسار صورة)
#    الدالة تشغل 02_Image_Processing تلقائياً (أو تقبل ip_output لو شغّلته قبلها) وترجع كل شيء جاهز:
ai_inputs = tryon.prepare_inputs_for_ai_models(
    garment="HDM001",              # product_id أو Path أو ndarray
    frame_or_cv_result=cv_result,  # مخرج يوسف مباشرة (أو فريم RGB + keypoints_dict)
    warp_mode="tps",               # "tps" | "perspective" | "affine"
)

# المخرجات الجاهزة لموديل الـ AI داخل ai_inputs:
# - من نبيل (04_Virtual_TryOn) + يوسف (01_Computer_Vision):
#     ai_inputs["aligned_garment_rgb"]    -> (512, 512, 3) uint8 RGB قطعة الملابس المحاذاة والمطوّعة
#     ai_inputs["aligned_garment_rgba"]   -> (512, 512, 4) uint8 RGBA
#     ai_inputs["aligned_garment_mask"]   -> (512, 512) uint8 0/255
#     ai_inputs["garment_rgb"]            -> صورة القطعة المسطحة المعزولة (لموديلات مثل IDM-VTON / CatVTON)
#     ai_inputs["garment_mask"]           -> ماسك القطعة المسطحة
#     ai_inputs["keypoints_resized"]      -> نقاط الجسم في إحداثيات 512x512
#     ai_inputs["keypoints_normalized"]   -> نقاط الجسم مطبّعة [0..1]
#     ai_inputs["torso_anchors"]          -> الكتفين، الصدر، الوسط، الوركين، زاوية الميل
# - من محمد متولي (02_Image_Processing):
#     ai_inputs["person_image"]           -> (512, 512, 3) RGB
#     ai_inputs["agnostic_image"]         -> (512, 512, 3) RGB
#     ai_inputs["clothing_mask"]          -> (512, 512) uint8 0/255
#     ai_inputs["preserve_mask"]          -> (512, 512) uint8 0/255
```

- تشغيل اختبارات الموديول والربط الكامل مع `01` و`02` و`03`:
```bash
pytest 04_Virtual_TryOn/tests -v
```

- تشغيل المرآة الكاملة لايف مباشرة (أو من زرار **Run ▶️** في VS Code):
```bash
python 04_Virtual_TryOn/run_tryon_demo.py
```
