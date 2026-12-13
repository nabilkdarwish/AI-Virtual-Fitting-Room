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

### المرحلة الحالية (جاهزة الآن لبدء شغل محمد علاء في `03_AI_Models`)
- ✅ `tryon_config.py`: إعدادات التحجيم والمحاذاة والتشويه الهندسي وفلاتر الحشمة للكتالوج.
- ✅ `garment_loader.py`: تحميل كتالوج الملابس الكامل (`HD_Studio` + `Men/Women/Boys/Girls`) مع استبعاد الملابس الداخلية/غير اللائقة، وعزل خلفية القطعة (`RGBA`) واستخراج 12 نقطة تحكم تشريحية.
- ✅ `garment_alignment.py`: محاذاة القطعة تلقائياً مع نقاط جسم يوسف (`01_Computer_Vision`) ومتولي (`02_Image_Processing`)، مع دعم اللقطة الكاملة ولقطة كاميرا اللاب القريبة (`hips_estimated=True`) ومنع الالتواء عند عكس المرآة.
- ✅ `garment_warping.py`: تشويه هندسي بـ 3 أوضاع (`tps`, `perspective`, `affine`) بدون حواف سوداء (Premultiplied Alpha).
- ✅ `ai_handoff.py` & `__init__.py`: دالة موحدة تسلم **محمد علاء (`03_AI_Models`)** كل المدخلات المطلوبة في خطوة واحدة!

### 🔗 واجهة الاستلام الجاهزة لـ محمد علاء (`03_AI_Models`)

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

- تشغيل اختبارات الموديول والربط مع `01` و`02`:
```bash
pytest 04_Virtual_TryOn/tests -v
```

*(الخطوة التالية بعد استلام `03_AI_Models`: إضافة `rendering.py` و`compositor.py` و`tryon_engine.py` لدمج الإخراج النهائي مع `05_Frontend_Backend`.)*
