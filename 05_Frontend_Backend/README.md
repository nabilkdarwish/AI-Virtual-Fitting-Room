# 💻 05_Frontend_Backend — (مسؤولية: نور)

أهلاً يا نور! في هذا الجزء أنتِ مسؤولة عن **واجهة المستخدم، المساعد الصوتي، وتجربة العرض على اللابتوب**:
تحويل كل أكواد معالجة الصور وموديلات الذكاء الاصطناعي إلى تطبيق تفاعلي جذاب يفتح على شاشة اللابتوب، يعرض الكاميرا كمرآة ذكية وبجانبها كتالوج الملابس، مع دعم التحكم الصوتي من مايكروفون اللابتوب.

> **تحديث الخطة:** تم إلغاء البروجيكتور وأي شاشات خارجية؛ التطبيق أصبح يعمل مباشرة على **شاشة اللابتوب** إما كواجهة متكاملة أو بوضع ملء الشاشة (Fullscreen Mirror Mode).

---

## 🎯 وظيفتك باختصار
1. تشغيل خادم **FastAPI** الموحد لعرض البث المباشر (MJPEG + WebSocket) وواجهات الـ REST الكاملة.
2. تفعيل تصفح وبحث الكتالوج (`Men`, `Women`, `Boys`, `Girls`) مع دعم رفع قطع ملابس وصور شخصية مخصصة.
3. بناء محرك **ترشيح الأزياء الشخصي (Personalized Fashion Recommendations)** لاقتراح القطع والأطقم المتناسقة لونياً وشخصياً.
4. تفعيل الأوامر الصوتية ثنائية اللغة (عربي مصري + إنجليزي) عبر المايكروفون والباك إند.
5. دعم أوضاع العرض المتعددة على شاشة اللابتوب (`mirror`, `split`, `side_by_side`, `hologram` ووضع `fullscreen`).
6. ربط الباك إند والواجهة مباشرة بمحرك التلبيس [`04_Virtual_TryOn.VirtualTryOnEngine`](../04_Virtual_TryOn/tryon_engine.py).

---

## 📂 ملفات الموديول:

### 1. في مجلد الواجهة (`frontend/`):
- `index.html`, `src/app.js`, `src/services/api.js`, `src/services/voice.js`, `src/styles/app.css`: واجهة الويب التفاعلية.

### 2. في مجلد الباك إند (`backend/`):
- `main.py`: نقطة انطلاق خادم FastAPI وCORS وتقديم الملفات الثابتة.
- `api_routes.py`: مسارات الكتالوج، الجلسة، رفع الصور والملابس المخصصة، الترشيحات، اللقطات، البث المباشر، وWebSocket.
- `stream_service.py`: خدمة الكاميرا والصور الثابتة والمرفوعة والمربوطة مباشرة بـ `VirtualTryOnEngine`.
- `recommendation_engine.py`: محرك ترشيح الملابس والأطقم الشخصية بناءً على تناغم الألوان والمناسبة و`body_profile`.
- `websocket_manager.py`: إدارة الاتصال المباشر لبث حالة الجلسة ومقاييس الأداء اللحظية.
- `session_manager.py`: إدارة حالة الجلسة النشطة (`Top + Bottom`), أوضاع العرض، والفلاتر.
- `voice_controller.py`: مترجم الأوامر الصوتية بالعربي المصري والإنجليزي مع مطابقة حدود الكلمات.
- `display_controller.py`: إدارة أوضاع العرض وحفظ/حذف لقطات الـ Lookbook.
- `application_config.py`: إعدادات السيرفر والكاميرا والمسارات.

---

## 📥 المدخلات والمخرجات:
- **المدخل لك:** الإطار النهائي الملبس من محرك **نبيل** (`04_Virtual_TryOn`).
- **المخرج منك:**
  - واجهة المستخدم التفاعلية المعروضة للمستخدم وللدكتور على شاشة اللابتوب.
  - إرسال معرف القطعة المختارة (Selected Garment ID) لمحرك **نبيل** لتطبيق التلبيس.

---

## 🛠️ أهم المكتبات والتقنيات المستخدمة:
- **Backend:** `FastAPI`, `Uvicorn`, `WebSockets`, `Pydantic`, `OpenCV` (بث MJPEG مباشر بدون Base64، وإدارة جلسة وطقم كامل `Top + Bottom`).
- **Frontend:** واجهة ويب نظيفة بتصميم متجر ملابس حديث (`index.html`, `src/styles/app.css`, `src/app.js`, `src/services/api.js`, `src/services/voice.js`) بدون تعقيد build خارجي.
- **Voice Control:** دعم أوامر صوتية بالعربي والإنجليزي (مثل `Next`, `Pants`, `Boys`, `Split`, `Snapshot`, `بنطلون`, `مقارنة`, `صور`).

---

## ✅ حالة التنفيذ والتشغيل المباشر (Backend مكتمل وجاهز للاختبار)

- ✅ `backend/application_config.py`: إعدادات السيرفر والكاميرا والمسارات.
- ✅ `backend/session_manager.py`: إدارة جلسة المستخدم والطقم النشط (`Top + Bottom`) وفلاتر الكتالوج و`body_profile`.
- ✅ `backend/display_controller.py`: أوضاع عرض شاشة اللابتوب (بما فيها `hologram`) وحفظ وحذف لقطات Lookbook.
- ✅ `backend/recommendation_engine.py`: محرك ترشيح الملابس والأطقم الشخصية وتناغم الألوان واستخراج ألوان قطع الاستوديو تلقائياً.
- ✅ `backend/voice_controller.py`: مترجم الأوامر الصوتية (إنجليزي + عربي مصري) مع أوامر الترشيح والهولوجرام.
- ✅ `backend/websocket_manager.py`: بث فوري للحالة ومقاييس الأداء (`FPS / Latency / VRAM`).
- ✅ `backend/stream_service.py`: خدمة بث الكاميرا والصور الثابتة ورفع الصور الشخصية والملابس المخصصة المربوطة بـ `04_Virtual_TryOn.VirtualTryOnEngine`.
- ✅ `backend/api_routes.py` & `backend/main.py`: واجهات REST + MJPEG Stream + WebSocket + Swagger Docs (`/docs`).
- ✅ `run_app.py` & `../run.py`: تشغيل بضغطة واحدة (**Run ▶️**) — يدعم `--docs` لاختبار الـ APIs و`--check` للتحقق التلقائي!

### ▶️ طريقة التشغيل والاختبار:
```bash
# تشغيل الباك إند وفتح صفحة Swagger UI (/docs) لاختبار كل الـ APIs قبل الفرونت:
python run.py --docs

# أو التحقق الآلي من الباك إند والموديلات والترشيحات:
python run.py --check
```

### 🧪 تشغيل الاختبارات:
```bash
pytest 05_Frontend_Backend/backend/tests -v
```
