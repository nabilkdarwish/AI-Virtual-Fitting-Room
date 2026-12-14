# 🧠 03_AI_Models — (مسؤولية: محمد علاء)

أهلاً يا محمد يا علاء! هذا الجزء مسؤول عن **الجانب البحثي ونماذج الذكاء الاصطناعي (AI Research & VTON Models)**:
دراسة ومقارنة موديلات القياس الافتراضي (Virtual Try-On) وفقاً لقيود كارت الشاشة والزمن الحقيقي، تحميل وتشغيل الموديل المختار بـ **FP16 على الـ GPU** مع حماية الذاكرة والتحويل التلقائي للـ **CPU**، وحساب المقاييس العلمية (`PSNR`, `SSIM`, `Perceptual Distance`, `Preserve PSNR`, `Latency`, `VRAM`)، وتسليم المخرج النهائي لـ **نبيل (`04_Virtual_TryOn`)**.

---

## 📂 هيكل الملفات المنفذة (7 ملفات رئيسية + حزمة الربط والاختبارات):

1. `model_config.py`: إعدادات الجهاز (`auto` / `cuda` / `cpu`)، دقة `FP16`، عتبة حماية الـ VRAM، ومسار أوزان الموديل (`Models/checkpoints/tryon_refiner_best.pt`).
2. `model_research.py`: مقارنة بحثية ومعمارية بين (`IDM-VTON`, `CatVTON`, `VITON-HD`, `SD-1.5 Inpainting`, و`TryOnRefinerUNet`) وفحص التوافق الفعلي مع كارت الشاشة المحلي وتوليد تقارير `JSON/Markdown`.
3. `model_interface.py`: العقد البرمجي الموحّد (`BaseVTONModel`, `TryOnInferenceRequest`, `TryOnInferenceResult`) الذي يسمح بتبديل أي موديل VTON دون تعديل سطر واحد في `04_Virtual_TryOn` أو `05_Frontend_Backend`.
4. `model_loader.py`: معمارية `TryOnRefinerUNet` (Residual GroupNorm + SE-Attention Composition U-Net، 1.69M معلمة، 6.51 MB) وتحميل الأوزان المدربة بدقة (`strict=True`) على الـ GPU أو CPU.
5. `model_manager.py`: مراقبة استهلاك الـ GPU VRAM لحظياً (`get_vram_snapshot`) والتحويل التلقائي للـ CPU (`fallback_to_cpu`) في حالة نقص الذاكرة أو حدوث `CUDA OOM`.
6. `model_inference.py`: محرك الاستدلال (`TryOnRefinerVTONModel` و`run_vton_inference`) بتسريع `FP16 Autocast` مع دمج يحافظ على ألوان وتفاصيل القطعة في فضاء `CIE LAB` وحماية كاملة للوجه والشعر واليدين والخلفية (`preserve_mask`).
7. `model_evaluation.py`: سكريبت التقييم العلمي لحساب مقاييس `PSNR`, `SSIM`, `Perceptual Distance`, `Preserve-Zone PSNR`, `Illumination ΔL` ومقارنة زمن `GPU FP16` مقابل `CPU` وتوليد صور العرض والمخططات داخل `experiments/`.
8. `__init__.py` & `tests/test_ai_models.py`: التصدير الموحّد واختبارات الوحدة والتكامل الكامل مع `01_Computer_Vision` و`02_Image_Processing` و`04_Virtual_TryOn`.

---

## 🔗 واجهة الربط المباشر مع نبيل (`04_Virtual_TryOn`)

```python
import importlib

tryon = importlib.import_module("04_Virtual_TryOn")
ai_models = importlib.import_module("03_AI_Models")

# 1. استلام حزمة المدخلات الموحدة من 01 + 02 + 04
ai_inputs = tryon.prepare_inputs_for_ai_models(
    garment="HDM001",
    frame_or_cv_result=cv_result,
    warp_mode="tps",
)

# 2. تشغيل موديل الـ AI (GPU FP16 تلقائياً مع Fallback للـ CPU)
ai_result = ai_models.run_vton_inference(ai_inputs)

# المخرج الجاهز لـ نبيل (04_Virtual_TryOn):
# - ai_result.tryon_image        -> (512, 512, 3) uint8 RGB الصورة بعد التلبيس والتظليل الواقعي
# - ai_result.rendered_layer_rgb -> طبقة التوليد العصبية للثنيات والإضاءة
# - ai_result.composition_mask   -> قناع الدمج المتعلَّم (float32 [0..1])
# - ai_result.effective_alpha    -> قناع التطبيق النهائي المحمي بـ preserve_mask
# - ai_result.device_used, ai_result.precision_used, ai_result.latency_ms, ai_result.peak_vram_mb
```

---

## 🚀 التشغيل والاختبار محلياً

```bash
# 1. تشغيل اختبارات الوحدة والتكامل (مع 01 + 02 + 04)
pytest 03_AI_Models/tests -v

# 2. تشغيل التقييم العلمي الكامل وتوليد صور المقارنة والمخططات داخل experiments/
python 03_AI_Models/model_evaluation.py
```

مقاييس `PSNR/SSIM` المحسوبة مقابل صورة الشخص الأصلية تقيس الحفاظ على الصورة أو مناطقها، ولا تثبت وحدها جودة قطعة الملابس الجديدة. لتقييم جودة الـtry-on استخدموا صورًا مرجعية للنتيجة المطلوبة أو اعرضوا المقاييس كـproxy مع توضيح ذلك.
