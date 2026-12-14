# حالة الكتالوج

| المجموعة | عدد الصور | الوصف |
|---|---:|---|
| الكتالوج الأساسي | 3,307 | ملابس معزولة، منسقة حسب الفئة والجنس |
| HD Studio | 61 | قطع ملابس استوديو معزولة مسبقًا |
| **الإجمالي** | **3,368** | الصور المتاحة للتطبيق |

## الملفات

- `Catalog/catalog_metadata.csv` يحتوي سجلات الملابس الأساسية فقط.
- `Catalog/catalog_metadata.json` هو مصدر بيانات الكتالوج الذي يستخدمه التطبيق.
- `Catalog/HD_Studio/hd_studio_catalog.json` يفهرس صور HD الـ61 المتاحة فعليًا.
- جميع مسارات الصور المشار إليها في ملفات JSON تنتهي بـ`.png` وتشير إلى ملفات موجودة في `Catalog/`.

## المعالجة والحفظ

تم عزل الملابس من صور المنتجات باستخدام نموذج SegFormer Clothes Parser. الصور التي لم ينتج عنها قناع موثوق لم تُضم إلى الكتالوج المعزول إلا إذا كانت صورة منتج معزولة أصلًا على خلفية بيضاء. جرى حفظ مجموعة المصدر الكاملة محليًا خارج `Dataset/` في `.dataset-originals/`؛ لا تدخل ملفات المصدر الخام في هذا الكوميت.

المصادر: [Fashion Product Images Small](https://huggingface.co/datasets/ashraq/fashion-product-images-small)، [SegFormer Clothes Parser](https://huggingface.co/mattmdjaga/segformer_b2_clothes).
