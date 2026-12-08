# أدوات إعداد البيانات

هذه الأدوات تدعم إنشاء وتجهيز عينات الأرقام المكتوبة يدويًا، بالإضافة إلى تصدير MADBase وإنشاء manifest للصور المتوفرة محليًا.

## إنشاء ورقة كتابة

استخدم نسخة الطباعة الجاهزة من `assets/writing_sheet.pdf`. إن أردت إعادة إنشائها في بيئة Linux مثل Google Colab:

```bash
python make_sheets.py --out ../../assets/writing_sheet.png
```

## قصّ صور الأوراق

سمّ الصور بحيث يبدأ اسم الملف بمعرّف الكاتب، مثل `w01_sheet1.jpg`. تأكد من ظهور المربعات السوداء الأربع وعدم وجود ظل قوي. من هذا المجلد شغّل:

```bash
python crop_sheet.py --input ../../scans --out ../../data/dataset/team
```

افحص المجلدات `../../data/dataset/team_debug/` و`../../data/dataset/team/` بصريًا بعد القص. لا تستخدم عينات غير واضحة أو ذات تصنيف غير مؤكد.

## تصدير MADBase

يتطلب اتصالًا بالإنترنت:

```bash
python export_madbase.py --out ../../data/dataset/mad
```

يفترض أن تكون مكتبة `datasets` وPillow مثبتتين. راجع صورة `mad_label_check.png` الناتجة وتأكد من مطابقة كل رقم لتصنيفه.

## إنشاء manifest

بعد توفر مجلدات الصور:

```bash
python build_manifest.py --root ../../data/dataset
```

ينشئ هذا الأمر `manifest.csv` وملف توثيق بعدّ الصور. يجب فحص الأعداد والتصنيفات قبل تسليم البيانات إلى التدريب.
