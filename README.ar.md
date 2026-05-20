<div dir="rtl">

# التنبؤ بفقد العملاء عبر القطاعات
### إطار عمل متعدد المراحل لتنقيب البيانات

**اللغات:** [English](README.md) · [Türkçe](README.tr.md) · **العربية**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/%D8%A7%D9%84%D8%AA%D8%B1%D8%AE%D9%8A%D8%B5-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/%D8%A7%D9%84%D8%AD%D8%A7%D9%84%D8%A9-%D8%A3%D9%83%D8%A7%D8%AF%D9%8A%D9%85%D9%8A-success.svg)]()

---

## نظرة عامة

هذا المشروع البحثي يدرس مشكلة فقد العملاء (Customer Churn) دون الاكتفاء بالإجابة عن سؤال *"من سيغادر؟"*، بل يطرح أيضاً: *"لماذا يغادرون؟"*، *"ما هي أنماط العملاء الخفية؟"*، و*"هل البيانات تضللنا؟"*. تتجاوز معظم الأبحاث الموجودة المراحل الاستكشافية وتقفز مباشرة إلى نموذج التصنيف. أما هذا العمل فيقترح **خط أنابيب من ست مراحل** يجمع بين التعلم **غير الخاضع للإشراف** و**الخاضع للإشراف**، ثم يتحقق من نتائجه عبر تحليل المفارقة الإحصائية.

طُبق هذا الإطار على **قطاعين مختلفين** — الاتصالات والمصارف — لاختبار قابليته للتعميم.

---

## جدول المحتويات

- [المنهجية](#المنهجية)
- [مجموعات البيانات](#مجموعات-البيانات)
- [هيكل المشروع](#هيكل-المشروع)
- [التثبيت](#التثبيت)
- [الاستخدام](#الاستخدام)
- [أهم النتائج](#أهم-النتائج)
- [أبرز النقاط التقنية](#أبرز-النقاط-التقنية)
- [الاقتباس](#الاقتباس)
- [الترخيص](#الترخيص)
- [المؤلف](#المؤلف)

---

## المنهجية

يتكون خط الأنابيب من ست مراحل متتابعة:

</div>

| المرحلة | الخطوة | التقنيات |
|:-------:|--------|---------|
| **1** | تحميل البيانات والمعالجة المسبقة | `LabelEncoder`, `StandardScaler`, معالجة القيم الناقصة |
| **2** | تحليل التجميع (Clustering) | **K-Means++** مقابل **DBSCAN** (مقارنة Silhouette) |
| **3** | قواعد الارتباط | **FP-Growth** (Support, Confidence, Lift) |
| **4** | كشف الشذوذ | **LOF** (Local Outlier Factor) |
| **5** | التصنيف والمقارنة | الانحدار اللوجستي، شجرة القرار، Naive Bayes، Random Forest، **AdaBoost**، SVM (RBF) — مع **SMOTE** و Stratified 5-Fold CV |
| **6** | التحقق والتصور البصري | تحليل **مفارقة سيمبسون**، مصفوفة الالتباس، أهمية الخصائص |

<div dir="rtl">

تنتج المراحل غير الخاضعة للإشراف (2–4) ثلاث خصائص جديدة — `cluster_id` و `matches_churn_rule` و `lof_score` — وتُضاف إلى البيانات الأصلية. ثم تقيس مرحلة التصنيف ما إذا كان هذا **الإثراء بالخصائص (Feature Enrichment)** يُحسّن من قيمة F1-Score أم لا.

---

## مجموعات البيانات

</div>

| مجموعة البيانات | السطور | الأعمدة | الهدف | المصدر |
|----------------|------:|-------:|------|--------|
| IBM Telco Customer Churn | 7,043 | 21 | `Churn` | Kaggle |
| Bank Customer Churn | 10,000 | 14 | `churn` / `Exited` | Kaggle |

<div dir="rtl">

راجع [`data/README.md`](data/README.md) للحصول على التفاصيل.

---

## هيكل المشروع

</div>

```
Veri_Madenciligi_Projesi/
├── data/                       # ملفات CSV الخام
│   ├── Bank Customer Churn Prediction.csv
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── README.md
├── notebooks/
│   └── Musteri_Kaybi_Projesi.ipynb   # التحليل الرئيسي (6 مراحل)
├── docs/
│   ├── Musteri_Kaybi_Projesi.pdf     # تقرير المشروع
│   ├── Musteri_Kaybi_Projesi_Yedek.pdf
│   └── images/                       # الرسومات والنتائج
├── src/                        # وحدات Python قابلة لإعادة الاستخدام
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── association.py
│   ├── anomaly.py
│   └── classification.py
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md / README.tr.md / README.ar.md
```

<div dir="rtl">

---

## التثبيت

### 1. استنساخ المستودع

</div>

```bash
git clone https://github.com/HasanOso/Veri_Madenciligi_Projesi.git
cd Veri_Madenciligi_Projesi
```

<div dir="rtl">

### 2. إنشاء بيئة افتراضية (موصى به)

</div>

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

<div dir="rtl">

### 3. تثبيت المتطلبات

</div>

```bash
pip install -r requirements.txt
```

<div dir="rtl">

---

## الاستخدام

شغّل Jupyter وافتح المفكرة:

</div>

```bash
jupyter notebook notebooks/Musteri_Kaybi_Projesi.ipynb
```

<div dir="rtl">

أو نفّذ جميع الخلايا من سطر الأوامر:

</div>

```bash
jupyter nbconvert --to notebook --execute notebooks/Musteri_Kaybi_Projesi.ipynb
```

<div dir="rtl">

---

## أهم النتائج

### التجميع (مقياس Silhouette)

</div>

| القطاع | K-Means++ (k=3) | DBSCAN |
|--------|----------------:|-------:|
| الاتصالات | 0.1725 | كتل غير كافية |
| المصارف | 0.5910 | كتل غير كافية |

<div dir="rtl">

في كلا القطاعين فشل DBSCAN في تكوين كتل ذات معنى بسبب **لعنة الأبعاد** (Curse of Dimensionality) — حيث تفقد مسافة Euclidean معناها في الفضاءات عالية الأبعاد. بناءً على ذلك، أصبح K-Means++ الطريقة المعتمدة في إثراء الخصائص.

### قواعد الارتباط (FP-Growth)

</div>

| القطاع | أقوى قاعدة فقد | Lift |
|--------|----------------|------:|
| الاتصالات | `Fiber optic` + `OnlineSecurity=No` + `TechSupport=No` + `LowTenure` → Churn | **2.93** |
| المصارف | `Female` + `Age=VeryHigh` → Exited | **2.46** |

<div dir="rtl">

### التصنيف — قيمة F1 (الأصلية مقابل المُثرَاة)

</div>

| النموذج | الاتصالات (أصلي) | الاتصالات (مُثرَى) | المصارف (أصلي) | المصارف (مُثرَى) |
|---------|----------------:|------------------:|----------------:|-----------------:|
| LogReg (الأساس) | 0.6261 | 0.6213 | 0.4845 | 0.4841 |
| شجرة القرار | 0.5102 | 0.4995 | 0.5093 | 0.4963 |
| Naive Bayes | 0.6093 | 0.6067 | 0.4103 | **0.4221** |
| Random Forest | 0.5792 | 0.5765 | 0.5790 | 0.5647 |
| **AdaBoost** | 0.6265 | **0.6309** | 0.5804 | **0.5839** |
| SVM (RBF) | 0.6133 | **0.6181** | 0.2948 | 0.2948 |

<div dir="rtl">

**نتيجة صادقة:** لم يحسّن إثراء الخصائص قيمة F1 بشكل شامل. لم يتحقق الكسب المتوقع البالغ +8–12% في معظم النماذج؛ فقط AdaBoost و SVM أظهرا مكاسب إيجابية ثابتة (وإن كانت صغيرة). هذه نتيجة سلبية ذات قيمة علمية — الخصائص المُهندَسة ليست دائماً مفيدة، وقيمتها تعتمد بشدة على النموذج المستخدم.

### مفارقة سيمبسون

الارتباط العام بين `MonthlyCharges` و `Churn` على كامل البيانات إيجابي، لكن **تحليل المجموعات الفرعية** حسب نوع خدمة الإنترنت (`InternetService`) يُظهر أن العلاقة تضعف بشكل ملحوظ لعملاء DSL. هذا الاكتشاف يحذّر من تطبيق استراتيجية تسعير واحدة على جميع شرائح العملاء.

---

## أبرز النقاط التقنية

- **تطبيق SMOTE فقط على بيانات التدريب** — لا يوجد تلوث لبيانات الاختبار، ولا تسريب بيانات.
- **التحقق المتقاطع الطبقي خماسي الطيات (Stratified 5-Fold CV)** يحافظ على نسبة Churn في كل تقسيم.
- استُخدم `n_jobs=1` بشكل متعمد لتجنّب أخطاء multiprocessing-spawn على Windows داخل `cross_validate`.
- تم تقسيم المتغيرات المستمرة باستخدام `pd.qcut(rank(method='first'))` لتجنب أخطاء الحدود المكررة في `qcut`.
- جميع التجارب مزروعة بقيمة `random_state=42` لضمان قابلية إعادة الإنتاج.

---

## الاقتباس

إذا استخدمت هذا العمل في بحث أكاديمي، فالرجاء الاقتباس عبر [`CITATION.cff`](CITATION.cff):

</div>

```bibtex
@misc{oso2026churn,
  author       = {Hasan Oso},
  title        = {Cross-Sector Customer Churn Prediction: A Multi-Stage Data Mining Framework},
  year         = {2026},
  howpublished = {\url{https://github.com/HasanOso/Veri_Madenciligi_Projesi}},
  note         = {Veri Madenciligi (Data Mining) Course Project}
}
```

<div dir="rtl">

---

## الترخيص

هذا المشروع مرخص بموجب ترخيص MIT — راجع ملف [LICENSE](LICENSE) للتفاصيل.

---

## المؤلف

**Hasan Oso** — الرقم الجامعي: 230212925
*مشروع مادة تنقيب البيانات (Veri Madenciliği)*

GitHub: [@HasanOso](https://github.com/HasanOso)

</div>
