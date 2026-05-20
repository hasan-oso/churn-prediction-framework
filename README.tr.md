# Sektörler Arası Müşteri Kaybı Tahmini
### Çok Aşamalı Bir Veri Madenciliği Çerçevesi

**Diller:** [English](README.md) · **Türkçe** · [العربية](README.ar.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/Lisans-MIT-green.svg)](LICENSE)
[![Durum](https://img.shields.io/badge/Durum-Akademik-success.svg)]()

---

## Genel Bakış

Bu araştırma projesi müşteri kaybı (churn) problemini sadece *"kim ayrılacak?"* sorusuyla sınırlı tutmuyor; *"neden ayrılıyorlar?"*, *"gizli müşteri profilleri nelerdir?"* ve *"veri bizi yanıltıyor mu?"* sorularını da yanıtlamayı amaçlıyor. Mevcut literatürün büyük çoğunluğu doğrudan sınıflandırma modeline atlıyor; bu çalışma ise **denetimsiz** ve **denetimli** öğrenmeyi birleştirerek altı aşamalı bir pipeline kuruyor ve sonuçları istatistiksel paradoks analiziyle doğruluyor.

Çerçevenin genellenebilirliğini test etmek için **iki farklı sektör** üzerinde — telekomünikasyon ve bankacılık — uygulandı.

---

## İçindekiler

- [Metodoloji](#metodoloji)
- [Veri Setleri](#veri-setleri)
- [Proje Yapısı](#proje-yapısı)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Temel Sonuçlar](#temel-sonuçlar)
- [Teknik Vurgular](#teknik-vurgular)
- [Atıf](#atıf)
- [Lisans](#lisans)
- [Yazar](#yazar)

---

## Metodoloji

Pipeline altı ardışık aşamadan oluşur:

| Aşama | Adım | Teknikler |
|:-----:|------|-----------|
| **1** | Veri yükleme ve ön işleme | `LabelEncoder`, `StandardScaler`, eksik değer yönetimi |
| **2** | Kümeleme analizi | **K-Means++** vs **DBSCAN** (Silhouette karşılaştırması) |
| **3** | Birliktelik kuralları | **FP-Growth** (Support, Confidence, Lift) |
| **4** | Anomali tespiti | **LOF** (Local Outlier Factor) |
| **5** | Sınıflandırma ve karşılaştırma | Lojistik Regresyon, Karar Ağacı, Naive Bayes, Random Forest, **AdaBoost**, SVM (RBF) — **SMOTE** + Stratified 5-Fold CV ile |
| **6** | Doğrulama ve görselleştirme | **Simpson Paradoksu** analizi, Karmaşıklık Matrisi, Öznitelik Önemi |

Denetimsiz aşamalar (2–4) üç yeni öznitelik üretir — `cluster_id`, `matches_churn_rule` ve `lof_score` — ve bu öznitelikler orijinal veriye eklenir. Sınıflandırma aşaması ardından bu **öznitelik zenginleştirmesinin** F1-Skoru'nu iyileştirip iyileştirmediğini ölçer.

---

## Veri Setleri

| Veri Seti | Satır | Sütun | Hedef | Kaynak |
|-----------|------:|------:|-------|--------|
| IBM Telco Customer Churn | 7.043 | 21 | `Churn` | Kaggle |
| Bank Customer Churn | 10.000 | 14 | `churn` / `Exited` | Kaggle |

Detaylar için [`data/README.md`](data/README.md) dosyasına bakın.

---

## Proje Yapısı

```
Veri_Madenciligi_Projesi/
├── data/                       # Ham CSV veri setleri
│   ├── Bank Customer Churn Prediction.csv
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── README.md
├── notebooks/
│   └── Musteri_Kaybi_Projesi.ipynb   # Ana analiz (6 aşamalı pipeline)
├── docs/
│   ├── Musteri_Kaybi_Projesi.pdf     # Proje raporu
│   ├── Musteri_Kaybi_Projesi_Yedek.pdf
│   └── images/                       # Sonuç grafikleri
├── src/                        # Yeniden kullanılabilir Python modülleri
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

---

## Kurulum

### 1. Depoyu klonlayın

```bash
git clone https://github.com/HasanOso/Veri_Madenciligi_Projesi.git
cd Veri_Madenciligi_Projesi
```

### 2. Sanal ortam oluşturun (önerilen)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Bağımlılıkları kurun

```bash
pip install -r requirements.txt
```

---

## Kullanım

Jupyter'i başlatın ve notebook'u baştan sona çalıştırın:

```bash
jupyter notebook notebooks/Musteri_Kaybi_Projesi.ipynb
```

Veya komut satırından tüm hücreleri çalıştırın:

```bash
jupyter nbconvert --to notebook --execute notebooks/Musteri_Kaybi_Projesi.ipynb
```

---

## Temel Sonuçlar

### Kümeleme (Silhouette Skoru)

| Sektör | K-Means++ (k=3) | DBSCAN |
|--------|----------------:|-------:|
| Telekom | 0.1725 | Yetersiz küme |
| Bankacılık | 0.5910 | Yetersiz küme |

Her iki sektörde de DBSCAN anlamlı küme oluşturamadı — yüksek boyutluluk sorunu (curse of dimensionality) nedeniyle Öklid mesafesi anlamını yitirdi. Bu sebeple özellik zenginleştirme için K-Means++ baskın yöntem olarak kullanıldı.

### Birliktelik Kuralları (FP-Growth)

| Sektör | En güçlü churn kuralı | Lift |
|--------|----------------------|------:|
| Telekom | `Fiber optic` + `OnlineSecurity=Hayır` + `TechSupport=Hayır` + `DüşükTenure` → Churn | **2.93** |
| Bankacılık | `Cinsiyet=Kadın` + `Yaş=ÇokYüksek` → Exited | **2.46** |

### Sınıflandırma — F1-Skoru (Orijinal vs Zenginleştirilmiş)

| Model | Telekom (Orj) | Telekom (Zengin) | Banka (Orj) | Banka (Zengin) |
|-------|--------------:|-----------------:|------------:|---------------:|
| LogReg (Baseline) | 0.6261 | 0.6213 | 0.4845 | 0.4841 |
| Karar Ağacı | 0.5102 | 0.4995 | 0.5093 | 0.4963 |
| Naive Bayes | 0.6093 | 0.6067 | 0.4103 | **0.4221** |
| Random Forest | 0.5792 | 0.5765 | 0.5790 | 0.5647 |
| **AdaBoost** | 0.6265 | **0.6309** | 0.5804 | **0.5839** |
| SVM (RBF) | 0.6133 | **0.6181** | 0.2948 | 0.2948 |

**Dürüst bulgu:** Özellik zenginleştirme F1'i evrensel olarak artırmadı. Beklenen +%8–12 kazanç gerçekleşmedi; yalnızca AdaBoost ve SVM tutarlı (küçük) pozitif kazanç gösterdi. Bu anlamlı bir negatif sonuçtur — üretilen özellikler her zaman fayda sağlamaz, değerleri büyük ölçüde altta yatan modele bağlıdır.

### Simpson Paradoksu

Tüm veride `MonthlyCharges` ve `Churn` arasındaki genel korelasyon pozitif çıkmasına rağmen, `InternetService` türüne göre yapılan **alt grup analizinde** ilişki DSL müşterilerinde belirgin şekilde zayıflıyor. Bu bulgu, tek bir fiyatlandırma stratejisinin tüm müşteri segmentlerine uygulanmaması gerektiğini gösteriyor.

---

## Teknik Vurgular

- **SMOTE yalnızca eğitim foldlarına uygulandı** — test setine bulaşma yok, veri sızıntısı yok.
- **Stratified 5-Fold Çapraz Doğrulama** her bölünmede churn oranını koruyor.
- `cross_validate` içinde Windows multiprocessing-spawn hatasından kaçınmak için bilinçli olarak `n_jobs=1` kullanıldı.
- Sürekli değişkenler `qcut` içindeki çift kenar hatasından kaçınmak için `pd.qcut(rank(method='first'))` ile binlendi.
- Yeniden üretilebilirlik için tüm deneyler `random_state=42` ile çekirdeklendi.

---

## Atıf

Bu çalışmayı akademik araştırmada kullanırsanız [`CITATION.cff`](CITATION.cff) aracılığıyla atıfta bulunun:

```bibtex
@misc{oso2026churn,
  author       = {Hasan Oso},
  title        = {Sektörler Arası Müşteri Kaybı Tahmininde Çok Aşamalı Veri Madenciliği Çerçevesi},
  year         = {2026},
  howpublished = {\url{https://github.com/HasanOso/Veri_Madenciligi_Projesi}},
  note         = {Veri Madenciliği Ders Projesi}
}
```

---

## Lisans

Bu proje MIT Lisansı altında lisanslanmıştır — detaylar için [LICENSE](LICENSE) dosyasına bakın.

---

## Yazar

**Hasan Oso** — Öğrenci No: 230212925
*Veri Madenciliği Ders Projesi*

GitHub: [@HasanOso](https://github.com/HasanOso)
