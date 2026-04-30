# NUSANTARA INVEST INTELLIGENCE SYSTEM (NIIS)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/Datathon-2026-orange.svg" alt="Datathon">
</p>

---

## 📋 Deskripsi Sistem

**NUSANTARA INVEST INTELLIGENCE SYSTEM (NIIS)** merupakan sistem berbasis Artificial Intelligence yang dirancang untuk mendukung pengambilan keputusan investasi secara akurat, cepat, dan berbasis data di Kabupaten Penajam Paser Utara sebagai wilayah penyangga Ibu Kota Nusantara.

Sistem ini mengintegrasikan analisis spasial dan machine learning dalam satu pipeline terstruktur untuk mengolah data **Rencana Detail Tata Ruang (RDTR)** dan **Point of Interest (POI)**. NIIS mampu mengklasifikasikan **1.042 bentuk lahan** ke dalam kategori potensi investasi (rendah, sedang, tinggi), menghitung tingkat aksesibilitas terhadap **118 titik infrastruktur strategis**, serta menghasilkan skor komposit berbasis model probabilistik dan pembobotan spasial.

Hasil analisis disajikan melalui peta interaktif yang memuat informasi kategori investasi, skor, serta ketentuan teknis seperti KDB, KLB, KDH, dan luas zona. Dengan pendekatan ini, NIIS mentransformasikan proses analisis investasi yang sebelumnya manual dan terfragmentasi menjadi sistem terintegrasi yang efisien, terukur, dan transparan. Sistem ini tidak hanya mempermudah investor dalam mengidentifikasi lokasi strategis, tetapi juga mendukung pemerintah dalam mengarahkan investasi agar selaras dengan rencana tata ruang dan prioritas pembangunan wilayah.

---

## 🎯 Fitur Utama

| Fitur | Deskripsi |
|-------|-----------|
| **Klasifikasi 3 Kategori** | Rendah, Sedang, Tinggi |
| **Analisis POI** | 118 titik infrastruktur strategis |
| **Skor Komposit** | Probabilistic + Spasial weighting |
| **Peta Interaktif** | Folium-based visualization |
| **Info Regulasi** | KDB, KLB, KDH, KTB per zona |
| **Model ML** | XGBoost + RandomForest |

---

## 🏗️ Arsitektur MVP OOP

```
niis/
├── data/                    # Dataset (RDTR + POI)
│   ├── final.csv           # 1.042 zones RDTR data
│   ├── poi.csv             # 118 POI infrastruktur
│   └── rdtr-data/          # Raw shapefile data
├── src/                    # Source code modular
│   ├── config.py           # Configuration terpusat
│   ├── models/             # Data structures
│   │   ├── rdtr_data.py    # RDTR zone model
│   │   ├── poi_data.py     # POI data model
│   │   ├── model_data.py   # Trained models
│   │   └── ranking_data.py # Ranking results
│   ├── services/           # Business logic
│   │   ├── data_loader.py         # Data loading
│   │   ├── data_cleaning.py       # Data cleaning
│   │   ├── feature_engineering.py # POI features
│   │   ├── model_service.py       # ML + joblib
│   │   └── ranking_service.py     # Ranking calculation
│   ├── presenters/        # Output formatting
│   │   ├── visualization_presenter.py # Charts
│   │   └── map_presenter.py       # Interactive map
│   └── utils/
│       └── persistence.py  # Joblib utilities
├── models/                 # Saved models (.pkl)
├── output/                 # Generated outputs
├── main.py                 # Entry point
└── README.md
```

---

## 🚀 Cara Menjalankan

### Prerequisites
```bash
pip install numpy pandas geopandas matplotlib seaborn scikit-learn xgboost folium joblib shapely
```

### Pipeline Modes

```bash
# Full pipeline (training + visualization + map)
python main.py

# Load existing model
python main.py --load-model ./models/investment_model_latest.pkl

# Training only (skip visualizations)
python main.py --train-only
```

---

## 📊 Pipeline Flow

```
┌─────────────────┐
│  Data Loading   │ ← 1.042 zones + 118 POI
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Data Cleaning  │ ← Missing values, geometry
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│  Feature Engineering    │ ← POI distance, density, accessibility
└────────┬────────────────┘
         │
         ▼
┌─────────────────────┐
│  SKOR Adjustment    │ ← SKOR_adjusted = SKORTOTALL + poi_bonus
└────────┬────────────┘
         │
         ▼
┌─────────────────┐
│  Model Training │ ← XGBoost + RandomForest
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Ranking Score  │ ← prob×0.5 + SKOR×0.3 + POI×0.2
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  Output Generation                   │
│  ✅ Visualizations (.png)            │
│  ✅ Interactive Map (.html)          │
│  ✅ Ranking CSV                      │
│  ✅ Trained Model (.pkl)              │
└─────────────────────────────────────┘
```

---

## 📁 Output Files

| File | Deskripsi |
|------|----------|
| `01_eda_skor_distribution.png` | Distribusi SKOR investasi |
| `02_eda_zona_distribution.png` | Distribusi zona RDTR |
| `03_eda_poi_distribution.png` | Distribusi kategori POI |
| `04_kategori_comparison.png` | Kategori original vs adjusted |
| `05_confusion_matrix.png` | Confusion matrix model |
| `06_feature_importance.png` | Feature importance |
| `feature_importance.csv` | Feature ranking |
| `investment_ranking.csv` | Full ranking + info regulasi |
| `investment_map.html` | Interactive map (Folium) |
| `investment_model_latest.pkl` | Trained model (joblib) |

---

## 📐 Parameter Regulasi Bangunan

| Parameter | Deskripsi | Contoh |
|-----------|-----------|--------|
| **KDB** | Koefisien Dasar Bangunan | 80% |
| **KLB** | Koefisien Lantai Bangunan | 3.20 |
| **KDH** | Koefisien Daerah Hijau | 10% |
| **KTB** | Koefisien Tinggi Bangunan | 40% |
| **KB_est** | Koefisien Bangunan (KDB×KLB) | 2.56 |
| **GFA_est** | Gross Floor Area | 163.840 m² |

---

## 📈 Model Performance

| Metrik | XGBoost | RandomForest |
|--------|---------|--------------|
| Accuracy | ~99.5% | ~99.5% |
| F1-Score | ~0.995 | ~0.995 |
| Precision | ~0.995 | ~0.995 |
| Recall | ~0.995 | ~0.995 |

---

## 🏆 Kategori Investasi

| Kategori | Deskripsi | Threshold |
|----------|-----------|-----------|
| **Tinggi** | Potensi investasi tinggi, prioritas | SKOR > Q67 |
| **Sedang** | Potensi menengah | Q33 < SKOR ≤ Q67 |
| **Rendah** | Potensi rendah | SKOR ≤ Q33 |

---

## 🔧 POI Categories & Weights

| Kategori | Bobot | Deskripsi |
|----------|-------|-----------|
| Bandara | 0.25 | Konektivitas infrastruktur udara |
| Pembangkit Listrik | 0.20 | Energi & utilitas |
| Jaringan Listrik | 0.15 | Ketersediaan listrik |
| Stasiun Kereta | 0.15 | Transportasi publik |
| Hotel & Penginapan | 0.10 | Bisnis & pariwisata |
| Restoran | 0.05 | Amenitas |
| Cafe | 0.05 | Amenitas |
| Rumah Makan | 0.03 | Dining lokal |
| Rumah Sakit | 0.02 | Akses kesehatan |

---

## 💾 Model Persistence

```python
from src.services import ModelService

# Save model
model_svc = ModelService()
model_svc.save_models("investment_model_latest.pkl")

# Load model
model_svc = ModelService()
models = model_svc.load_models("./models/investment_model_latest.pkl")
```

---

## 👥 Author

**Peserta Datathon 2026**

Dataset: RDTR PPU (Zoning) + POI Google Maps Scraped

---

## 📄 License

MIT License