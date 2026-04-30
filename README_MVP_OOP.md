# AI-Powered Location Intelligence System — MVP OOP

**Datathon 2026** | Investment Location Ranking for Kabupaten Penajam Paser Utara (IKN Nusantara)

---

## 📋 Overview

Sistem intelligence berbasis machine learning untuk memprediksi dan meranking lokasi investasi di wilayah RDTR PPU dengan mempertimbangkan proximity ke Point of Interest (POI).

### Arsitektur Modular MVP OOP

```
lomba/
├── src/                    # Source code
│   ├── config.py           # Configuration (dataclasses)
│   ├── models/             # Data models
│   │   ├── rdtr_data.py    # RDTR zone data model
│   │   ├── poi_data.py     # POI data model
│   │   ├── model_data.py   # Trained models & metrics
│   │   └── ranking_data.py # Ranking results
│   ├── services/           # Business logic layer
│   │   ├── data_loader.py         # Data loading
│   │   ├── data_cleaning.py       # Data cleaning
│   │   ├── feature_engineering.py # Spatial features
│   │   ├── model_service.py       # ML training + joblib
│   │   └── ranking_service.py     # Ranking calculations
│   ├── presenters/         # Output formatting
│   │   ├── visualization_presenter.py # Charts & plots
│   │   └── map_presenter.py       # Interactive maps
│   └── utils/
│       └── persistence.py  # Joblib save/load utilities
├── main.py                 # Entry point (pipeline)
├── models/                 # Saved models (.pkl)
├── output/                 # Generated outputs
└── README.md
```

---

## 🚀 Quick Start

### Full Pipeline

```bash
cd ./lomba
python main.py
```

### Load Existing Model

```bash
python main.py --load-model ./models/investment_model_latest.pkl
```

### Training Only (No Visualizations)

```bash
python main.py --train-only
```

---

## 🏗️ Architecture

### MVP OOP Pattern

| Layer | Purpose | Components |
|-------|---------|------------|
| **Model** | Data structures | `RDTRData`, `POIData`, `TrainedModels`, `RankingResult` |
| **View** | Output formatting | Visualizations, Maps, Reports (via Presenters) |
| **Presenter** | Bridge logic | `VisualizationPresenter`, `MapPresenter` |
| **Service** | Business logic | Data loading, cleaning, features, ML, ranking |
| **Config** | Centralized settings | `Config` dataclass |

### Service Responsibilities

| Service | Responsibility |
|---------|----------------|
| `DataLoaderService` | Load & parse RDTR & POI data |
| `DataCleaningService` | Handle missing values, geometry, duplicates |
| `FeatureEngineeringService` | POI distance, density, accessibility score |
| `ModelService` | Train XGBoost/RF, save/load with joblib |
| `RankingService` | Adjusted SKOR, reclassification, ranking score |

---

## 📊 Pipeline Flow

```
┌─────────────────┐
│  Data Loading   │ ← final.csv + poi.csv
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Data Cleaning  │ ← Missing values, geometry, duplicates
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│  Feature Engineering    │ ← POI proximity, density, accessibility
└────────┬────────────────┘
         │
         ▼
┌─────────────────────┐
│  Adjusted SKOR      │ ← SKOR_adjusted = SKORTOTALL + poi_bonus
└────────┬────────────┘
         │
         ▼
┌─────────────────┐
│  Model Training │ ← XGBoost (primary) + RandomForest
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Ranking Score  │ ← prob_tinggi×0.5 + SKOR_norm×0.3 + POI×0.2
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  Output Generation                   │
│  - Visualizations (.png)             │
│  - Interactive Map (.html)          │
│  - Ranking CSV                       │
│  - Trained Model (.pkl via joblib)   │
└─────────────────────────────────────┘
```

---

## 📁 Output Files

| File | Description |
|------|-------------|
| `01_eda_skor_distribution.png` | SKOR distribution histogram + boxplot |
| `02_eda_zona_distribution.png` | Zone distribution bar chart |
| `03_eda_poi_distribution.png` | POI category distribution |
| `04_kategori_comparison.png` | Original vs adjusted categories |
| `05_confusion_matrix.png` | Model confusion matrix |
| `06_feature_importance.png` | Feature importance (XGB & RF) |
| `feature_importance.csv` | Feature ranking CSV |
| `investment_ranking.csv` | Full ranking with regulatory info |
| `investment_map.html` | Interactive Folium map |
| `investment_model_latest.pkl` | Trained model (joblib) |

---

## 🎯 Investment Categories

| Kategori | Deskripsi | Threshold |
|----------|-----------|-----------|
| **Tinggi** | Potensi investasi tinggi | SKOR_adjusted > Q67 |
| **Sedang** | Potensi investasi menengah | Q33 < SKOR_adjusted ≤ Q67 |
| **Rendah** | Potensi investasi rendah | SKOR_adjusted ≤ Q33 |

---

## 📐 Regulatory Information

Each zone includes building regulation parameters:

| Parameter | Description |
|-----------|-------------|
| `KDB` | Koefisien Dasar Bangunan (Building Coverage Ratio) |
| `KLB` | Koefisien Lantai Bangunan (Floor Area Ratio) |
| `KDH` | Koefisien Daerah Hijau (Green Area Ratio) |
| `KTB` | Koefisien Tinggi Bangunan (Building Height Ratio) |
| `KB_est` | Koefisien Bangunan (KDB × KLB) |
| `GFA_est` | Gross Floor Area (Luas × KLB) |

---

## 🔧 Configuration

Edit `src/config.py` to customize:

```python
@dataclass
class Config:
    # POI settings
    POI_BONUS_MAX: float = 2.0

    # Model hyperparameters
    XGBOOST_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, ...}

    # Ranking weights
    RANKING_WEIGHTS = {"prob_tinggi": 0.5, "skor_norm": 0.3, "poi_access": 0.2}
```

---

## 💾 Model Persistence (Joblib)

### Save Model
```python
from src.services import ModelService
model_svc = ModelService()
model_svc.save_models("investment_model_latest.pkl")
```

### Load Model
```python
model_svc = ModelService()
models = model_svc.load_models("./models/investment_model_latest.pkl")
```

### Using Utils
```python
from src.utils import persistence
persistence.save_model(model_data, "model.pkl")
loaded = persistence.load_model("model.pkl")
```

---

## 📈 Model Performance

Metrics tracked per model:
- **Accuracy** — Overall correctness
- **F1-Score** — Weighted harmonic mean of precision/recall
- **Precision** — Positive predictive value
- **Recall** — Sensitivity

---

## 🔍 POI Categories & Weights

| Kategori POI | Weight | Justification |
|--------------|--------|----------------|
| Bandara | 0.25 | Infrastructure connectivity |
| Pembangkit Listrik | 0.20 | Energy infrastructure |
| Jaringan Listrik | 0.15 | Power availability |
| Stasiun Kereta | 0.15 | Public transport |
| Hotel & Penginapan | 0.10 | Business tourism |
| Restoran | 0.05 | Amenities |
| Cafe | 0.05 | Amenities |
| Rumah Makan | 0.03 | Local dining |
| Rumah Sakit | 0.02 | Healthcare access |

---

## 📝 Dependencies

```
numpy
pandas
geopandas
matplotlib
seaborn
scikit-learn
xgboost
folium
joblib
shapely
```

Install via:
```bash
pip install numpy pandas geopandas matplotlib seaborn scikit-learn xgboost folium joblib shapely
```

---

## 👥 Author

**Peserta Datathon 2026**

Dataset: RDTR PPU (Zoning) + POI Google Maps Scraped

---

## 📄 License

MIT License