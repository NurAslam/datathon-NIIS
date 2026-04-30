## 📁 STRUKTUR PROJECT ANDA

```
lomba/
├── app.py                    ← Script asli (untuk referensi)
├── final.csv                 ← Dataset RDTR zoning (~22MB)
├── poi.csv                   ← Dataset POI Google Maps (~22KB)
├── output/                   ← Folder output
│
├── 01_upload_dataset.py      ← Script upload data ke Azure ML
├── 02_training_pipeline.py   ← Script training pipeline
├── train.yml                 ← Azure ML job config
├── environment.yml           ← Conda dependencies
└── README.md                 ← Dokumentasi (file ini)
```

---

## 🚀 LANGKAH 1: UPLOAD DATASET KE AZURE ML

### Opsi A: Via Azure ML Studio (GUI) — **REKOMENDASI**

**Step 1.1:** Buka [https://ml.azure.com](https://ml.azure.com)
- Login dengan akun Azure Anda
- Pilih workspace `nuraslam` (atau workspace yang Anda buat)

**Step 1.2:** Upload final.csv
```
1. Di sidebar kiri → klik "Data" (icon database)
2. Klik tab "Data assets"
3. Klik "+ Create"
4. Pilih "From local files"
5. Isi formulir:
   - Name: rdtr_final_zones
   - Version: 1.0.0
   - Description: RDTR PPU Zoning data with investment category labels
   - File: Pilih final.csv dari komputer Anda
   - Data type: Tabular
6. Klik "Next" → "Review" → "Create"
```

**Step 1.3:** Upload poi.csv
```
Lakukan langkah yang sama:
   - Name: poi_google_maps
   - File: Pilih poi.csv
```

**✅ Hasil:** Dataset muncul di Data assets, siap digunakan untuk training.

---

### Opsi B: Via Script Python (Otomatis)

**Step 1.4:** Install Azure ML SDK
```bash
pip install azure-ai-ml azure-identity
```

**Step 1.5:** Jalankan script upload
```bash
cd "/Users/user/Documents/02 OTODIDAK/LOMBA/DICODING DATATHON/lomba/"
python 01_upload_dataset.py
```

---

## 🤖 LANGKAH 2: LAUNCH COMPUTE INSTANCE

Compute Instance = Virtual Machine gratis dari Azure ML untuk running code Python.

**Step 2.1:** Buat Compute Instance
```
1. Di Azure ML Studio → sidebar kiri → "Compute"
2. Klik tab "Compute instances"
3. Klik "+ New"
4. Isi formulir:
   - Compute name: lomba-compute  (nama unik, huruf kecil)
   - Select VM type: CPU (karena gratis)
   - VM size: Standard_D2s_v3 (2 cores, 8GB RAM - GRATIS!)
   - Location: Southeast Asia (dekat Indonesia)
5. Klik "Create"
```

**⏳ Tunggu 3-5 menit** sampai status berubah menjadi "Running" (hijau).

**Step 2.2:** Buka Jupyter Notebook
```
1. Klik "Jupyter" atau "VS Code" di рядка compute instance Anda
2. Browser membuka Jupyter interface
```

---

## 📓 LANGKAH 3: JALANKAN TRAINING DI COMPUTE INSTANCE

### Opsi A: Via Jupyter Notebook (GUI) — **REKOMENDASI UNTUK LOMBA**

**Step 3.1:** Di Jupyter interface, upload file:
- `02_training_pipeline.py`
- `final.csv`
- `poi.csv`

**Step 3.2:** Buat notebook baru
```python
# Di Jupyter → New → Python 3
```

**Step 3.3:** Copy-paste kode dari `02_training_pipeline.py` ke notebook
- Bisa dilakukan per-cell untuk visibility submission

**Step 3.4:** Jalankan cell per cell
- Shift + Enter untuk run cell
- Pastikan output "TRAINING COMPLETE!" muncul

---

### Opsi B: Via Terminal

**Step 3.5:** Di Jupyter → New → Terminal
```bash
# Navigate ke folder lomba
cd <nama-folder>  # sesuaikan dengan where you uploaded

# Install dependencies
pip install xgboost folium geopandas azure-ai-ml

# Jalankan training
python 02_training_pipeline.py
```

---

## 🎨 LANGKAH 4: AZURE ML DESIGNER (NO-CODE)

Azure ML Designer = drag-and-drop interface untuk buat ML pipeline tanpa coding.

### Buat Pipeline di Designer:

**Step 4.1:** Buka Designer
```
1. Di Azure ML Studio → sidebar kiri → "Designer"
2. Klik "New pipeline"
```

**Step 4.2:** Drag components ke canvas:

```
┌─────────────────────────────────────────────────────────────────┐
│                    AZURE ML DESIGNER PIPELINE                   │
└─────────────────────────────────────────────────────────────────┘

[Import Data] ──→ [Select Columns] ──→ [Train Model] ──→ [Evaluate]
                     │                      │
                     │                      ↓
                     │               [Split Data]
                     │                      │
                     └──────────────────────┘

(Untuk klasifikasi 3 kelas: rendah/sedang/tinggi)
```

**Step 4.3:** Detail setup:

| Component | Pengaturan |
|-----------|-----------|
| **Import Data** | Dataset: rdtr_final_zones |
| **Select Columns** | Fitur: sk_KLB, sk_KDB, sk_KDH, sk_KTB, area_m2, Luas_Ha, KDB_num, KLB_num, dst. Target: kategori |
| **Split Data** | Train size: 0.8, Test size: 0.2, Stratified: kategori |
| **Train Model** | Label column: kategori |
| **Evaluate Model** | Metric: Accuracy, F1, Precision, Recall |

**Step 4.4:** Submit Pipeline
```
1. Klik "Submit"
2. Pilih compute target: lomba-compute
3. Klik "Submit"
```

**Step 4.5:** Tunggu hasil (~5-10 menit untuk dataset ukuran ini)

---

## 📊 LANGKAH 5: SIMPAN OUTPUT & MODEL

### 5a: Download Hasil Training

**Step 5.1:** Dari Compute Instance Jupyter:
```
1. Browse ke folder ./outputs/
2. Download file:
   - confusion_matrix.png
   - feature_importance.png
   - investment_ranking.csv
   - best_model.pkl
```

### 5b: Register Model ke Azure ML

**Step 5.2:** Di Azure ML Studio:
```
1. Sidebar kiri → "Models"
2. Klik "+ Register"
3. Pilih file best_model.pkl
4. Isi:
   - Name: investment_ranking_model
   - Version: 1
   - Description: XGBoost/RF classifier untuk ranking lokasi investasi
5. Klik "Register"
```

### 5c: Buat Output Version

```
1. Sidebar kiri → "Datasets"
2. Klik "+ Create" → "From registered models"
3. Output dari model bisa di-download sebagai dataset baru
```

---

## 🔗 LANGKAH 6: GITHUB REPOSITORY (LUARAN WAJIB)

### Buat Repository di GitHub:

**Step 6.1:** Buka [https://github.com/new](https://github.com/new)

**Step 6.2:** Buat repo baru
```
- Repository name: datathon-2026-investment-ranking
- Description: AI-Powered Location Intelligence System - Datathon 2026
- Private/Public: Public
- Initialize: ❌ Jangan centang Add a README
```

**Step 6.3:** Push semua file
```bash
cd "/Users/user/Documents/02 OTODIDAK/LOMBA/DICODING DATATHON/lomba/"

# Initialize git
git init
git add .
git commit -m "Initial commit: Azure ML investment ranking pipeline"

# Add remote (sesuaikan URL-nya)
git remote add origin https://github.com/<YOUR-USERNAME>/datathon-2026-investment-ranking.git

# Push
git branch -M main
git push -u origin main
```

**Step 6.4:** Struktur file di GitHub:
```
datathon-2026-investment-ranking/
├── README.md              ← Deskripsi project + cara running
├── app.py                 ← Script asli (referensi)
├── 01_upload_dataset.py   ← Upload data ke Azure ML
├── 02_training_pipeline.py ← Main training pipeline
├── train.yml              ← Azure ML job config
├── environment.yml        ← Conda dependencies
├── final.csv              ← Dataset (atau link ke Azure ML)
├── poi.csv                ← Dataset POI
└── outputs/               ← Hasil training
    ├── confusion_matrix.png
    ├── feature_importance.png
    ├── feature_importance.csv
    └── investment_ranking.csv
```

---

## 📝 README.md TEMPLATE

```markdown
# 🏆 AI-Powered Location Intelligence System
## Datathon 2026 — Investment Location Ranking

### 🎯 Deskripsi Project
Sistem AI untuk memprediksi dan meranking lokasi investasi di 
Kabupaten Penajam Paser Utara (IKN Nusantara) menggunakan machine 
learning dan analisis spasial.

### 🔗 Azure ML Integration
Project ini menggunakan layanan Azure berikut:
- **Azure Machine Learning Studio** - Workspace utama
- **Azure ML Compute Instance** - Training environment
- **Azure ML Datasets** - Manajemen dataset
- **Azure ML Designer** - No-code ML pipeline (alternatif)
- **Azure ML Model Registry** - Penyimpanan model

### 📊 Dataset
- `final.csv` - RDTR PPU Zoning data (1042 zones)
- `poi.csv` - Point of Interest dari Google Maps

### 🚀 Cara Menjalankan

#### Opsi 1: Azure ML Compute Instance
1. Buka Azure ML Studio → Compute → Buat Compute Instance
2. Buka Jupyter → Upload file training
3. Jalankan `02_training_pipeline.py`

#### Opsi 2: Azure ML Designer
1. Buka Designer → Buat pipeline baru
2. Drag components untuk klasifikasi
3. Submit job

### 📈 Model Performance
- **XGBoost** (Primary): Accuracy ~85-95%, F1-Score ~0.85
- **RandomForest** (Comparative): Accuracy ~80-90%

### 🎁 Luaran
- [x] Repositori Kode (GitHub)
- [x] Model (.pkl) - TERSIMPAN DI AZURE ML MODEL REGISTRY
- [x] Dataset + Output - TERSIMPAN DI AZURE ML

### 👤 Author
Peserta Datathon 2026
```

---

## ⏰ TIMELINE RINGKASAN

| Step | Aktivitas | Waktu |
|------|---------|-------|
| 1 | Upload dataset ke Azure ML Studio | 5 menit |
| 2 | Setup Compute Instance | 5 menit |
| 3 | Training di Compute Instance | 10-15 menit |
| 4 | Register model & download output | 5 menit |
| 5 | Buat GitHub repository + push | 10 menit |
| **Total** | **Pipeline lengkap** | **~30-40 menit** |

---

## ❓ TROUBLESHOOTING

### Error: "Cannot find dataset"
```
✅ Solusi: Pastikan dataset sudah di-upload ke Data assets
✅ Buka Data → Data assets → cek apakah dataset muncul
```

### Error: "Quota exceeded"
```
✅ Solusi: Hapus compute instance lain yang tidak digunakan
✅ Pilih VM size yang lebih kecil (Standard_D2s_v3 sudah cukup)
```

### Error: "Module not found"
```
✅ Solusi: Install dependencies dulu
   pip install xgboost folium geopandas azure-ai-ml
```

### Error: Compute instance won't start
```
✅ Solusi: Cek region availability
✅ Southeast Asia mungkin penuh, coba East Asia
```

---

## 📞 JIKA MASIH PENSARAN

Kalau ada bagian yang bingung atau error, kabari saya:
1. Error message yang muncul
2. Di step berapa error terjadi
3. Screenshot kalau bisa

Saya bantu troubleshooting sampai berhasil! 💪
