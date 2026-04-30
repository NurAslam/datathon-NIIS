"""
==================================================================================
AI-Powered Location Intelligence System for Investment
Datathon 2026 — Location Potential Scoring & Ranking
==================================================================================
Memprediksi & meranking lokasi investasi di Kabupaten Penajam Paser Utara
(IKN Nusantara) dengan machine learning dan analisis spasial.

Author : Peserta Datathon 2026
Dataset: RDTR PPU (Zoning) + POI Google Maps Scraped

KEY FEATURES:
  - Training menggunakan final.csv (dengan kategori pre-labeled: tinggi/sedang/rendah)
  - POI proximity bonus: zona dekat POI mendapat skor lebih tinggi
  - Reklasifikasi berdasarkan SKOR adjusted = SKORTOTALL + bonus_POI
  - Investor info: KDB, KLB, KDH, KTB, KB, GFA untuk regulasi bangunan

CARA MENJALANKAN:
    python app.py          ← jalankan dari folder "cleaning/"
==================================================================================
"""

# ─────────────────────────────────────────���───────────────────────────────────
# 0. CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
TOP_N_FEATURE_IMPORTANCE = 5   # jumlah fitur terpenting yang ditampilkan
NORMALIZE_CM = False            # True = persentase, False = angka absolut
POI_BONUS_MAX = 2.0             # maksimum bonus dari POI proximity (0-2 poin)

# ─────────────────────────────────────────────────────────────────────────────
# 1. ENVIRONMENT & IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from shapely import wkt as _wkt


from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import folium
from folium.plugins import MarkerCluster
from folium.features import GeoJsonTooltip

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100

# ─────────────────────────────────────────────────────────────────────────────
# 2. PATH CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

_SHAPE_DIR = os.path.join(_PROJECT_ROOT, "rdtr-data")
_POI_PATH = os.path.join(_SCRIPT_DIR, "poi.csv")
_OUT_DIR = os.path.join(_SCRIPT_DIR, "output")

os.makedirs(_OUT_DIR, exist_ok=True)

print("=" * 80)
print("PATH CONFIGURATION")
print("=" * 80)
print(f"  Script dir    : {_SCRIPT_DIR}")
print(f"  Project root  : {_PROJECT_ROOT}")
print(f"  Data source   : {_SHAPE_DIR}/final.csv")
print(f"  POI CSV       : {_POI_PATH}")
print(f"  Output dir    : {_OUT_DIR}")
print("=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# 3. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 3 — DATA LOADING")
print("=" * 80)

# Load final.csv (TRAINING DATA)
print("\n  [3a] Loading final.csv...")
df_raw = pd.read_csv(os.path.join(_SHAPE_DIR, "final.csv"))

# Hapus kolom yang tidak diperlukan
cols_to_drop = ["Unnamed: 0", "Keterangan"]  # Keterangan: 1038/1042 nulls
for col in cols_to_drop:
    if col in df_raw.columns:
        df_raw = df_raw.drop(columns=[col])
        print(f"         Dropped: {col}")

print(f"         Final CSV loaded: {len(df_raw)} rows x {len(df_raw.columns)} cols")

# Parse WKT geometry
print(f"  [3b] Parsing WKT geometry...", end="", flush=True)
bad_geom = df_raw["geometry"].apply(lambda g: _wkt.loads(g).is_empty).sum()
df_raw["_geom_parsed"] = df_raw["geometry"].apply(_wkt.loads)
print(f" done ({bad_geom} empty geometries)")

gdf_rdtr = gpd.GeoDataFrame(
    df_raw.drop(columns=["geometry"]),
    geometry=df_raw["_geom_parsed"],
    crs="EPSG:32750"
)
print(f"         RDTR CRS: {gdf_rdtr.crs}")

# Load POI
print(f"  [3c] Loading POI data...")
df_poi = pd.read_csv(_POI_PATH)
print(f"         POI loaded: {len(df_poi)} rows")
print(f"         Kategori POI: {dict(df_poi['kategori'].value_counts())}")

# Konversi POI ke GeoDataFrame
gdf_poi = gpd.GeoDataFrame(
    df_poi,
    geometry=gpd.points_from_xy(df_poi.longitude, df_poi.latitude),
    crs="EPSG:4326"
)
print(f"         POI CRS: {gdf_poi.crs}")

# Display target distribution
print(f"\n  [3d] Target Distribution (from final.csv 'kategori'):")
for kategori, count in gdf_rdtr['kategori'].value_counts().items():
    pct = 100 * count / len(gdf_rdtr)
    print(f"         {kategori:8s}: {count:4d} zones ({pct:5.1f}%)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 4 — EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

# 4a. Structure overview
print("\n  [4a] Data Structure Overview")
print(f"      RDTR shape   : {gdf_rdtr.shape}")
print(f"      POI shape    : {df_poi.shape}")
print(f"      RDTR columns : {list(gdf_rdtr.columns)}")

# 4b. SKOR Distribution
print("\n  [4b] SKORTOTALL Distribution (Original)")
skor_cols = ["sk_KLB", "sk_KDB", "sk_KDH", "sk_KTB", "SKORTOTALL"]
print(gdf_rdtr[skor_cols].describe().T.to_string())

# 4c. Land Use Regulation Stats (KDB, KLB, KDH, KTB, KB, GFA)
print("\n  [4c] Land Use Regulation Statistics")
regulasi_cols = ["KDB_num", "KLB_num", "KDH_num", "KTB_num"]
regulasi_desc = gdf_rdtr[regulasi_cols].describe().T
print(regulasi_desc.to_string())

# 4d. Visualisasi SKORTOTALL per Zona
fig, axes = plt.subplots(1, 2, figsize=(18, 5))

sns.histplot(gdf_rdtr["SKORTOTALL"], bins=15, kde=True, ax=axes[0], color="steelblue")
axes[0].set_title("Distribusi SKORTOTALL (Original)\n(Histogram + KDE)", fontsize=11, fontweight="bold")
axes[0].axvline(gdf_rdtr["SKORTOTALL"].mean(), color="red", linestyle="--",
                label=f"Mean={gdf_rdtr['SKORTOTALL'].mean():.1f}")
axes[0].axvline(gdf_rdtr["SKORTOTALL"].median(), color="orange", linestyle="--",
                label=f"Median={gdf_rdtr['SKORTOTALL'].median():.1f}")
axes[0].legend()

# SKORTOTALL per kategori investasi
kategori_order = ["rendah", "sedang", "tinggi"]
sns.boxplot(data=gdf_rdtr, x="kategori", y="SKORTOTALL", ax=axes[1],
            order=kategori_order, palette="Reds")
axes[1].set_title("SKORTOTALL per Kategori Investasi", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Kategori")
axes[1].set_ylabel("SKORTOTALL")

plt.suptitle("Distribusi SKOR Investasi RDTR PPU", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(_OUT_DIR, "01_eda_skor_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\n  Saved: 01_eda_skor_distribution.png")

# 4e. Zona Distribution
print("\n  [4d] Zona Distribution")
zona_counts = gdf_rdtr["NAMZON"].value_counts().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(zona_counts.index, zona_counts.values, color=sns.color_palette("viridis", len(zona_counts)))
ax.bar_label(bars, fmt="%d", padding=5)
ax.set_xlabel("Jumlah Zona")
ax.set_title("Distribusi Zona RDTR", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(_OUT_DIR, "02_eda_zona_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: 02_eda_zona_distribution.png")

# 4f. POI Distribution
print("\n  [4e] POI Distribution")
poi_counts = df_poi["kategori"].value_counts()
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(poi_counts.index, poi_counts.values, color=sns.color_palette("husl", len(poi_counts)))
ax.bar_label(bars, fmt="%d", padding=5)
ax.set_xlabel("Jumlah POI")
ax.set_title("Distribusi Kategori POI", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(_OUT_DIR, "03_eda_poi_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: 03_eda_poi_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 5 — DATA CLEANING")
print("=" * 80)

# 5.1 Clean geometry
orig_count = len(gdf_rdtr)
bad_geom = gdf_rdtr.geometry.isnull().sum() + gdf_rdtr.geometry.is_empty.sum()
gdf_rdtr = gdf_rdtr[gdf_rdtr.geometry.notna() & ~gdf_rdtr.geometry.is_empty].copy()
print(f"  [5.1] Geometry cleaning: {bad_geom} removed | {len(gdf_rdtr)} remaining")

# 5.2 Fill missing numerik with median
print(f"  [5.2] Handling missing values...")
for col in ["sk_KLB", "sk_KDB", "sk_KDH", "sk_KTB", "SKORTOTALL", "KDB_num", "KLB_num", "KDH_num", "KTB_num"]:
    if col in gdf_rdtr.columns:
        null_count = gdf_rdtr[col].isnull().sum()
        if null_count > 0:
            median_val = gdf_rdtr[col].median()
            gdf_rdtr[col] = gdf_rdtr[col].fillna(median_val)
            print(f"         {col:15s}: {null_count} nulls → filled with median={median_val}")

# 5.3 Normalisasi kategori POI
df_poi["kategori"] = df_poi["kategori"].astype(str).str.strip()

# 5.4 Validasi koordinat POI
invalid_lat = (~df_poi["latitude"].between(-90, 90)).sum()
invalid_lon = (~df_poi["longitude"].between(-180, 180)).sum()
print(f"  [5.3] POI coordinate validation: lat={invalid_lat}, lon={invalid_lon} invalid")

# 5.5 Hapus duplikat POI
dup_poi = df_poi.duplicated(subset=["name", "latitude", "longitude"]).sum()
df_poi = df_poi.drop_duplicates(subset=["name", "latitude", "longitude"]).copy()
print(f"  [5.4] Duplicate POI removed: {dup_poi}")

# Re-create GeoDataFrame after cleaning
gdf_poi = gpd.GeoDataFrame(
    df_poi,
    geometry=gpd.points_from_xy(df_poi.longitude, df_poi.latitude),
    crs="EPSG:4326"
)

print(f"\n  CLEANING SUMMARY:")
print(f"  - RDTR zones: {len(gdf_rdtr)}")
print(f"  - POI points: {len(gdf_poi)}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. FEATURE ENGINEERING — SPATIAL & POI PROXIMITY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 6 — FEATURE ENGINEERING (SPATIAL & POI PROXIMITY)")
print("=" * 80)

# 6a. Extract centroid
gdf_rdtr["centroid"] = gdf_rdtr.geometry.centroid
gdf_cent = gdf_rdtr.set_geometry("centroid").copy()
print("  [6a] Centroid extracted")

# 6b. Helper functions
def min_distance(pt, targets):
    """Calculate minimum distance from point to any target"""
    if targets.empty:
        return np.nan
    return targets.distance(pt).min()

def count_in_radius(pt, targets, radius_m):
    """Count targets within radius"""
    if targets.empty:
        return 0
    return (targets.distance(pt) <= radius_m).sum()
print("\n  [6b] Calculating POI Distance Features with sjoin_nearest...")

# project ke CRS sama
gdf_cent_proj = gdf_cent.to_crs(gdf_rdtr.crs)
gdf_poi_proj = gdf_poi.to_crs(gdf_rdtr.crs)

# join nearest
gdf_join = gpd.sjoin_nearest(
    gdf_cent_proj,
    gdf_poi_proj,
    how="left",
    distance_col="distance_to_poi"
)

# buat pivot per kategori POI
for cat in gdf_poi["kategori"].unique():
    col_name = f"dist_{cat.lower().replace(' ', '_').replace('&', 'and')}"
    
    subset = gdf_join[gdf_join["kategori_right"] == cat]
    
    dist_series = subset.groupby(subset.index)["distance_to_poi"].min()
    
    gdf_cent[col_name] = dist_series.reindex(gdf_cent.index).fillna(50000)

    print(f"         {col_name}: done")

# 6c. Density Features (count POI in radius)
print("\n  [6c] Calculating POI Density Features...")
poi_groups = {cat: gdf_poi[gdf_poi["kategori"] == cat] for cat in gdf_poi["kategori"].unique()}
gdf_poi_proj = gdf_poi.to_crs(gdf_rdtr.crs)

for radius_km in [5, 10, 20]:
    r = radius_km * 1000
    for cat, poi_gdf in poi_groups.items():
        col_name = f"poi_{cat.lower().replace(' ', '_').replace('&', 'and')}_{radius_km}km"
        poi_proj = poi_gdf.to_crs(gdf_rdtr.crs)

        gdf_cent[col_name] = gdf_cent.geometry.apply(
            lambda x: count_in_radius(x, poi_proj.geometry, r)
        )
        total = gdf_cent[col_name].sum()
        if total > 0:
            print(f"         {col_name:40s}: total={total}")

# 6e. POI Accessibility Score (inverse distance, weighted by importance)
print("\n  [6d] Calculating POI Accessibility Score...")

# Weight untuk setiap kategori POI (berapa penting untuk investasi)
poi_weights = {
    "Bandara": 0.25,
    "Pembangkit Listrik": 0.20,
    "Jaringan Listrik": 0.15,
    "Stasiun Kereta": 0.15,
    "Hotel & Penginapan": 0.10,
    "Restoran": 0.05,
    "Cafe": 0.05,
    "Rumah Makan": 0.03,
    "Rumah Sakit": 0.02,
}

# Hitung accessibility score untuk setiap zona
eps = 1e-6
accessibility_scores = []

for cat, weight in poi_weights.items():
    col_dist = f"dist_{cat.lower().replace(' ', '_').replace('&', 'and')}"
    if col_dist in gdf_cent.columns:
        # Inverse distance: 1 / (distance + epsilon)
        acc_score = weight / (eps + gdf_cent[col_dist] / 1000)  # dalam km
        accessibility_scores.append(acc_score)

if accessibility_scores:
    gdf_cent["poi_accessibility_score"] = pd.concat(accessibility_scores, axis=1).sum(axis=1)
    print(f"         POI Accessibility Score: mean={gdf_cent['poi_accessibility_score'].mean():.6f}")
else:
    gdf_cent["poi_accessibility_score"] = 0.0
    print("         No POI accessibility features computed")

# 6f. POI Bonus Score (0-5 poin, berdasarkan proximity)
print("\n  [6e] Calculating POI Bonus Score...")

# Normalize accessibility score ke [0, 1]
acc_min = gdf_cent["poi_accessibility_score"].min()
acc_max = gdf_cent["poi_accessibility_score"].max()
acc_range = acc_max - acc_min

if acc_range > 0:
    gdf_cent["poi_accessibility_norm"] = (
        (gdf_cent["poi_accessibility_score"] - acc_min) / acc_range
    )
else:
    gdf_cent["poi_accessibility_norm"] = 0.0

# Bonus = log1p(accessibility_score) → smooth, tidak bikin loncat brutal
gdf_cent["poi_bonus"] = np.log1p(gdf_cent["poi_accessibility_score"])

print(f"         POI Bonus (log1p scale):")
print(f"         mean={gdf_cent['poi_bonus'].mean():.2f}, "
      f"min={gdf_cent['poi_bonus'].min():.2f}, "
      f"max={gdf_cent['poi_bonus'].max():.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. ADJUSTED SKOR & REKLASIFIKASI
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 7 — ADJUSTED SKOR & REKLASIFIKASI")
print("=" * 80)

# 7a. Hitung SKOR Adjusted = SKORTOTALL + POI Bonus
gdf_cent["SKOR_adjusted"] = gdf_cent["SKORTOTALL"] + gdf_cent["poi_bonus"]

print("\n  [7a] SKOR Comparison:")
print(f"  {'Metric':<20}  {'SKORTOTALL':>12}  {'Adjusted':>12}  {'Delta':>12}")
print(f"  {'-' * 58}")
for stat in ["mean", "min", "max", "std"]:
    orig = getattr(gdf_cent["SKORTOTALL"], stat)()
    adj = getattr(gdf_cent["SKOR_adjusted"], stat)()
    delta = adj - orig
    print(f"  {stat:<20}  {orig:>12.2f}  {adj:>12.2f}  {delta:>+12.2f}")

# 7b. Reklasifikasi berdasarkan SKOR_adjusted
print("\n  [7b] Reklasifikasi Kategori Investasi...")

# Tentukan threshold baru berdasarkan distribusi SKOR_adjusted
skor_adj_desc = gdf_cent["SKOR_adjusted"].describe()
q33 = gdf_cent["SKOR_adjusted"].quantile(0.33)
q67 = gdf_cent["SKOR_adjusted"].quantile(0.67)

print(f"         Threshold (quantile):")
print(f"         Rendah    : SKOR_adjusted <= {q33:.2f}")
print(f"         Sedang    : {q33:.2f} < SKOR_adjusted <= {q67:.2f}")
print(f"         Tinggi    : SKOR_adjusted > {q67:.2f}")

def reclassify(skor):
    if skor <= q33:
        return "rendah"
    elif skor <= q67:
        return "sedang"
    else:
        return "tinggi"

gdf_cent["kategori_original"] = gdf_cent["kategori"].copy()
gdf_cent["kategori_adjusted"] = gdf_cent["SKOR_adjusted"].apply(reclassify)

# Compare original vs adjusted
print("\n  [7c] Kategori Change Summary:")
comparison = pd.crosstab(
    gdf_cent["kategori_original"],
    gdf_cent["kategori_adjusted"],
    margins=True
)
print(comparison.to_string())

# Count changes
n_changed = (gdf_cent["kategori_original"] != gdf_cent["kategori_adjusted"]).sum()
n_upgrade = ((gdf_cent["kategori_original"] == "rendah") &
             (gdf_cent["kategori_adjusted"].isin(["sedang", "tinggi"]))).sum()
n_upgrade += ((gdf_cent["kategori_original"] == "sedang") &
              (gdf_cent["kategori_adjusted"] == "tinggi")).sum()

print(f"\n         Total zones changed: {n_changed} ({100*n_changed/len(gdf_cent):.1f}%)")
print(f"         Upgraded (due to POI): {n_upgrade}")

# 7d. Visualisasi Perubahan
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Original distribution
order = ["rendah", "sedang", "tinggi"]
sns.countplot(data=gdf_cent, x="kategori_original", order=order,
              ax=axes[0], palette="Reds")
axes[0].set_title("Kategori Original (berdasarkan SKORTOTALL)", fontweight="bold")
axes[0].set_xlabel("Kategori")
axes[0].set_ylabel("Jumlah Zona")

# Adjusted distribution
sns.countplot(data=gdf_cent, x="kategori_adjusted", order=order,
              ax=axes[1], palette="Greens")
axes[1].set_title("Kategori Adjusted (SKORTOTALL + POI Bonus)", fontweight="bold")
axes[1].set_xlabel("Kategori")
axes[1].set_ylabel("Jumlah Zona")

plt.suptitle("Perubahan Kategori Investasi setelah POI Adjustment", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(_OUT_DIR, "04_kategori_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\n  Saved: 04_kategori_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# 8. MODELING — KLASIFIKASI INVESTASI
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 8 — MODELING (KLASIFIKASI INVESTASI)")
print("=" * 80)

# 8a. Target variable: kategori_adjusted
print("\n  [8a] Target Variable: kategori_adjusted")
le = LabelEncoder()
le.fit(["rendah", "sedang", "tinggi"])
gdf_cent["target"] = le.transform(gdf_cent["kategori"])
print(f"         Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 8b. Feature selection (tanpa SKORTOTALL untuk data leakage)
print("\n  [8b] Feature Selection...")

# Fitur yang digunakan:
# - Regulasi RDTR (sk_KLB, sk_KDB, sk_KDH, sk_KTB)
# - Area (area_m2, Luas_Ha)
# - POI distance & density features
# - POI accessibility & bonus

exclude_from_features = {
    "geometry", "centroid", "_geom_parsed",
    "OBJECTID", "NAMOBJ", "NAMZON", "KODZON", "KODSZN",
    "JNSRPR", "KODEWP", "KODSWP", "KODBLK", "WADMKC", "WADMKD",
    "KKOP_1", "KRB_03", "TEB_05", "CAGBUD", "RESAIR", "KSMPDN", "NOTHPR",
    "KDB", "KLB", "KDH", "KTB",  # string versions
    "B_Zona", "B_Subzona", "B_KRB",
    "skor_obj", "skor_akhr",
    "SKORTOTALL",  # target component, cause data leakage
    "kategori", "kategori_original", "kategori_adjusted",
    "target", "predicted_class", "predicted_label", "pred_proba",
}

feature_candidates = [c for c in gdf_cent.columns if c not in exclude_from_features]

# Filter: hanya numerik, bukan all-NaN, bukan zero-variance
valid_features = []
for col in feature_candidates:
    if gdf_cent[col].dtype.kind not in "ifuf":  # skip non-numeric
        continue
    if gdf_cent[col].isna().all():  # skip all-NaN
        continue
    if gdf_cent[col].std() == 0:  # skip zero-variance
        continue
    valid_features.append(col)

print(f"         Total features: {len(valid_features)}")
print(f"         Features: {valid_features[:10]}..." if len(valid_features) > 10 else f"         Features: {valid_features}")

# 8c. Split data
X = gdf_cent[valid_features].fillna(0).astype(float)
y = gdf_cent["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  [8c] Train-Test Split:")
print(f"         Train: {len(X_train)} zones")
print(f"         Test:  {len(X_test)} zones")

# 8d. XGBoost Model (PRIMARY)
print("\n  [8d] XGBoost Classifier (PRIMARY MODEL)")
xgb_clf = XGBClassifier(
    n_estimators=300, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="mlogloss", random_state=42, use_label_encoder=False
)
xgb_clf.fit(X_train, y_train)
pred_xgb = xgb_clf.predict(X_test)

xgb_acc = accuracy_score(y_test, pred_xgb)
xgb_f1 = f1_score(y_test, pred_xgb, average='weighted')
xgb_prec = precision_score(y_test, pred_xgb, average='weighted')
xgb_rec = recall_score(y_test, pred_xgb, average='weighted')

print(f"         Accuracy  : {xgb_acc:.4f}")
print(f"         F1-Score  : {xgb_f1:.4f}")
print(f"         Precision : {xgb_prec:.4f}")
print(f"         Recall    : {xgb_rec:.4f}")

# 8e. RandomForest Model (comparative)
print("\n  [8e] RandomForest Classifier (COMPARATIVE)")
rf_clf = RandomForestClassifier(
    n_estimators=200, max_depth=10, min_samples_leaf=5,
    class_weight="balanced", random_state=42, n_jobs=-1
)
rf_clf.fit(X_train, y_train)
pred_rf = rf_clf.predict(X_test)

rf_acc = accuracy_score(y_test, pred_rf)
rf_f1 = f1_score(y_test, pred_rf, average='weighted')

print(f"         Accuracy  : {rf_acc:.4f}")
print(f"         F1-Score  : {rf_f1:.4f}")

# 8f. Classification Report
print("\n  [8f] Classification Report (XGBoost — PRIMARY):")
print(classification_report(y_test, pred_xgb, target_names=le.classes_))

# 8g. Confusion Matrix
cm_xgb = confusion_matrix(y_test, pred_xgb)
fig, ax = plt.subplots(figsize=(7, 6))
cm_norm = cm_xgb / cm_xgb.sum(axis=1, keepdims=True)

sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    xticklabels=le.classes_,
    yticklabels=le.classes_,
    ax=ax
)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("Actual Label", fontsize=12)
ax.set_title(
    f"Confusion Matrix — XGBoost\n(Accuracy: {xgb_acc:.2%})",
    fontsize=13, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(_OUT_DIR, "05_confusion_matrix.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: 05_confusion_matrix.png")

print("\n  [MODEL COMPARISON]")
print(f"  XGBoost  → Accuracy: {xgb_acc:.4f}, F1: {xgb_f1:.4f}")
print(f"  RandomForest → Accuracy: {rf_acc:.4f}, F1: {rf_f1:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 9 — FEATURE IMPORTANCE")
print("=" * 80)

imp_xgb = pd.Series(xgb_clf.feature_importances_, index=valid_features).sort_values(ascending=True)
imp_rf = pd.Series(rf_clf.feature_importances_, index=valid_features).sort_values(ascending=True)

# Top-N features
top_n = TOP_N_FEATURE_IMPORTANCE
top_xgb = imp_xgb.tail(top_n)
top_rf = imp_rf.tail(top_n)

print(f"\n  Top-{top_n} Feature Importance (XGBoost):")
print(f"  {'Rank':<5}  {'Feature':<40}  {'Importance':>12}")
print(f"  {'-' * 60}")
for rank, (feat, imp) in enumerate(top_xgb.items(), 1):
    print(f"  {rank:<5}  {feat:<40}  {imp:>12.4f}")

# Visualisasi
fig, axes = plt.subplots(1, 2, figsize=(18, max(4, top_n * 0.6)))

axes[0].barh(top_xgb.index, top_xgb.values, color="steelblue", alpha=0.85)
axes[0].set_xlabel("Importance Score")
axes[0].set_title(f"Top {top_n} Feature Importance — XGBoost ⭐", fontweight="bold")
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].barh(top_rf.index, top_rf.values, color="#27ae60", alpha=0.85)
axes[1].set_xlabel("Importance Score")
axes[1].set_title(f"Top {top_n} Feature Importance — RandomForest", fontweight="bold")
axes[1].spines[["top", "right"]].set_visible(False)

plt.suptitle("Feature Importance Comparison", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(_OUT_DIR, "06_feature_importance.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\n  Saved: 06_feature_importance.png")

# Save to CSV
fi_df = pd.DataFrame({
    "feature": imp_xgb.index,
    "xgb_importance": imp_xgb.values,
    "rf_importance": imp_rf.loc[imp_xgb.index].values
}).sort_values("xgb_importance", ascending=False)
fi_df.to_csv(os.path.join(_OUT_DIR, "feature_importance.csv"), index=False)
print("  Saved: feature_importance.csv")



# ─────────────────────────────────────────────────────────────────────────────
# 10. INVESTOR INFORMATION & RANKING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 10 — INVESTOR INFORMATION & RANKING")
print("=" * 80)

# 10a. Predict semua data (XGBoost PRIMARY)
gdf_cent["predicted_class"] = xgb_clf.predict(X)
gdf_cent["pred_proba"] = xgb_clf.predict_proba(X).max(axis=1)
gdf_cent["predicted_label"] = le.inverse_transform(gdf_cent["predicted_class"])
gdf_cent["prob_tinggi"] = xgb_clf.predict_proba(X)[:, list(le.classes_).index("tinggi")]

# 10b. Composite Ranking Score
# Normalize SKOR_adjusted & prob_tinggi ke [0, 1]
skor_min = gdf_cent["SKOR_adjusted"].min()
skor_max = gdf_cent["SKOR_adjusted"].max()
gdf_cent["SKOR_norm"] = (gdf_cent["SKOR_adjusted"] - skor_min) / (skor_max - skor_min)

gdf_cent["ranking_score"] = (
    gdf_cent["prob_tinggi"] * 0.5 +
    gdf_cent["SKOR_norm"] * 0.3 +
    gdf_cent["poi_accessibility_norm"] * 0.2
)

print("\n  [10a] Ranking Methodology:")
print("         ranking_score = prob_tinggi × 0.5 + SKOR_norm × 0.3 + POI_access × 0.2")

# 10c. Investor Info Card
print("\n  [10b] Top 10 Lokasi Investasi (dengan Info Regulasi):")
print("  " + "-" * 100)

# Kolom untuk investor
investor_cols = [
    "NAMOBJ", "NAMZON", "KODZON",
    "SKORTOTALL", "poi_bonus", "SKOR_adjusted",
    "KDB_num", "KLB_num", "KDH_num", "KTB_num",
    "area_m2", "Luas_Ha",
    "predicted_label", "pred_proba", "ranking_score"
]

top10 = gdf_cent.nlargest(10, "ranking_score")

for i, (_, row) in enumerate(top10.iterrows(), 1):
    print(f"\n  #{i} — {row['NAMOBJ']}")
    print(f"      Zona      : {row['NAMZON']} ({row['KODZON']})")
    print(f"      Kategori  : {row['predicted_label'].upper()} (conf: {row['pred_proba']:.1%})")
    print(f"      SKOR      : Original={row['SKORTOTALL']:.1f} + POI Bonus={row['poi_bonus']:.2f} = Adjusted={row['SKOR_adjusted']:.1f}")
    print(f"      Regulasi  : KDB={row['KDB_num']:.0f}% | KLB={row['KLB_num']:.2f} | KDH={row['KDH_num']:.0f}% | KTB={row['KTB_num']:.0f}%")
    print(f"      Luas      : {row['Luas_Ha']:.2f} Ha ({row['area_m2']:.0f} m²)")
    print(f"      Ranking   : Score={row['ranking_score']:.3f}")

# 10d. Save full ranking
df_ranking = gdf_cent[investor_cols].copy()
df_ranking = df_ranking.sort_values("ranking_score", ascending=False).reset_index(drop=True)
df_ranking.index.name = "rank"

# Calculate KB & GFA for investor info
# KB (Koefisien Bangunan) ≈ KDB * KLB (approximate)
# GFA (Gross Floor Area) ≈ Luas_m2 * KLB
df_ranking["KB_est"] = df_ranking["KDB_num"] * df_ranking["KLB_num"] / 100
df_ranking["GFA_est"] = df_ranking["area_m2"] * df_ranking["KLB_num"]

# Reorder columns
rank_cols = [
    "NAMOBJ", "NAMZON", "KODZON", "predicted_label", "pred_proba",
    "SKORTOTALL", "poi_bonus", "SKOR_adjusted", "ranking_score",
    "KDB_num", "KLB_num", "KDH_num", "KTB_num", "KB_est", "GFA_est",
    "Luas_Ha", "area_m2"
]
df_ranking = df_ranking[[c for c in rank_cols if c in df_ranking.columns]]

df_ranking.to_csv(os.path.join(_OUT_DIR, "investment_ranking.csv"))
print(f"\n  [10c] Saved: investment_ranking.csv ({len(df_ranking)} zones)")


# ─────────────────────────────────────────────────────────────────────────────
# 11. INTERACTIVE MAP
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SECTION 11 — INTERACTIVE MAP")
print("=" * 80)

# Create map GeoDataFrame dari gdf_rdtr (bukan gdf_cent yang pakai centroid)
map_cols = [
    "NAMOBJ", "NAMZON", "KODZON", "geometry"
]
gdf_map = gdf_rdtr[map_cols].copy()

# Add prediction results
gdf_map["predicted_label"] = gdf_cent["predicted_label"].values
gdf_map["pred_proba"] = gdf_cent["pred_proba"].values
gdf_map["SKORTOTALL"] = gdf_cent["SKORTOTALL"].values
gdf_map["SKOR_adjusted"] = gdf_cent["SKOR_adjusted"].values
gdf_map["poi_bonus"] = gdf_cent["poi_bonus"].values
gdf_map["ranking_score"] = gdf_cent["ranking_score"].values

# Investor info
gdf_map["KDB_num"] = gdf_cent["KDB_num"].values
gdf_map["KLB_num"] = gdf_cent["KLB_num"].values
gdf_map["KDH_num"] = gdf_cent["KDH_num"].values
gdf_map["KTB_num"] = gdf_cent["KTB_num"].values
gdf_map["Luas_Ha"] = gdf_cent["Luas_Ha"].values

gdf_map_wgs = gdf_map.to_crs(epsg=4326).copy()
gdf_poi_wgs = gdf_poi.to_crs(epsg=4326).copy()

# Color mapping
cls_colors = {"Rendah": "#e74c3c", "Sedang": "#f39c12", "Tinggi": "#27ae60"}

def style_function(feature):
    val = feature["properties"]["predicted_label"]
    prob = feature["properties"]["pred_proba"]
    return {
        "fillColor": cls_colors.get(val, "#999999"),
        "color": "#2c3e50",
        "weight": 0.5,
        "fillOpacity": min(0.3 + 0.6 * prob, 0.9)
    }

# Create map
center_lat = gdf_map_wgs.geometry.centroid.y.mean()
center_lon = gdf_map_wgs.geometry.centroid.x.mean()

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=11,
    tiles="cartodbpositron"
)

# Add zones - gunakan data langsung tanpa json.loads
folium.GeoJson(
    gdf_map_wgs.to_json(),
    name="Zona Investasi",
    style_function=style_function,
    tooltip=GeoJsonTooltip(
        fields=["NAMOBJ", "NAMZON", "predicted_label", "pred_proba",
                "SKOR_adjusted", "poi_bonus", "KDB_num", "KLB_num"],
        aliases=["Nama:", "Zona:", "Kelas:", "Conf:",
                 "SKOR Adj:", "POI Bonus:", "KDB(%):", "KLB:"],
        localize=True
    )
).add_to(m)

# Add top 10 markers
gdf_top10_wgs = gdf_map_wgs.nlargest(10, "ranking_score")
for _, row in gdf_top10_wgs.iterrows():
    centroid = row.geometry.centroid
    popup_html = f"""
    <b>{row['NAMOBJ']}</b><br>
    Zona: {row['NAMZON']}<br>
    Kelas: <b>{row['predicted_label']}</b><br>
    Confidence: {row['pred_proba']:.1%}<br>
    SKOR Original: {row['SKORTOTALL']:.1f}<br>
    POI Bonus: +{row['poi_bonus']:.2f}<br>
    SKOR Adjusted: {row['SKOR_adjusted']:.1f}<br>
    <hr>
    <b>Regulasi Bangunan:</b><br>
    KDB: {row['KDB_num']:.0f}% | KLB: {row['KLB_num']:.2f}<br>
    KDH: {row['KDH_num']:.0f}% | KTB: {row['KTB_num']:.0f}%<br>
    Luas: {row['Luas_Ha']:.2f} Ha
    """
    folium.Marker(
        location=[centroid.y, centroid.x],
        popup=folium.Popup(popup_html, max_width=300),
        icon=folium.Icon(color="green", icon="star")
    ).add_to(m)

# Add POI cluster
poi_cluster = MarkerCluster(name="POI Points").add_to(m)
for _, row in gdf_poi_wgs.iterrows():
    folium.CircleMarker(
        location=[row.geometry.y, row.geometry.x],
        radius=3,
        color="#3498db",
        fill=True,
        fill_opacity=0.6,
        popup=f"<b>{row['name']}</b><br>Kategori: {row['kategori']}<br>Rating: {row['rating']}"
    ).add_to(poi_cluster)

# Legend
legend_html = """
<div style="position:fixed;bottom:20px;left:20px;z-index:9999;
background:white;padding:12px 16px;border-radius:8px;
border:1px solid #ccc;font-size:12px;line-height:1.8;">
<b>Investment Potential</b><br>
<i style="background:#27ae60;width:14px;height:14px;display:inline-block;border-radius:2px;"></i>&nbsp; Tinggi (High)<br>
<i style="background:#f39c12;width:14px;height:14px;display:inline-block;border-radius:2px;"></i>&nbsp; Sedang (Medium)<br>
<i style="background:#e74c3c;width:14px;height:14px;display:inline-block;border-radius:2px;"></i>&nbsp; Rendah (Low)<br>
<i style="color:green;">&#9733;</i>&nbsp; Top 10 Locations<br>
<i style="background:#3498db;width:14px;height:14px;display:inline-block;border-radius:50%;"></i>&nbsp; POI
</div>
"""
m.get_root().html.add_child(folium.Element(legend_html))
folium.LayerControl().add_to(m)

m.save(os.path.join(_OUT_DIR, "investment_map.html"))
print("  Saved: investment_map.html")


# ─────────────────────────────────────────────────────────────────────────────
# 12. SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PIPELINE COMPLETE!")
print("=" * 80)
print(f"\nOutput directory: {_OUT_DIR}")
print("\nGenerated Files:")
print("  " + "-" * 70)

outputs = [
    ("01_eda_skor_distribution.png", "Distribusi SKOR & boxplot"),
    ("02_eda_zona_distribution.png", "Distribusi Zona RDTR"),
    ("03_eda_poi_distribution.png", "Distribusi POI"),
    ("04_kategori_comparison.png", "Kategori original vs adjusted"),
    ("05_confusion_matrix.png", "Confusion Matrix"),
    ("06_feature_importance.png", "Feature Importance"),
    ("feature_importance.csv", "Feature Importance Ranking"),
    ("investment_ranking.csv", "FULL RANKING dengan info regulasi"),
    ("investment_map.html", "Interactive Map"),
]

for fname, desc in outputs:
    print(f"  ✅ {fname:35s}  ({desc})")

print("\n" + "=" * 80)
print("KEY INSIGHTS:")
print("=" * 80)
print(f"""
1. DATA SOURCE:
   - Training: final.csv ({len(gdf_rdtr)} zones)
   - POI: {len(gdf_poi)} points untuk proximity bonus

2. SKOR ADJUSTMENT:
   - SKOR Adjusted = SKORTOTALL + POI Bonus (0-{POI_BONUS_MAX})
   - {n_changed} zona berubah kategori ({100*n_changed/len(gdf_rdtr):.1f}%)
   - {n_upgrade} zona upgrade kategori (lebih dekat POI)

3. MODEL PERFORMANCE:
   - XGBoost Accuracy: {xgb_acc:.2%}
   - Top Feature: {imp_xgb.idxmax()} (importance={imp_xgb.max():.4f})

4. INVESTOR INFO:
   - Setiap zona dilengkapi info regulasi (KDB, KLB, KDH, KTB, KB, GFA)
   - Ranking mempertimbangkan: ML prediction, SKOR adjusted, & POI access

5. REKOMENDASI:
   - Investor dapat melihat regulasi bangunan per zona
   - Zona dekat POI memiliki nilai investasi lebih tinggi
   - Prioritaskan kategori "Tinggi" untuk investasi
""")

print("=" * 80)
