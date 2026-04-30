"""
==================================================================================
STEP 2: AZURE ML TRAINING PIPELINE
==================
Script training menggunakan dataset dari Azure ML Workspace.

Dataset names:
  - POI (version 1)
  - RDTR (version 1)

Jalankan di Azure ML Compute Instance Jupyter Notebook
==================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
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

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available")

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD DATA DARI AZURE ML
# ─────────────────────────────────────────────
print("=" * 70)
print("SECTION 1 — DATA LOADING DARI AZURE ML")
print("=" * 70)

from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

ml_client = MLClient.from_config(credential=DefaultAzureCredential())

# Load POI dataset
print("\n  [1a] Loading POI dataset...")
data_poi = ml_client.data.get("POI", version="1")
df_poi = pd.read_csv(data_poi.path)
print(f"  ✅ POI loaded: {len(df_poi)} rows")
print(f"  Columns: {list(df_poi.columns)}")

# Load RDTR dataset (menggunakan MLTable)
print("\n  [1b] Loading RDTR dataset...")
import mltable
data_rdtr = ml_client.data.get("RDTR", version="1")
path = {'folder': data_rdtr.path}
tbl = mltable.from_delimited_files(paths=[path])
df_raw = tbl.to_pandas_dataframe()
print(f"  ✅ RDTR loaded: {len(df_raw)} rows x {len(df_raw.columns)} cols")

# Hapus kolom tidak diperlukan
cols_to_drop = []
if "Unnamed: 0" in df_raw.columns:
    cols_to_drop.append("Unnamed: 0")
if "Keterangan" in df_raw.columns:
    cols_to_drop.append("Keterangan")

for col in cols_to_drop:
    df_raw = df_raw.drop(columns=[col])
    print(f"  Dropped: {col}")

# Parse WKT geometry
print("\n  [1c] Parsing WKT geometry...", end="", flush=True)
df_raw["_geom_parsed"] = df_raw["geometry"].apply(_wkt.loads)
print(" done")

gdf_rdtr = gpd.GeoDataFrame(
    df_raw.drop(columns=["geometry"]),
    geometry=df_raw["_geom_parsed"],
    crs="EPSG:32750"
)

# POI GeoDataFrame
gdf_poi = gpd.GeoDataFrame(
    df_poi,
    geometry=gpd.points_from_xy(df_poi.longitude, df_poi.latitude),
    crs="EPSG:4326"
)

print(f"  RDTR CRS: {gdf_rdtr.crs}")
print(f"  POI CRS: {gdf_poi.crs}")

# Target distribution
print("\n  Target Distribution:")
for kategori, count in gdf_rdtr["kategori"].value_counts().items():
    pct = 100 * count / len(gdf_rdtr)
    print(f"    {kategori:8s}: {count:4d} zones ({pct:5.1f}%)")

# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 2 — DATA CLEANING")
print("=" * 70)

bad_geom = gdf_rdtr.geometry.isnull().sum() + gdf_rdtr.geometry.is_empty.sum()
gdf_rdtr = gdf_rdtr[gdf_rdtr.geometry.notna() & ~gdf_rdtr.geometry.is_empty].copy()
print(f"  Geometry cleaning: {bad_geom} removed | {len(gdf_rdtr)} remaining")

for col in ["sk_KLB", "sk_KDB", "sk_KDH", "sk_KTB",
            "SKORTOTALL", "KDB_num", "KLB_num", "KDH_num", "KTB_num"]:
    if col in gdf_rdtr.columns:
        null_count = gdf_rdtr[col].isnull().sum()
        if null_count > 0:
            median_val = gdf_rdtr[col].median()
            gdf_rdtr[col] = gdf_rdtr[col].fillna(median_val)

df_poi["kategori"] = df_poi["kategori"].astype(str).str.strip()
gdf_poi = gpd.GeoDataFrame(
    df_poi.drop_duplicates(subset=["name", "latitude", "longitude"]),
    geometry=gpd.points_from_xy(df_poi.longitude, df_poi.latitude),
    crs="EPSG:4326"
)

print(f"  RDTR zones: {len(gdf_rdtr)} | POI points: {len(gdf_poi)}")

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 3 — FEATURE ENGINEERING")
print("=" * 70)

gdf_rdtr["centroid"] = gdf_rdtr.geometry.centroid
gdf_cent = gdf_rdtr.set_geometry("centroid").copy()
gdf_cent_proj = gdf_cent.to_crs(gdf_rdtr.crs)
gdf_poi_proj = gdf_poi.to_crs(gdf_rdtr.crs)

print("  Calculating POI distance features...")
gdf_join = gpd.sjoin_nearest(
    gdf_cent_proj, gdf_poi_proj, how="left", distance_col="distance_to_poi"
)

for cat in gdf_poi["kategori"].unique():
    col_name = f"dist_{cat.lower().replace(' ', '_').replace('&', 'and')}"
    subset = gdf_join[gdf_join["kategori_right"] == cat]
    dist_series = subset.groupby(subset.index)["distance_to_poi"].min()
    gdf_cent[col_name] = dist_series.reindex(gdf_cent.index).fillna(50000)
    print(f"    ✅ {col_name}")

print("  Calculating POI density features...")
poi_groups = {cat: gdf_poi[gdf_poi["kategori"] == cat] for cat in gdf_poi["kategori"].unique()}

for radius_km in [5, 10, 20]:
    r = radius_km * 1000
    for cat, poi_gdf in poi_groups.items():
        col_name = f"poi_{cat.lower().replace(' ', '_').replace('&', 'and')}_{radius_km}km"
        poi_proj = poi_gdf.to_crs(gdf_rdtr.crs)
        gdf_cent[col_name] = gdf_cent.geometry.apply(
            lambda x: (poi_proj.geometry.distance(x) <= r).sum()
        )

print("  Calculating POI accessibility score...")
poi_weights = {
    "Bandara": 0.25, "Pembangkit Listrik": 0.20,
    "Jaringan Listrik": 0.15, "Stasiun Kereta": 0.15,
    "Hotel & Penginapan": 0.10, "Restoran": 0.05,
    "Cafe": 0.05, "Rumah Makan": 0.03, "Rumah Sakit": 0.02,
}

eps = 1e-6
accessibility_scores = []
for cat, weight in poi_weights.items():
    col_dist = f"dist_{cat.lower().replace(' ', '_').replace('&', 'and')}"
    if col_dist in gdf_cent.columns:
        acc_score = weight / (eps + gdf_cent[col_dist] / 1000)
        accessibility_scores.append(acc_score)

if accessibility_scores:
    gdf_cent["poi_accessibility_score"] = pd.concat(accessibility_scores, axis=1).sum(axis=1)
else:
    gdf_cent["poi_accessibility_score"] = 0.0

gdf_cent["poi_bonus"] = np.log1p(gdf_cent["poi_accessibility_score"])

acc_min = gdf_cent["poi_accessibility_score"].min()
acc_max = gdf_cent["poi_accessibility_score"].max()
if acc_max - acc_min > 0:
    gdf_cent["poi_accessibility_norm"] = (
        (gdf_cent["poi_accessibility_score"] - acc_min) / (acc_max - acc_min)
    )
else:
    gdf_cent["poi_accessibility_norm"] = 0.0

print(f"  POI Bonus: mean={gdf_cent['poi_bonus'].mean():.2f}")
gdf_cent["SKOR_adjusted"] = gdf_cent["SKORTOTALL"] + gdf_cent["poi_bonus"]

# ─────────────────────────────────────────────
# 4. MODELING
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 4 — MODELING")
print("=" * 70)

le = LabelEncoder()
le.fit(["rendah", "sedang", "tinggi"])
gdf_cent["target"] = le.transform(gdf_cent["kategori"])

exclude_from_features = {
    "geometry", "centroid", "_geom_parsed",
    "OBJECTID", "NAMOBJ", "NAMZON", "KODZON", "KODSZN",
    "JNSRPR", "KODEWP", "KODSWP", "KODBLK", "WADMKC", "WADMKD",
    "KKOP_1", "KRB_03", "TEB_05", "CAGBUD", "RESAIR", "KSMPDN", "NOTHPR",
    "KDB", "KLB", "KDH", "KTB",
    "B_Zona", "B_Subzona", "B_KRB",
    "skor_obj", "skor_akhr",
    "SKORTOTALL",
    "kategori", "kategori_original", "kategori_adjusted",
    "target", "predicted_class", "predicted_label", "pred_proba",
}

feature_candidates = [c for c in gdf_cent.columns if c not in exclude_from_features]
valid_features = []
for col in feature_candidates:
    if gdf_cent[col].dtype.kind not in "ifuf":
        continue
    if gdf_cent[col].isna().all():
        continue
    if gdf_cent[col].std() == 0:
        continue
    valid_features.append(col)

print(f"  Features: {len(valid_features)} total")

X = gdf_cent[valid_features].fillna(0).astype(float)
y = gdf_cent["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

best_model = None
best_name = None
best_acc = 0
best_f1 = 0

if XGBOOST_AVAILABLE:
    print("\n  Training XGBoost...")
    xgb_clf = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="mlogloss", random_state=42, use_label_encoder=False
    )
    xgb_clf.fit(X_train, y_train)
    pred_xgb = xgb_clf.predict(X_test)
    xgb_acc = accuracy_score(y_test, pred_xgb)
    xgb_f1  = f1_score(y_test, pred_xgb, average="weighted")
    xgb_prec = precision_score(y_test, pred_xgb, average="weighted")
    xgb_rec  = recall_score(y_test, pred_xgb, average="weighted")
    print(f"  XGBoost → Accuracy: {xgb_acc:.4f} | F1: {xgb_f1:.4f}")
    best_model = xgb_clf
    best_acc   = xgb_acc
    best_f1    = xgb_f1
    best_name  = "XGBoost"

print("\n  Training RandomForest...")
rf_clf = RandomForestClassifier(
    n_estimators=200, max_depth=10, min_samples_leaf=5,
    class_weight="balanced", random_state=42, n_jobs=-1
)
rf_clf.fit(X_train, y_train)
pred_rf = rf_clf.predict(X_test)
rf_acc = accuracy_score(y_test, pred_rf)
rf_f1  = f1_score(y_test, pred_rf, average="weighted")
print(f"  RandomForest → Accuracy: {rf_acc:.4f} | F1: {rf_f1:.4f}")

if best_model is None or rf_acc > best_acc:
    best_model = rf_clf
    best_acc   = rf_acc
    best_f1    = rf_f1
    best_name  = "RandomForest"

print(f"\n  🏆 Best Model: {best_name} (Acc={best_acc:.4f}, F1={best_f1:.4f})")

print("\n  Classification Report:")
pred_best = best_model.predict(X_test)
print(classification_report(y_test, pred_best, target_names=le.classes_))

# Confusion matrix
print("  Generating confusion matrix...")
cm = confusion_matrix(y_test, pred_best)
fig, ax = plt.subplots(figsize=(7, 6))
cm_norm = cm / cm.sum(axis=1, keepdims=True)
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlGnBu",
            xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
ax.set_title(f"Confusion Matrix — {best_name}\n(Accuracy: {best_acc:.2%})", fontsize=13)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print(f"  ✅ Saved: {OUTPUT_DIR}/confusion_matrix.png")

# Feature importance
print("  Generating feature importance...")
imp_best = pd.Series(best_model.feature_importances_, index=valid_features).sort_values(ascending=True)
top_n = 5
top_features = imp_best.tail(top_n)

fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(top_features.index, top_features.values, color="steelblue", alpha=0.85)
ax.set_xlabel("Importance Score")
ax.set_title(f"Top {top_n} Feature Importance — {best_name}", fontsize=13, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
plt.close()
print(f"  ✅ Saved: {OUTPUT_DIR}/feature_importance.png")

# ─────────────────────────────────────────────
# 5. RANKING & PREDICTION
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 5 — RANKING & PREDICTION")
print("=" * 70)

gdf_cent["predicted_class"] = best_model.predict(X)
gdf_cent["pred_proba"] = best_model.predict_proba(X).max(axis=1)
gdf_cent["predicted_label"] = le.inverse_transform(gdf_cent["predicted_class"])
gdf_cent["prob_tinggi"] = best_model.predict_proba(X)[:, list(le.classes_).index("tinggi")]

skor_min = gdf_cent["SKOR_adjusted"].min()
skor_max = gdf_cent["SKOR_adjusted"].max()
gdf_cent["SKOR_norm"] = (gdf_cent["SKOR_adjusted"] - skor_min) / (skor_max - skor_min)

gdf_cent["ranking_score"] = (
    gdf_cent["prob_tinggi"] * 0.5 +
    gdf_cent["SKOR_norm"] * 0.3 +
    gdf_cent["poi_accessibility_norm"] * 0.2
)

investor_cols = [
    "NAMOBJ", "NAMZON", "KODZON",
    "SKORTOTALL", "poi_bonus", "SKOR_adjusted",
    "KDB_num", "KLB_num", "KDH_num", "KTB_num",
    "area_m2", "Luas_Ha",
    "predicted_label", "pred_proba", "ranking_score"
]
df_ranking = gdf_cent[investor_cols].copy()
df_ranking = df_ranking.sort_values("ranking_score", ascending=False).reset_index(drop=True)
df_ranking.index.name = "rank"

df_ranking["KB_est"] = df_ranking["KDB_num"] * df_ranking["KLB_num"] / 100
df_ranking["GFA_est"] = df_ranking["area_m2"] * df_ranking["KLB_num"]

rank_cols = [
    "NAMOBJ", "NAMZON", "KODZON", "predicted_label", "pred_proba",
    "SKORTOTALL", "poi_bonus", "SKOR_adjusted", "ranking_score",
    "KDB_num", "KLB_num", "KDH_num", "KTB_num", "KB_est", "GFA_est",
    "Luas_Ha", "area_m2"
]
df_ranking = df_ranking[[c for c in rank_cols if c in df_ranking.columns]]
df_ranking.to_csv(os.path.join(OUTPUT_DIR, "investment_ranking.csv"))
print(f"  ✅ Saved: investment_ranking.csv ({len(df_ranking)} zones)")

fi_df = pd.DataFrame({
    "feature": imp_best.index,
    "importance": imp_best.values
}).sort_values("importance", ascending=False)
fi_df.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)
print(f"  ✅ Saved: feature_importance.csv")

# Save model
import pickle
model_path = os.path.join(OUTPUT_DIR, "best_model.pkl")
model_artifacts = {
    "model": best_model,
    "label_encoder": le,
    "valid_features": valid_features,
    "poi_weights": poi_weights,
    "model_name": best_name,
    "accuracy": best_acc,
    "f1_score": best_f1,
}
with open(model_path, "wb") as f:
    pickle.dump(model_artifacts, f)
print(f"  ✅ Model saved: best_model.pkl")

# ─────────────────────────────────────────────
# 6. SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("✅ TRAINING COMPLETE!")
print("=" * 70)
print(f"""
MODEL PERFORMANCE:
  Algorithm  : {best_name}
  Accuracy   : {best_acc:.4f}
  F1-Score   : {best_f1:.4f}
  Features   : {len(valid_features)}

OUTPUTS di {OUTPUT_DIR}/:
  📊 confusion_matrix.png
  📊 feature_importance.png
  📊 feature_importance.csv
  📋 investment_ranking.csv
  🤖 best_model.pkl
""")

print("=" * 70)
print("TOP 10 LOKASI INVESTASI:")
print("=" * 70)
top10 = df_ranking.head(10)
for i, (_, row) in enumerate(top10.iterrows(), 1):
    print(f"\n  #{i} — {row['NAMOBJ']}")
    print(f"      Zona      : {row['NAMZON']}")
    print(f"      Kategori  : {row['predicted_label'].upper()} (conf: {row['pred_proba']:.1%})")
    print(f"      SKOR      : {row['SKOR_adjusted']:.1f}")
    print(f"      Luas      : {row['Luas_Ha']:.2f} Ha")
    print(f"      Ranking   : {row['ranking_score']:.3f}")