"""
==================================================================================
STEP 1: PERSIAPAN DATA - UPLOAD KE AZURE ML
==================
Upload dataset dari komputer lokal ke Azure ML Datastore

BEFORE RUNNING:
1. Pastikan final.csv dan poi.csv ada di folder yang sama dengan script ini
2. Install: pip install azure-ai-ml azure-identity
3. Jalankan: python 01_upload_dataset.py
==================================================================================
"""

import os

# ─────────────────────────────────────────────
# KONFIGURASI - GANTI DENGAN DATA ANDA
# ─────────────────────────────────────────────
SUBSCRIPTION_ID = "b11d2519-5089-46e3-a113-ce8f834e29a1"
RESOURCE_GROUP  = "Test"
WORKSPACE_NAME  = "nuraslam"

# Path ke file data lokal - CEK APAKAH FILE ADA
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_CSV  = os.path.join(SCRIPT_DIR, "final.csv")
POI_CSV    = os.path.join(SCRIPT_DIR, "poi.csv")

print("=" * 70)
print("STEP 1: Cek file yang akan di-upload")
print("=" * 70)

# Cek file ada atau tidak
if os.path.exists(FINAL_CSV):
    size_mb = os.path.getsize(FINAL_CSV) / (1024 * 1024)
    print(f"  ✅ final.csv ditemukan: {size_mb:.1f} MB")
else:
    print(f"  ❌ final.csv TIDAK ditemukan di: {FINAL_CSV}")
    print("     → Upload file ini ke compute instance dulu!")

if os.path.exists(POI_CSV):
    size_kb = os.path.getsize(POI_CSV) / 1024
    print(f"  ✅ poi.csv ditemukan: {size_kb:.1f} KB")
else:
    print(f"  ❌ poi.csv TIDAK ditemukan di: {POI_CSV}")
    print("     → Upload file ini ke compute instance dulu!")

# ─────────────────────────────────────────────
# CONNECT KE AZURE ML
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 2: Koneksi ke Azure ML Workspace")
print("=" * 70)

from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
from azure.ai.ml.entities import Data
from azure.ai.ml.constants import AssetTypes

credential = DefaultAzureCredential()
ml_client = MLClient(
    subscription_id=SUBSCRIPTION_ID,
    resource_group=RESOURCE_GROUP,
    workspace_name=WORKSPACE_NAME,
    credential=credential
)

print(f"✅ Connected to workspace: {WORKSPACE_NAME}")
print(f"   Resource Group: {RESOURCE_GROUP}")

# ─────────────────────────────────────────────
# UPLOAD DATASET - METODE YANG BENAR
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 3: Upload Dataset ke Azure ML")
print("=" * 70)

# Cek apakah file ada dulu
if not os.path.exists(FINAL_CSV):
    print("\n❌ ERROR: final.csv tidak ditemukan!")
    print("   Solusi:")
    print("   1. Download final.csv dari komputer lokal ke compute instance")
    print("   2. Atau gunakan Azure ML Studio UI untuk upload dataset")
    print("\n   CARA UPLOAD VIA STUDIO UI:")
    print("   1. Buka https://ml.azure.com")
    print("   2. Data → Data assets → + Create")
    print("   3. Upload final.csv dan poi.csv")
    exit(1)

# Ambil default datastore
print("\n  Mendapatkan default datastore...")
datastore = ml_client.datastores.get_default()
print(f"  Datastore: {datastore.name}")

# Upload final.csv
print("\n  [3a] Upload final.csv...")
try:
    # Hapus dataset lama kalau ada
    try:
        ml_client.data.get(name="rdtr_final_zones", version="1.0.0")
        ml_client.data.delete(name="rdtr_final_zones", version="1.0.0")
        print("     Hapus versi lama: rdtr_final_zones v1.0.0")
    except:
        pass

    # Upload dengan path yang benar (file:// prefix untuk local files)
    data_final = Data(
        name="rdtr_final_zones",
        version="1.0.0",
        description="RDTR PPU Zoning data with investment category labels",
        path=f"file://{FINAL_CSV}",
        type=AssetTypes.URI_FILE
    )
    ml_client.data.create_or_update(data_final)
    print("  ✅ Uploaded: rdtr_final_zones (final.csv)")

except Exception as e:
    print(f"  ⚠️  Error uploading final.csv: {e}")
    print("     → Dataset mungkin sudah ada. Lanjut ke poi.csv...")

# Upload poi.csv
print("\n  [3b] Upload poi.csv...")
try:
    # Hapus dataset lama
    try:
        ml_client.data.get(name="poi_google_maps", version="1.0.0")
        ml_client.data.delete(name="poi_google_maps", version="1.0.0")
        print("     Hapus versi lama: poi_google_maps v1.0.0")
    except:
        pass

    data_poi = Data(
        name="poi_google_maps",
        version="1.0.0",
        description="Point of Interest dari Google Maps - Penajam Paser Utara",
        path=f"file://{POI_CSV}",
        type=AssetTypes.URI_FILE
    )
    ml_client.data.create_or_update(data_poi)
    print("  ✅ Uploaded: poi_google_maps (poi.csv)")

except Exception as e:
    print(f"  ⚠️  Error uploading poi.csv: {e}")

# Verifikasi upload
print("\n" + "=" * 70)
print("STEP 4: Verifikasi Dataset")
print("=" * 70)
try:
    datasets = ml_client.data.list()
    print("  Dataset di Azure ML Workspace:")
    for ds in datasets:
        print(f"    - {ds.name} (v{ds.version})")
except Exception as e:
    print(f"  ⚠️  Cannot list datasets: {e}")

print("\n" + "=" * 70)
print("✅ SELESAI!")
