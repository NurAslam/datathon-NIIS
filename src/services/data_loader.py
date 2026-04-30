"""
================================================================================
DATA LOADER SERVICE
Handles loading and initial parsing of RDTR and POI data
================================================================================
"""

import os
import pandas as pd
import geopandas as gpd
from shapely import wkt
from typing import Optional

from ..models import RDTRData, POIData
from ..config import Config


class DataLoaderService:
    """Service for loading and parsing data from various sources."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()

    def load_rdtr_data(self) -> RDTRData:
        """
        Load RDTR data from final.csv and parse geometry.

        Returns:
            RDTRData: Loaded RDTR data with parsed geometry
        """
        print("\n" + "=" * 80)
        print("SECTION 3 — DATA LOADING")
        print("=" * 80)

        print("\n  [3a] Loading final.csv...")
        csv_path = os.path.join(self.config.SHAPE_DIR, "final.csv")

        df_raw = pd.read_csv(csv_path)

        # Drop unnecessary columns
        cols_to_drop = ["Unnamed: 0", "Keterangan"]
        for col in cols_to_drop:
            if col in df_raw.columns:
                df_raw = df_raw.drop(columns=[col])
                print(f"         Dropped: {col}")

        print(f"         Final CSV loaded: {len(df_raw)} rows x {len(df_raw.columns)} cols")

        # Parse WKT geometry
        print(f"  [3b] Parsing WKT geometry...", end="", flush=True)
        bad_geom = df_raw["geometry"].apply(lambda g: wkt.loads(g).is_empty).sum()
        df_raw["_geom_parsed"] = df_raw["geometry"].apply(wkt.loads)
        print(f" done ({bad_geom} empty geometries)")

        gdf_rdtr = gpd.GeoDataFrame(
            df_raw.drop(columns=["geometry"]),
            geometry=df_raw["_geom_parsed"],
            crs="EPSG:32750"
        )
        print(f"         RDTR CRS: {gdf_rdtr.crs}")

        # Display target distribution
        print(f"\n  [3d] Target Distribution (from final.csv 'kategori'):")
        for kategori, count in gdf_rdtr['kategori'].value_counts().items():
            pct = 100 * count / len(gdf_rdtr)
            print(f"         {kategori:8s}: {count:4d} zones ({pct:5.1f}%)")

        rdtr_data = RDTRData(
            raw_dataframe=df_raw,
            geodataframe=gdf_rdtr,
            total_zones=len(gdf_rdtr),
            category_distribution=gdf_rdtr['kategori'].value_counts().to_dict()
        )

        return rdtr_data

    def load_poi_data(self) -> POIData:
        """
        Load POI data from poi.csv.

        Returns:
            POIData: Loaded POI data with geometry
        """
        print(f"  [3c] Loading POI data...")
        df_poi = pd.read_csv(self.config.POI_PATH)
        print(f"         POI loaded: {len(df_poi)} rows")
        print(f"         Kategori POI: {dict(df_poi['kategori'].value_counts())}")

        # Convert to GeoDataFrame
        gdf_poi = gpd.GeoDataFrame(
            df_poi,
            geometry=gpd.points_from_xy(df_poi.longitude, df_poi.latitude),
            crs="EPSG:4326"
        )
        print(f"         POI CRS: {gdf_poi.crs}")

        poi_data = POIData(
            raw_dataframe=df_poi,
            geodataframe=gdf_poi,
            total_points=len(df_poi),
            category_distribution=df_poi['kategori'].value_counts().to_dict()
        )

        return poi_data

    def load_all(self) -> tuple:
        """
        Load both RDTR and POI data.

        Returns:
            tuple: (RDTRData, POIData)
        """
        rdtr_data = self.load_rdtr_data()
        poi_data = self.load_poi_data()
        return rdtr_data, poi_data