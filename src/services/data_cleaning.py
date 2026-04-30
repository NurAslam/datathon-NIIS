"""
================================================================================
DATA CLEANING SERVICE
Handles data cleaning and preprocessing
================================================================================
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from typing import List, Optional

from ..models import RDTRData, POIData
from ..config import Config


class DataCleaningService:
    """Service for cleaning and preprocessing data."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()

    def clean_rdtr_data(self, rdtr_data: RDTRData) -> RDTRData:
        """
        Clean RDTR data: handle geometry, fill missing values, etc.

        Args:
            rdtr_data: RDTRData object with raw data

        Returns:
            RDTRData: Cleaned RDTR data
        """
        print("\n" + "=" * 80)
        print("SECTION 5 — DATA CLEANING")
        print("=" * 80)

        gdf_rdtr = rdtr_data.geodataframe.copy()

        # 5.1 Clean geometry
        orig_count = len(gdf_rdtr)
        bad_geom = gdf_rdtr.geometry.isnull().sum() + gdf_rdtr.geometry.is_empty.sum()
        gdf_rdtr = gdf_rdtr[gdf_rdtr.geometry.notna() & ~gdf_rdtr.geometry.is_empty].copy()
        print(f"  [5.1] Geometry cleaning: {bad_geom} removed | {len(gdf_rdtr)} remaining")

        # 5.2 Fill missing numeric with median
        print(f"  [5.2] Handling missing values...")
        numeric_cols = ["sk_KLB", "sk_KDB", "sk_KDH", "sk_KTB", "SKORTOTALL", "KDB_num", "KLB_num", "KDH_num", "KTB_num"]
        for col in numeric_cols:
            if col in gdf_rdtr.columns:
                null_count = gdf_rdtr[col].isnull().sum()
                if null_count > 0:
                    median_val = gdf_rdtr[col].median()
                    gdf_rdtr[col] = gdf_rdtr[col].fillna(median_val)
                    print(f"         {col:15s}: {null_count} nulls → filled with median={median_val}")

        # Update RDTRData
        rdtr_data.geodataframe = gdf_rdtr
        rdtr_data.total_zones = len(gdf_rdtr)
        rdtr_data._update_category_distribution()

        print(f"\n  CLEANING SUMMARY:")
        print(f"  - RDTR zones: {len(gdf_rdtr)}")

        return rdtr_data

    def clean_poi_data(self, poi_data: POIData) -> POIData:
        """
        Clean POI data: validate coordinates, remove duplicates.

        Args:
            poi_data: POIData object with raw data

        Returns:
            POIData: Cleaned POI data
        """
        df_poi = poi_data.raw_dataframe.copy()

        # 5.3 Normalize kategori POI
        df_poi["kategori"] = df_poi["kategori"].astype(str).str.strip()

        # 5.4 Validate coordinates
        invalid_lat = (~df_poi["latitude"].between(-90, 90)).sum()
        invalid_lon = (~df_poi["longitude"].between(-180, 180)).sum()
        print(f"  [5.3] POI coordinate validation: lat={invalid_lat}, lon={invalid_lon} invalid")

        # 5.5 Remove duplicates
        dup_poi = df_poi.duplicated(subset=["name", "latitude", "longitude"]).sum()
        df_poi = df_poi.drop_duplicates(subset=["name", "latitude", "longitude"]).copy()
        print(f"  [5.4] Duplicate POI removed: {dup_poi}")

        # Recreate GeoDataFrame
        gdf_poi = gpd.GeoDataFrame(
            df_poi,
            geometry=gpd.points_from_xy(df_poi.longitude, df_poi.latitude),
            crs="EPSG:4326"
        )

        # Update POIData
        poi_data.raw_dataframe = df_poi
        poi_data.geodataframe = gdf_poi
        poi_data.total_points = len(df_poi)
        poi_data._update_category_distribution()

        print(f"  - POI points: {len(gdf_poi)}")

        return poi_data

    def get_valid_features(self, gdf: gpd.GeoDataFrame) -> List[str]:
        """
        Get valid feature columns from GeoDataFrame.

        Filters out excluded, non-numeric, all-NaN, and zero-variance columns.

        Args:
            gdf: GeoDataFrame to extract features from

        Returns:
            list: List of valid feature column names
        """
        exclude_from_features = self.config.EXCLUDED_COLUMNS
        feature_candidates = [c for c in gdf.columns if c not in exclude_from_features]

        # Filter: only numeric, not all-NaN, not zero-variance
        valid_features = []
        for col in feature_candidates:
            if gdf[col].dtype.kind not in "ifuf":  # Skip non-numeric
                continue
            if gdf[col].isna().all():  # Skip all-NaN
                continue
            if gdf[col].std() == 0:  # Skip zero-variance
                continue
            valid_features.append(col)

        return valid_features