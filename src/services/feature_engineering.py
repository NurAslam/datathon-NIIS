"""
================================================================================
FEATURE ENGINEERING SERVICE
Handles spatial feature extraction and POI proximity calculations
================================================================================
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from typing import Dict, Optional

from ..models import RDTRData, POIData
from ..config import Config


class FeatureEngineeringService:
    """Service for feature engineering and spatial calculations."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()

    def extract_centroid(self, rdtr_data: RDTRData) -> RDTRData:
        """
        Extract centroid from RDTR geometries and add to GeoDataFrame.

        Args:
            rdtr_data: RDTRData object with geometry

        Returns:
            RDTRData: RDTRData with centroid column added
        """
        gdf = rdtr_data.geodataframe.copy()
        gdf["centroid"] = gdf.geometry.centroid
        rdtr_data.geodataframe = gdf
        rdtr_data.centroid_dataframe = gdf.copy()
        return rdtr_data

    def calculate_poi_distance_features(
        self,
        rdtr_data: RDTRData,
        poi_data: POIData
    ) -> RDTRData:
        """
        Calculate minimum distance from each zone centroid to POI categories.

        Args:
            rdtr_data: RDTRData object
            poi_data: POIData object

        Returns:
            RDTRData: RDTRData with distance features added
        """
        print("\n  [6b] Calculating POI Distance Features with sjoin_nearest...")

        gdf_cent = rdtr_data.centroid_dataframe.copy()
        gdf_cent_proj = gdf_cent.to_crs(rdtr_data.geodataframe.crs)
        gdf_poi_proj = poi_data.geodataframe.to_crs(rdtr_data.geodataframe.crs)

        # Join nearest
        gdf_join = gpd.sjoin_nearest(
            gdf_cent_proj,
            gdf_poi_proj,
            how="left",
            distance_col="distance_to_poi"
        )

        # Create distance columns per POI category
        for cat in poi_data.get_categories():
            col_name = f"dist_{cat.lower().replace(' ', '_').replace('&', 'and')}"
            subset = gdf_join[gdf_join["kategori_right"] == cat]
            dist_series = subset.groupby(subset.index)["distance_to_poi"].min()
            gdf_cent[col_name] = dist_series.reindex(gdf_cent.index).fillna(50000)
            print(f"         {col_name}: done")

        rdtr_data.centroid_dataframe = gdf_cent
        return rdtr_data

    def calculate_poi_density_features(
        self,
        rdtr_data: RDTRData,
        poi_data: POIData
    ) -> RDTRData:
        """
        Count POI points within radius from each zone centroid.

        Args:
            rdtr_data: RDTRData object
            poi_data: POIData object

        Returns:
            RDTRData: RDTRData with POI density features added
        """
        print("\n  [6c] Calculating POI Density Features...")

        gdf_cent = rdtr_data.centroid_dataframe.copy()
        gdf_poi_proj = poi_data.geodataframe.to_crs(rdtr_data.geodataframe.crs)
        poi_groups = {
            cat: gdf_poi_proj[gdf_poi_proj["kategori"] == cat]
            for cat in poi_data.get_categories()
        }

        for radius_km in self.config.POI_RADIUS_KM:
            r = radius_km * 1000
            for cat, poi_gdf in poi_groups.items():
                col_name = f"poi_{cat.lower().replace(' ', '_').replace('&', 'and')}_{radius_km}km"
                poi_proj = poi_gdf.to_crs(rdtr_data.geodataframe.crs)
                gdf_cent[col_name] = gdf_cent.geometry.apply(
                    lambda x, p=poi_proj, rad=r: self._count_in_radius(x, p.geometry, rad)
                )
                total = gdf_cent[col_name].sum()
                if total > 0:
                    print(f"         {col_name:40s}: total={total}")

        rdtr_data.centroid_dataframe = gdf_cent
        return rdtr_data

    def _count_in_radius(self, pt, targets, radius_m: float) -> int:
        """Count targets within radius."""
        if targets.empty:
            return 0
        return (targets.distance(pt) <= radius_m).sum()

    def calculate_accessibility_score(
        self,
        rdtr_data: RDTRData,
        poi_data: POIData
    ) -> RDTRData:
        """
        Calculate POI accessibility score for each zone.

        Score = sum of (weight / (1 + distance_km)) for all POI categories.

        Args:
            rdtr_data: RDTRData object
            poi_data: POIData object

        Returns:
            RDTRData: RDTRData with accessibility score added
        """
        print("\n  [6d] Calculating POI Accessibility Score...")

        gdf_cent = rdtr_data.centroid_dataframe.copy()
        accessibility_scores = []

        for cat, weight in self.config.POI_WEIGHTS.items():
            col_dist = f"dist_{cat.lower().replace(' ', '_').replace('&', 'and')}"
            if col_dist in gdf_cent.columns:
                # Use log scaling: closer POI = higher score
                # Formula: weight * log1p(50 / (dist_km + 0.1))
                dist_km = gdf_cent[col_dist] / 1000
                dist_km = dist_km.clip(lower=0.1, upper=50)  # Cap between 0.1-50 km
                acc_score = weight * np.log1p(50 / (dist_km + 0.1))
                accessibility_scores.append(acc_score)

        if accessibility_scores:
            gdf_cent["poi_accessibility_score"] = pd.concat(accessibility_scores, axis=1).sum(axis=1)
            print(f"         POI Accessibility Score: mean={gdf_cent['poi_accessibility_score'].mean():.4f}")
            print(f"         POI Accessibility Score: min={gdf_cent['poi_accessibility_score'].min():.4f}, max={gdf_cent['poi_accessibility_score'].max():.4f}")
        else:
            gdf_cent["poi_accessibility_score"] = 0.0
            print("         No POI accessibility features computed")

        rdtr_data.centroid_dataframe = gdf_cent
        return rdtr_data

    def calculate_poi_bonus(self, rdtr_data: RDTRData) -> RDTRData:
        """
        Calculate POI bonus score (0-5 points) based on accessibility.

        Bonus = log1p(accessibility_score) for smooth scaling.

        Args:
            rdtr_data: RDTRData object

        Returns:
            RDTRData: RDTRData with POI bonus added
        """
        print("\n  [6e] Calculating POI Bonus Score...")

        gdf_cent = rdtr_data.centroid_dataframe.copy()
        acc_min = gdf_cent["poi_accessibility_score"].min()
        acc_max = gdf_cent["poi_accessibility_score"].max()
        acc_range = acc_max - acc_min

        # Normalize accessibility score to [0, 1]
        if acc_range > 0:
            gdf_cent["poi_accessibility_norm"] = (
                (gdf_cent["poi_accessibility_score"] - acc_min) / acc_range
            )
        else:
            gdf_cent["poi_accessibility_norm"] = 0.0

        # Normalize to 0-5 range
        score_min = gdf_cent["poi_accessibility_score"].min()
        score_max = gdf_cent["poi_accessibility_score"].max()
        score_range = score_max - score_min

        if score_range > 0:
            gdf_cent["poi_bonus"] = 5.0 * (gdf_cent["poi_accessibility_score"] - score_min) / score_range
        else:
            gdf_cent["poi_bonus"] = 0.0

        print(f"         POI Bonus (0-5 scale):")
        print(f"         mean={gdf_cent['poi_bonus'].mean():.2f}, "
              f"min={gdf_cent['poi_bonus'].min():.2f}, "
              f"max={gdf_cent['poi_bonus'].max():.2f}")

        rdtr_data.centroid_dataframe = gdf_cent
        return rdtr_data

    def process_all_features(
        self,
        rdtr_data: RDTRData,
        poi_data: POIData
    ) -> RDTRData:
        """
        Run all feature engineering steps.

        Args:
            rdtr_data: RDTRData object
            poi_data: POIData object

        Returns:
            RDTRData: RDTRData with all features added
        """
        print("\n" + "=" * 80)
        print("SECTION 6 — FEATURE ENGINEERING (SPATIAL & POI PROXIMITY)")
        print("=" * 80)

        print("  [6a] Centroid extracted")
        rdtr_data = self.extract_centroid(rdtr_data)

        rdtr_data = self.calculate_poi_distance_features(rdtr_data, poi_data)
        rdtr_data = self.calculate_poi_density_features(rdtr_data, poi_data)
        rdtr_data = self.calculate_accessibility_score(rdtr_data, poi_data)
        rdtr_data = self.calculate_poi_bonus(rdtr_data)

        return rdtr_data