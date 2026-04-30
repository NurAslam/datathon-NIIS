"""
================================================================================
POI DATA MODEL
Data model for Point of Interest data
================================================================================
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict
import pandas as pd
import geopandas as gpd


@dataclass
class POIData:
    """Data class holding POI data and metadata."""

    raw_dataframe: pd.DataFrame = field(default_factory=pd.DataFrame)
    geodataframe: gpd.GeoDataFrame = field(default=None)

    # Metadata
    total_points: int = 0
    category_distribution: dict = field(default_factory=dict)
    category_groups: Dict[str, gpd.GeoDataFrame] = field(default_factory=dict)

    def __post_init__(self):
        if self.raw_dataframe is not None and len(self.raw_dataframe) > 0:
            self.total_points = len(self.raw_dataframe)
            self._update_category_distribution()

    def _update_category_distribution(self):
        """Update category distribution from raw dataframe."""
        if self.raw_dataframe is not None and "kategori" in self.raw_dataframe.columns:
            self.category_distribution = (
                self.raw_dataframe["kategori"].value_counts().to_dict()
            )

    def get_categories(self) -> List[str]:
        """Get all unique POI categories."""
        return list(self.category_distribution.keys()) if self.raw_dataframe is not None else []

    def get_pois_by_category(self, category: str) -> pd.DataFrame:
        """Get POIs filtered by category."""
        if self.raw_dataframe is not None and "kategori" in self.raw_dataframe.columns:
            return self.raw_dataframe[self.raw_dataframe["kategori"] == category]
        return pd.DataFrame()

    def get_category_count(self, category: str) -> int:
        """Get count of POIs in a specific category."""
        return self.category_distribution.get(category, 0)

    def to_dict(self) -> dict:
        """Convert metadata to dictionary for serialization."""
        return {
            "total_points": self.total_points,
            "category_distribution": self.category_distribution,
            "categories": self.get_categories(),
        }