"""
================================================================================
RDTR DATA MODEL
Data model for RDTR zoning data
================================================================================
"""

from dataclasses import dataclass, field
from typing import Optional, List
import pandas as pd
import geopandas as gpd


@dataclass
class RDTRData:
    """Data class holding RDTR zoning data and metadata."""

    raw_dataframe: pd.DataFrame = field(default_factory=pd.DataFrame)
    geodataframe: gpd.GeoDataFrame = field(default=None)
    centroid_dataframe: Optional[gpd.GeoDataFrame] = None

    # Metadata
    total_zones: int = 0
    category_distribution: dict = field(default_factory=dict)

    # Processed features
    valid_features: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.geodataframe is not None:
            self.total_zones = len(self.geodataframe)
            self._update_category_distribution()

    def _update_category_distribution(self):
        """Update category distribution from geodataframe."""
        if self.geodataframe is not None and "kategori" in self.geodataframe.columns:
            self.category_distribution = (
                self.geodataframe["kategori"].value_counts().to_dict()
            )

    def get_column_names(self) -> List[str]:
        """Get all column names from raw dataframe."""
        return self.raw_dataframe.columns.tolist() if self.raw_dataframe is not None else []

    def has_column(self, column_name: str) -> bool:
        """Check if a column exists in raw dataframe."""
        return column_name in self.raw_dataframe.columns

    def get_zones_by_category(self, category: str) -> gpd.GeoDataFrame:
        """Get zones filtered by investment category."""
        if self.geodataframe is not None and "kategori" in self.geodataframe.columns:
            return self.geodataframe[self.geodataframe["kategori"] == category]
        return gpd.GeoDataFrame()

    def to_dict(self) -> dict:
        """Convert metadata to dictionary for serialization."""
        return {
            "total_zones": self.total_zones,
            "category_distribution": self.category_distribution,
            "valid_features": self.valid_features,
            "columns": self.get_column_names(),
        }