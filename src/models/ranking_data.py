"""
================================================================================
RANKING DATA MODEL
Data model for investment ranking results
================================================================================
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict
import pandas as pd


@dataclass
class RankingResult:
    """Data class holding investment ranking results."""

    ranking_dataframe: Optional[pd.DataFrame] = None

    # Top rankings
    top_10: Optional[pd.DataFrame] = None
    top_5: Optional[pd.DataFrame] = None

    # Metadata
    total_zones: int = 0
    zones_upgraded: int = 0
    zones_changed: int = 0

    # Score thresholds
    threshold_rendah: float = 0.0
    threshold_sedang: float = 0.0
    threshold_tinggi: float = 0.0

    # Summary statistics
    score_stats: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.ranking_dataframe is not None:
            self.total_zones = len(self.ranking_dataframe)

    def get_top_zones(self, n: int = 10) -> pd.DataFrame:
        """Get top N zones by ranking score."""
        if self.ranking_dataframe is not None:
            return self.ranking_dataframe.nlargest(n, "ranking_score")
        return pd.DataFrame()

    def get_zones_by_category(self, category: str) -> pd.DataFrame:
        """Get zones filtered by predicted category."""
        if self.ranking_dataframe is not None and "predicted_label" in self.ranking_dataframe.columns:
            return self.ranking_dataframe[
                self.ranking_dataframe["predicted_label"] == category
            ]
        return pd.DataFrame()

    def to_dict(self) -> dict:
        """Convert metadata to dictionary."""
        return {
            "total_zones": self.total_zones,
            "zones_upgraded": self.zones_upgraded,
            "zones_changed": self.zones_changed,
            "thresholds": {
                "rendah": self.threshold_rendah,
                "sedang": self.threshold_sedang,
                "tinggi": self.threshold_tinggi,
            },
            "score_stats": self.score_stats,
        }