"""
================================================================================
CONFIGURATION MODULE
Centralized configuration using dataclasses for easy maintenance
================================================================================
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass
class Config:
    """Main configuration class for the entire application."""

    # Project paths
    PROJECT_ROOT: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    SHAPE_DIR: Path = field(init=False)
    POI_PATH: Path = field(init=False)
    OUTPUT_DIR: Path = field(init=False)
    MODEL_DIR: Path = field(init=False)
    CACHE_DIR: Path = field(init=False)

    def __post_init__(self):
        self.SHAPE_DIR = self.PROJECT_ROOT / "rdtr-data"
        self.POI_PATH = self.PROJECT_ROOT / "poi.csv"
        self.OUTPUT_DIR = self.PROJECT_ROOT / "output"
        self.MODEL_DIR = self.PROJECT_ROOT / "models"
        self.CACHE_DIR = self.PROJECT_ROOT / "cache"

        # Ensure directories exist
        for directory in [self.OUTPUT_DIR, self.MODEL_DIR, self.CACHE_DIR]:
            directory.mkdir(parents=True, exist_ok=True)

    # Feature importance display
    TOP_N_FEATURE_IMPORTANCE: int = 5

    # POI settings
    POI_BONUS_MAX: float = 2.0

    # POI Weights (investment importance by category)
    POI_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        "Bandara": 0.25,
        "Pembangkit Listrik": 0.20,
        "Jaringan Listrik": 0.15,
        "Stasiun Kereta": 0.15,
        "Hotel & Penginapan": 0.10,
        "Restoran": 0.05,
        "Cafe": 0.05,
        "Rumah Makan": 0.03,
        "Rumah Sakit": 0.02,
    })

    # Model hyperparameters
    XGBOOST_PARAMS: Dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "mlogloss",
        "random_state": 42,
        "use_label_encoder": False,
    })

    RANDOMFOREST_PARAMS: Dict = field(default_factory=lambda: {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_leaf": 5,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    })

    # Ranking weights
    RANKING_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        "prob_tinggi": 0.5,
        "skor_norm": 0.3,
        "poi_access": 0.2,
    })

    # Target categories
    CATEGORIES: list = field(default_factory=lambda: ["rendah", "sedang", "tinggi"])

    # Excluded columns from features
    EXCLUDED_COLUMNS: set = field(default_factory=lambda: {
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
    })

    # Visualization colors
    COLORS: Dict[str, str] = field(default_factory=lambda: {
        "rendah": "#e74c3c",
        "sedang": "#f39c12",
        "tinggi": "#27ae60",
        "low": "#e74c3c",
        "medium": "#f39c12",
        "high": "#27ae60",
    })

    # POI density radius (km)
    POI_RADIUS_KM: list = field(default_factory=lambda: [5, 10, 20])

    def get_model_path(self, model_name: str) -> Path:
        """Get path for saving/loading a model."""
        return self.MODEL_DIR / f"{model_name}.pkl"

    def get_cache_path(self, cache_name: str) -> Path:
        """Get path for caching intermediate data."""
        return self.CACHE_DIR / f"{cache_name}.pkl"


# Global config instance
config = Config()