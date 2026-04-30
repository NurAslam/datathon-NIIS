"""
================================================================================
MODEL DATA MODELS
Data models for trained models and their metrics
================================================================================
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier


@dataclass
class ModelMetrics:
    """Data class holding model evaluation metrics."""

    accuracy: float = 0.0
    f1_score: float = 0.0
    precision: float = 0.0
    recall: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
            "precision": self.precision,
            "recall": self.recall,
        }

    def __str__(self) -> str:
        return (
            f"Accuracy: {self.accuracy:.4f} | "
            f"F1-Score: {self.f1_score:.4f} | "
            f"Precision: {self.precision:.4f} | "
            f"Recall: {self.recall:.4f}"
        )


@dataclass
class TrainedModels:
    """Data class holding trained models and their metadata."""

    # Model instances
    xgb_model: Optional[XGBClassifier] = None
    rf_model: Optional[RandomForestClassifier] = None
    label_encoder: Optional[LabelEncoder] = None

    # Model metrics
    xgb_metrics: ModelMetrics = field(default_factory=ModelMetrics)
    rf_metrics: ModelMetrics = field(default_factory=ModelMetrics)

    # Feature information
    valid_features: list = field(default_factory=list)
    feature_importance: Dict[str, float] = field(default_factory=dict)

    # Model state
    is_trained: bool = False
    training_date: Optional[str] = None

    def get_best_model(self) -> Any:
        """Get the best performing model based on F1 score."""
        if self.xgb_metrics.f1_score >= self.rf_metrics.f1_score:
            return self.xgb_model
        return self.rf_model

    def get_best_metrics(self) -> ModelMetrics:
        """Get the best performing model's metrics."""
        if self.xgb_metrics.f1_score >= self.rf_metrics.f1_score:
            return self.xgb_metrics
        return self.rf_metrics

    def predict(self, X) -> Any:
        """Make predictions using the best model."""
        if self.is_trained and self.xgb_model is not None:
            return self.xgb_model.predict(X)
        raise ValueError("Models not trained yet. Call train() first.")

    def predict_proba(self, X) -> Any:
        """Make probability predictions using the best model."""
        if self.is_trained and self.xgb_model is not None:
            return self.xgb_model.predict_proba(X)
        raise ValueError("Models not trained yet. Call train() first.")

    def get_top_features(self, n: int = 5) -> list:
        """Get top N most important features."""
        if not self.feature_importance:
            return []
        sorted_features = sorted(
            self.feature_importance.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_features[:n]