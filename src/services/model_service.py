"""
================================================================================
MODEL SERVICE
Handles ML model training, evaluation, and persistence with joblib
================================================================================
"""

import os
from datetime import datetime
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib

from ..models import RDTRData, TrainedModels, ModelMetrics
from ..config import Config


class ModelService:
    """Service for training ML models and managing model lifecycle."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.models = TrainedModels()

    def train_models(self, rdtr_data: RDTRData) -> TrainedModels:
        """
        Train XGBoost and RandomForest classifiers.

        Args:
            rdtr_data: RDTRData with features and target

        Returns:
            TrainedModels: Trained model objects and metrics
        """
        print("\n" + "=" * 80)
        print("SECTION 8 — MODELING (KLASIFIKASI INVESTASI)")
        print("=" * 80)

        gdf_cent = rdtr_data.centroid_dataframe.copy()

        # Prepare target
        print("\n  [8a] Target Variable: kategori")
        le = LabelEncoder()
        le.fit(self.config.CATEGORIES)
        gdf_cent["target"] = le.transform(gdf_cent["kategori"])
        print(f"         Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

        # Prepare features
        print("\n  [8b] Feature Selection...")
        valid_features = [col for col in gdf_cent.columns
                         if col not in self.config.EXCLUDED_COLUMNS]

        # Filter valid features
        filtered_features = []
        for col in valid_features:
            if gdf_cent[col].dtype.kind not in "ifuf":
                continue
            if gdf_cent[col].isna().all():
                continue
            if gdf_cent[col].std() == 0:
                continue
            filtered_features.append(col)

        self.models.valid_features = filtered_features
        print(f"         Total features: {len(filtered_features)}")

        # Split data
        X = gdf_cent[filtered_features].fillna(0).astype(float)
        y = gdf_cent["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"\n  [8c] Train-Test Split:")
        print(f"         Train: {len(X_train)} zones")
        print(f"         Test:  {len(X_test)} zones")

        # Train XGBoost
        print("\n  [8d] XGBoost Classifier (PRIMARY MODEL)")
        xgb_clf = XGBClassifier(**self.config.XGBOOST_PARAMS)
        xgb_clf.fit(X_train, y_train)
        pred_xgb = xgb_clf.predict(X_test)

        self.models.xgb_model = xgb_clf
        self.models.xgb_metrics = self._calculate_metrics(y_test, pred_xgb)
        self.models.label_encoder = le

        print(f"         Accuracy  : {self.models.xgb_metrics.accuracy:.4f}")
        print(f"         F1-Score  : {self.models.xgb_metrics.f1_score:.4f}")
        print(f"         Precision : {self.models.xgb_metrics.precision:.4f}")
        print(f"         Recall    : {self.models.xgb_metrics.recall:.4f}")

        # Train RandomForest
        print("\n  [8e] RandomForest Classifier (COMPARATIVE)")
        rf_clf = RandomForestClassifier(**self.config.RANDOMFOREST_PARAMS)
        rf_clf.fit(X_train, y_train)
        pred_rf = rf_clf.predict(X_test)

        self.models.rf_model = rf_clf
        self.models.rf_metrics = self._calculate_metrics(y_test, pred_rf)

        print(f"         Accuracy  : {self.models.rf_metrics.accuracy:.4f}")
        print(f"         F1-Score  : {self.models.rf_metrics.f1_score:.4f}")

        # Classification report
        print("\n  [8f] Classification Report (XGBoost — PRIMARY):")
        print(classification_report(y_test, pred_xgb, target_names=le.classes_))

        # Feature importance
        self._extract_feature_importance(xgb_clf, rf_clf)

        self.models.is_trained = True
        self.models.training_date = datetime.now().isoformat()

        # Store centroid dataframe for predictions
        self._centroids = gdf_cent
        self._X = X
        self._y = y

        return self.models

    def _calculate_metrics(self, y_true, y_pred) -> ModelMetrics:
        """Calculate classification metrics."""
        return ModelMetrics(
            accuracy=accuracy_score(y_true, y_pred),
            f1_score=f1_score(y_true, y_pred, average='weighted'),
            precision=precision_score(y_true, y_pred, average='weighted'),
            recall=recall_score(y_true, y_pred, average='weighted')
        )

    def _extract_feature_importance(self, xgb_model, rf_model):
        """Extract and store feature importance."""
        imp_xgb = pd.Series(
            xgb_model.feature_importances_,
            index=self.models.valid_features
        )
        imp_rf = pd.Series(
            rf_model.feature_importances_,
            index=self.models.valid_features
        )

        self.models.feature_importance = {
            f"{feat}_xgb": imp_xgb[feat] for feat in self.models.valid_features
        }
        self.models.feature_importance.update({
            f"{feat}_rf": imp_rf[feat] for feat in self.models.valid_features
        })

        print("\n  [MODEL COMPARISON]")
        print(f"  XGBoost      → Accuracy: {self.models.xgb_metrics.accuracy:.4f}, "
              f"F1: {self.models.xgb_metrics.f1_score:.4f}")
        print(f"  RandomForest → Accuracy: {self.models.rf_metrics.accuracy:.4f}, "
              f"F1: {self.models.rf_metrics.f1_score:.4f}")

    def save_models(self, filename: str = None) -> str:
        """
        Save trained models to disk using joblib.

        Args:
            filename: Custom filename (default: "investment_model.pkl")

        Returns:
            str: Path to saved model file
        """
        if not self.models.is_trained:
            raise ValueError("No trained models to save. Train models first.")

        if filename is None:
            filename = f"investment_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"

        model_path = self.config.MODEL_DIR / filename

        save_data = {
            "xgb_model": self.models.xgb_model,
            "rf_model": self.models.rf_model,
            "label_encoder": self.models.label_encoder,
            "valid_features": self.models.valid_features,
            "feature_importance": self.models.feature_importance,
            "xgb_metrics": self.models.xgb_metrics,
            "rf_metrics": self.models.rf_metrics,
            "config": self.config,
            "training_date": self.models.training_date,
        }

        joblib.dump(save_data, model_path)
        print(f"\n  [SAVE] Models saved to: {model_path}")

        return str(model_path)

    def load_models(self, model_path: str) -> TrainedModels:
        """
        Load trained models from disk using joblib.

        Args:
            model_path: Path to saved model file

        Returns:
            TrainedModels: Loaded model objects
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        print(f"\n  [LOAD] Loading models from: {model_path}")
        save_data = joblib.load(model_path)

        self.models.xgb_model = save_data["xgb_model"]
        self.models.rf_model = save_data["rf_model"]
        self.models.label_encoder = save_data["label_encoder"]
        self.models.valid_features = save_data["valid_features"]
        self.models.feature_importance = save_data["feature_importance"]
        self.models.xgb_metrics = save_data["xgb_metrics"]
        self.models.rf_metrics = save_data["rf_metrics"]
        self.models.is_trained = True
        self.models.training_date = save_data.get("training_date", "unknown")

        print(f"         Models loaded successfully (trained on: {self.models.training_date})")
        print(f"         XGBoost Metrics: {self.models.xgb_metrics}")
        print(f"         Features: {len(self.models.valid_features)}")

        return self.models

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions using the trained XGBoost model.

        Args:
            X: Feature DataFrame

        Returns:
            Tuple of (predictions, probabilities)
        """
        if not self.models.is_trained:
            raise ValueError("Models not trained yet. Train or load models first.")

        pred = self.models.xgb_model.predict(X)
        proba = self.models.xgb_model.predict_proba(X)

        return pred, proba

    def get_feature_importance(self, top_n: int = None) -> pd.DataFrame:
        """
        Get feature importance as DataFrame.

        Args:
            top_n: Number of top features to return (None = all)

        Returns:
            DataFrame with feature importance
        """
        if not self.models.feature_importance:
            raise ValueError("No feature importance available. Train models first.")

        # Extract XGBoost importance
        xgb_imp = {
            feat.replace("_xgb", ""): score
            for feat, score in self.models.feature_importance.items()
            if feat.endswith("_xgb")
        }

        df = pd.DataFrame.from_dict(xgb_imp, orient='index', columns=['importance'])
        df = df.sort_values('importance', ascending=False)

        if top_n:
            df = df.head(top_n)

        return df

    def get_top_features(self, n: int = 5) -> list:
        """Get top N most important features."""
        return self.models.get_top_features(n)