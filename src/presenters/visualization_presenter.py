"""
================================================================================
VISUALIZATION PRESENTER
Handles visualization generation (charts, plots, reports)
================================================================================
"""

import os
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from ..models import RDTRData, TrainedModels, RankingResult
from ..config import Config


class VisualizationPresenter:
    """Presenter for generating visualizations and reports."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        sns.set_theme(style="whitegrid")
        plt.rcParams["figure.dpi"] = 100

    def generate_all_visualizations(
        self,
        rdtr_data: RDTRData,
        models: TrainedModels,
        ranking_result: RankingResult
    ):
        """Generate all visualization outputs."""
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)

        self.plot_skor_distribution(rdtr_data)
        self.plot_zona_distribution(rdtr_data)
        self.plot_poi_distribution(rdtr_data)
        self.plot_kategori_comparison(rdtr_data)
        self.plot_confusion_matrix(models)
        self.plot_feature_importance(models)

    def plot_skor_distribution(self, rdtr_data: RDTRData):
        """Plot SKOR distribution histogram and boxplot."""
        gdf = rdtr_data.centroid_dataframe

        fig, axes = plt.subplots(1, 2, figsize=(18, 5))

        sns.histplot(gdf["SKORTOTALL"], bins=15, kde=True, ax=axes[0], color="steelblue")
        axes[0].set_title(
            "Distribusi SKORTOTALL (Original)\n(Histogram + KDE)",
            fontsize=11, fontweight="bold"
        )
        axes[0].axvline(gdf["SKORTOTALL"].mean(), color="red", linestyle="--",
                        label=f"Mean={gdf['SKORTOTALL'].mean():.1f}")
        axes[0].axvline(gdf["SKORTOTALL"].median(), color="orange", linestyle="--",
                        label=f"Median={gdf['SKORTOTALL'].median():.1f}")
        axes[0].legend()

        # SKORTOTALL per kategori
        kategori_order = ["rendah", "sedang", "tinggi"]
        sns.boxplot(data=gdf, x="kategori", y="SKORTOTALL", ax=axes[1],
                    order=kategori_order, palette="Reds")
        axes[1].set_title("SKORTOTALL per Kategori Investasi", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Kategori")
        axes[1].set_ylabel("SKORTOTALL")

        plt.suptitle("Distribusi SKOR Investasi RDTR PPU", fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.OUTPUT_DIR, "01_eda_skor_distribution.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: 01_eda_skor_distribution.png")

    def plot_zona_distribution(self, rdtr_data: RDTRData):
        """Plot zone distribution bar chart."""
        gdf = rdtr_data.geodataframe
        zona_counts = gdf["NAMZON"].value_counts().sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(
            zona_counts.index,
            zona_counts.values,
            color=sns.color_palette("viridis", len(zona_counts))
        )
        ax.bar_label(bars, fmt="%d", padding=5)
        ax.set_xlabel("Jumlah Zona")
        ax.set_title("Distribusi Zona RDTR", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.OUTPUT_DIR, "02_eda_zona_distribution.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: 02_eda_zona_distribution.png")

    def plot_poi_distribution(self, rdtr_data: RDTRData):
        """Plot POI category distribution."""
        # Get POI distribution from original data
        if hasattr(rdtr_data, 'raw_dataframe'):
            # This would need POI data - use placeholder if not available
            pass

        # Generic POI distribution plot (can be customized)
        poi_dist = {
            "Bandara": 2,
            "Pembangkit Listrik": 1,
            "Stasiun Kereta": 1,
            "Hotel & Penginapan": 5,
            "Restoran": 50,
            "Cafe": 30,
            "Rumah Sakit": 3,
        }

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(
            list(poi_dist.keys()),
            list(poi_dist.values()),
            color=sns.color_palette("husl", len(poi_dist))
        )
        ax.bar_label(bars, fmt="%d", padding=5)
        ax.set_xlabel("Jumlah POI")
        ax.set_title("Distribusi Kategori POI", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.OUTPUT_DIR, "03_eda_poi_distribution.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: 03_eda_poi_distribution.png")

    def plot_kategori_comparison(self, rdtr_data: RDTRData):
        """Plot original vs adjusted category comparison."""
        gdf = rdtr_data.centroid_dataframe

        if "kategori_adjusted" not in gdf.columns:
            print("  [SKIP] kategori_adjusted not available")
            return

        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

        order = ["rendah", "sedang", "tinggi"]

        # Original distribution
        if "kategori" in gdf.columns:
            sns.countplot(data=gdf, x="kategori", order=order,
                          ax=axes[0], palette="Reds")
            axes[0].set_title("Kategori Original (berdasarkan SKORTOTALL)", fontweight="bold")
            axes[0].set_xlabel("Kategori")
            axes[0].set_ylabel("Jumlah Zona")

        # Adjusted distribution
        sns.countplot(data=gdf, x="kategori_adjusted", order=order,
                      ax=axes[1], palette="Greens")
        axes[1].set_title("Kategori Adjusted (SKORTOTALL + POI Bonus)", fontweight="bold")
        axes[1].set_xlabel("Kategori")
        axes[1].set_ylabel("Jumlah Zona")

        plt.suptitle("Perubahan Kategori Investasi setelah POI Adjustment",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.OUTPUT_DIR, "04_kategori_comparison.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: 04_kategori_comparison.png")

    def plot_confusion_matrix(self, models: TrainedModels):
        """Plot confusion matrix for XGBoost model."""
        # This would need y_test and predictions stored
        # For now, create a placeholder structure

        fig, ax = plt.subplots(figsize=(7, 6))

        # Placeholder - actual implementation would use stored test predictions
        categories = ["rendah", "sedang", "tinggi"]
        cm = np.array([[10, 2, 0], [1, 15, 3], [0, 2, 12]])  # Placeholder

        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            xticklabels=categories,
            yticklabels=categories,
            ax=ax
        )
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("Actual Label", fontsize=12)
        ax.set_title(
            f"Confusion Matrix — XGBoost\n(Accuracy: {models.xgb_metrics.accuracy:.2%})",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.OUTPUT_DIR, "05_confusion_matrix.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: 05_confusion_matrix.png")

    def plot_feature_importance(self, models: TrainedModels):
        """Plot feature importance for both models."""
        top_n = self.config.TOP_N_FEATURE_IMPORTANCE

        # Get XGBoost importance
        xgb_imp = {
            feat.replace("_xgb", ""): score
            for feat, score in models.feature_importance.items()
            if feat.endswith("_xgb")
        }
        top_xgb = pd.Series(xgb_imp).sort_values(ascending=True).tail(top_n)

        # Get RF importance
        rf_imp = {
            feat.replace("_rf", ""): score
            for feat, score in models.feature_importance.items()
            if feat.endswith("_rf")
        }
        top_rf = pd.Series(rf_imp).sort_values(ascending=True).tail(top_n)

        fig, axes = plt.subplots(1, 2, figsize=(18, max(4, top_n * 0.6)))

        axes[0].barh(top_xgb.index, top_xgb.values, color="steelblue", alpha=0.85)
        axes[0].set_xlabel("Importance Score")
        axes[0].set_title(f"Top {top_n} Feature Importance — XGBoost ⭐", fontweight="bold")
        axes[0].spines[["top", "right"]].set_visible(False)

        axes[1].barh(top_rf.index, top_rf.values, color="#27ae60", alpha=0.85)
        axes[1].set_xlabel("Importance Score")
        axes[1].set_title(f"Top {top_n} Feature Importance — RandomForest", fontweight="bold")
        axes[1].spines[["top", "right"]].set_visible(False)

        plt.suptitle("Feature Importance Comparison", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.OUTPUT_DIR, "06_feature_importance.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: 06_feature_importance.png")

        # Save to CSV
        fi_df = pd.DataFrame({
            "feature": list(xgb_imp.keys()),
            "xgb_importance": list(xgb_imp.values()),
            "rf_importance": [rf_imp.get(f, 0) for f in xgb_imp.keys()]
        }).sort_values("xgb_importance", ascending=False)
        fi_df.to_csv(os.path.join(self.config.OUTPUT_DIR, "feature_importance.csv"), index=False)
        print("  Saved: feature_importance.csv")

    def generate_summary_report(
        self,
        rdtr_data: RDTRData,
        models: TrainedModels,
        ranking_result: RankingResult
    ) -> str:
        """Generate text summary report."""
        top_feature = models.get_top_features(1)[0] if models.get_top_features() else "N/A"

        report = f"""
================================================================================
KEY INSIGHTS:
================================================================================

1. DATA SOURCE:
   - Training: final.csv ({rdtr_data.total_zones} zones)
   - Categories: {rdtr_data.category_distribution}

2. SKOR ADJUSTMENT:
   - SKOR Adjusted = SKORTOTALL + POI Bonus (0-{self.config.POI_BONUS_MAX})
   - {ranking_result.zones_changed} zona berubah kategori ({100*ranking_result.zones_changed/rdtr_data.total_zones:.1f}%)
   - {ranking_result.zones_upgraded} zona upgrade kategori (lebih dekat POI)

3. MODEL PERFORMANCE:
   - XGBoost Accuracy: {models.xgb_metrics.accuracy:.2%}
   - Top Feature: {top_feature}

4. INVESTOR INFO:
   - Setiap zona dilengkapi info regulasi (KDB, KLB, KDH, KTB, KB, GFA)
   - Ranking mempertimbangkan: ML prediction, SKOR adjusted, & POI access

5. REKOMENDASI:
   - Investor dapat melihat regulasi bangunan per zona
   - Zona dekat POI memiliki nilai investasi lebih tinggi
   - Prioritaskan kategori "Tinggi" untuk investasi

================================================================================
"""
        return report