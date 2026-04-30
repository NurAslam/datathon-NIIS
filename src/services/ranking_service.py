"""
================================================================================
RANKING SERVICE
Handles investment ranking calculations and classification adjustments
================================================================================
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple

from ..models import RDTRData, RankingResult, TrainedModels
from ..config import Config


class RankingService:
    """Service for calculating investment rankings and reclassification."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.result = RankingResult()

    def calculate_adjusted_skor(self, rdtr_data: RDTRData) -> RDTRData:
        """
        Calculate adjusted SKOR with POI bonus.

        Adjusted SKOR = SKORTOTALL + poi_bonus

        Args:
            rdtr_data: RDTRData with SKORTOTALL and poi_bonus

        Returns:
            RDTRData with SKOR_adjusted column
        """
        print("\n" + "=" * 80)
        print("SECTION 7 — ADJUSTED SKOR & REKLASIFIKASI")
        print("=" * 80)

        gdf_cent = rdtr_data.centroid_dataframe.copy()
        gdf_cent["SKOR_adjusted"] = gdf_cent["SKORTOTALL"] + gdf_cent["poi_bonus"]

        # Comparison stats
        print("\n  [7a] SKOR Comparison:")
        print(f"  {'Metric':<20}  {'SKORTOTALL':>12}  {'Adjusted':>12}  {'Delta':>12}")
        print(f"  {'-' * 58}")
        for stat in ["mean", "min", "max", "std"]:
            orig = getattr(gdf_cent["SKORTOTALL"], stat)()
            adj = getattr(gdf_cent["SKOR_adjusted"], stat)()
            delta = adj - orig
            print(f"  {stat:<20}  {orig:>12.2f}  {adj:>12.2f}  {delta:>+12.2f}")

        rdtr_data.centroid_dataframe = gdf_cent
        return rdtr_data

    def reclassify_zones(self, rdtr_data: RDTRData) -> RDTRData:
        """
        Reclassify zones based on adjusted SKOR.

        Uses quantile-based thresholds (33% and 67%).

        Args:
            rdtr_data: RDTRData with SKOR_adjusted

        Returns:
            RDTRData with kategori_adjusted column
        """
        gdf_cent = rdtr_data.centroid_dataframe.copy()

        print("\n  [7b] Reklasifikasi Kategori Investasi...")

        # Determine thresholds based on distribution
        q33 = gdf_cent["SKOR_adjusted"].quantile(0.33)
        q67 = gdf_cent["SKOR_adjusted"].quantile(0.67)

        print(f"         Threshold (quantile):")
        print(f"         Rendah    : SKOR_adjusted <= {q33:.2f}")
        print(f"         Sedang    : {q33:.2f} < SKOR_adjusted <= {q67:.2f}")
        print(f"         Tinggi    : SKOR_adjusted > {q67:.2f}")

        def reclassify(skor):
            if skor <= q33:
                return "rendah"
            elif skor <= q67:
                return "sedang"
            else:
                return "tinggi"

        gdf_cent["kategori_original"] = gdf_cent["kategori"].copy()
        gdf_cent["kategori_adjusted"] = gdf_cent["SKOR_adjusted"].apply(reclassify)

        # Store thresholds
        self.result.threshold_rendah = q33
        self.result.threshold_sedang = q67

        # Compare original vs adjusted
        print("\n  [7c] Kategori Change Summary:")
        comparison = pd.crosstab(
            gdf_cent["kategori_original"],
            gdf_cent["kategori_adjusted"],
            margins=True
        )
        print(comparison.to_string())

        # Count changes
        n_changed = (gdf_cent["kategori_original"] != gdf_cent["kategori_adjusted"]).sum()
        n_upgrade = (
            ((gdf_cent["kategori_original"] == "rendah") &
             (gdf_cent["kategori_adjusted"].isin(["sedang", "tinggi"]))).sum() +
            ((gdf_cent["kategori_original"] == "sedang") &
             (gdf_cent["kategori_adjusted"] == "tinggi")).sum()
        )

        self.result.zones_changed = n_changed
        self.result.zones_upgraded = n_upgrade

        print(f"\n         Total zones changed: {n_changed} ({100*n_changed/len(gdf_cent):.1f}%)")
        print(f"         Upgraded (due to POI): {n_upgrade}")

        rdtr_data.centroid_dataframe = gdf_cent
        return rdtr_data

    def calculate_ranking(
        self,
        rdtr_data: RDTRData,
        models: TrainedModels
    ) -> RankingResult:
        """
        Calculate investment ranking scores.

        ranking_score = prob_tinggi × 0.5 + SKOR_norm × 0.3 + POI_access × 0.2

        Args:
            rdtr_data: RDTRData with predictions
            models: Trained model objects

        Returns:
            RankingResult with rankings
        """
        print("\n" + "=" * 80)
        print("SECTION 10 — INVESTOR INFORMATION & RANKING")
        print("=" * 80)

        gdf_cent = rdtr_data.centroid_dataframe.copy()

        # Make predictions
        X = gdf_cent[models.valid_features].fillna(0).astype(float)
        gdf_cent["predicted_class"] = models.xgb_model.predict(X)
        gdf_cent["pred_proba"] = models.xgb_model.predict_proba(X).max(axis=1)
        gdf_cent["predicted_label"] = models.label_encoder.inverse_transform(
            gdf_cent["predicted_class"]
        )

        # Get probability for "tinggi" class
        tinggi_idx = list(models.label_encoder.classes_).index("tinggi")
        gdf_cent["prob_tinggi"] = models.xgb_model.predict_proba(X)[:, tinggi_idx]

        # Normalize scores to [0, 1]
        skor_min = gdf_cent["SKOR_adjusted"].min()
        skor_max = gdf_cent["SKOR_adjusted"].max()
        gdf_cent["SKOR_norm"] = (gdf_cent["SKOR_adjusted"] - skor_min) / (skor_max - skor_min)

        # Calculate composite ranking score
        gdf_cent["ranking_score"] = (
            gdf_cent["prob_tinggi"] * self.config.RANKING_WEIGHTS["prob_tinggi"] +
            gdf_cent["SKOR_norm"] * self.config.RANKING_WEIGHTS["skor_norm"] +
            gdf_cent["poi_accessibility_norm"] * self.config.RANKING_WEIGHTS["poi_access"]
        )

        print("\n  [10a] Ranking Methodology:")
        print("         ranking_score = prob_tinggi × 0.5 + SKOR_norm × 0.3 + POI_access × 0.2")

        # Store back to rdtr_data
        rdtr_data.centroid_dataframe = gdf_cent

        # Create ranking dataframe
        ranking_cols = [
            "NAMOBJ", "NAMZON", "KODZON",
            "SKORTOTALL", "poi_bonus", "SKOR_adjusted",
            "KDB_num", "KLB_num", "KDH_num", "KTB_num",
            "area_m2", "Luas_Ha",
            "predicted_label", "pred_proba", "ranking_score"
        ]

        ranking_cols = [c for c in ranking_cols if c in gdf_cent.columns]
        df_ranking = gdf_cent[ranking_cols].copy()

        # Sort by ranking score
        df_ranking = df_ranking.sort_values("ranking_score", ascending=False).reset_index(drop=True)
        df_ranking.index.name = "rank"

        # Calculate KB & GFA estimates
        if "KDB_num" in df_ranking.columns and "KLB_num" in df_ranking.columns:
            df_ranking["KB_est"] = df_ranking["KDB_num"] * df_ranking["KLB_num"] / 100
        if "area_m2" in df_ranking.columns and "KLB_num" in df_ranking.columns:
            df_ranking["GFA_est"] = df_ranking["area_m2"] * df_ranking["KLB_num"]

        self.result.ranking_dataframe = df_ranking
        self.result.top_10 = df_ranking.head(10)
        self.result.top_5 = df_ranking.head(5)
        self.result.total_zones = len(df_ranking)

        # Score stats
        self.result.score_stats = {
            "mean": gdf_cent["ranking_score"].mean(),
            "std": gdf_cent["ranking_score"].std(),
            "min": gdf_cent["ranking_score"].min(),
            "max": gdf_cent["ranking_score"].max(),
        }

        # Print top 10
        self._print_top_10(gdf_cent)

        return self.result

    def _print_top_10(self, gdf_cent: pd.DataFrame):
        """Print top 10 investment locations."""
        print("\n  [10b] Top 10 Lokasi Investasi (dengan Info Regulasi):")
        print("  " + "-" * 100)

        top10 = gdf_cent.nlargest(10, "ranking_score")

        for i, (_, row) in enumerate(top10.iterrows(), 1):
            print(f"\n  #{i} — {row['NAMOBJ']}")
            print(f"      Zona      : {row['NAMZON']} ({row['KODZON']})")
            print(f"      Kategori  : {row['predicted_label'].upper()} (conf: {row['pred_proba']:.1%})")
            print(f"      SKOR      : Original={row['SKORTOTALL']:.1f} + POI Bonus={row['poi_bonus']:.2f} = Adjusted={row['SKOR_adjusted']:.1f}")
            print(f"      Regulasi  : KDB={row['KDB_num']:.0f}% | KLB={row['KLB_num']:.2f} | KDH={row['KDH_num']:.0f}% | KTB={row['KTB_num']:.0f}%")
            print(f"      Luas      : {row['Luas_Ha']:.2f} Ha ({row['area_m2']:.0f} m²)")
            print(f"      Ranking   : Score={row['ranking_score']:.3f}")

    def save_ranking(self, filename: str = "investment_ranking.csv") -> str:
        """
        Save ranking results to CSV.

        Args:
            filename: Output filename

        Returns:
            str: Path to saved file
        """
        if self.result.ranking_dataframe is None:
            raise ValueError("No ranking results to save. Run calculate_ranking first.")

        output_path = self.config.OUTPUT_DIR / filename
        self.result.ranking_dataframe.to_csv(output_path)
        print(f"\n  [10c] Saved: {output_path} ({len(self.result.ranking_dataframe)} zones)")

        return str(output_path)

    def get_top_investments(self, n: int = 10, category: str = None) -> pd.DataFrame:
        """
        Get top N investments, optionally filtered by category.

        Args:
            n: Number of results
            category: Filter by category (None = all)

        Returns:
            DataFrame of top investments
        """
        if self.result.ranking_dataframe is None:
            raise ValueError("No ranking results. Run calculate_ranking first.")

        df = self.result.ranking_dataframe.head(n)

        if category:
            df = df[df["predicted_label"] == category]

        return df