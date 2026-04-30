"""
================================================================================
MAIN PIPELINE — AI-Powered Location Intelligence System
Datathon 2026 — Investment Location Ranking MVP OOP
================================================================================

Modular OOP Architecture:
- Models: Data structures (RDTR, POI, TrainedModels, RankingResult)
- Services: Business logic (data loading, cleaning, features, ML, ranking)
- Presenters: Output formatting (visualizations, maps, reports)
- Utils: Persistence (joblib save/load)

Usage:
    python main.py              # Full pipeline
    python main.py --load-model  # Load existing model and predict
    python main.py --train-only  # Train models only (skip visualizations)
================================================================================
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.services import (
    DataLoaderService,
    DataCleaningService,
    FeatureEngineeringService,
    ModelService,
    RankingService,
)
from src.presenters import VisualizationPresenter, MapPresenter


def run_full_pipeline(config: Config):
    """Execute the full ML pipeline."""
    print("\n" + "=" * 80)
    print("AI-POWERED LOCATION INTELLIGENCE SYSTEM — DATATHON 2026")
    print("MVP OOP Modular Pipeline")
    print("=" * 80)

    # ── 1. DATA LOADING ──────────────────────────────────────────────────────
    data_loader = DataLoaderService(config)
    rdtr_data = data_loader.load_rdtr_data()
    poi_data = data_loader.load_poi_data()

    # ── 2. DATA CLEANING ────────────────────────────────────────────────────
    cleaner = DataCleaningService(config)
    rdtr_data = cleaner.clean_rdtr_data(rdtr_data)
    poi_data = cleaner.clean_poi_data(poi_data)

    # ── 3. FEATURE ENGINEERING ─────────────────────────────────────────────
    feature_eng = FeatureEngineeringService(config)
    rdtr_data = feature_eng.process_all_features(rdtr_data, poi_data)

    # ── 4. ADJUSTED SKOR & REKLASIFIKASI ──────────────────────────────────
    ranking_svc = RankingService(config)
    rdtr_data = ranking_svc.calculate_adjusted_skor(rdtr_data)
    rdtr_data = ranking_svc.reclassify_zones(rdtr_data)

    # ── 5. MODEL TRAINING ──────────────────────────────────────────────────
    model_svc = ModelService(config)
    models = model_svc.train_models(rdtr_data)

    # ── 6. RANKING ─────────────────────────────────────────────────────────
    ranking_result = ranking_svc.calculate_ranking(rdtr_data, models)

    # ── 7. SAVE MODELS ─────────────────────────────────────────────────────
    model_path = model_svc.save_models("investment_model_latest.pkl")
    ranking_path = ranking_svc.save_ranking("investment_ranking.csv")

    # ── 8. VISUALIZATIONS ───────────────────────────────────────────��─────
    viz = VisualizationPresenter(config)
    viz.generate_all_visualizations(rdtr_data, models, ranking_result)

    # ── 9. INTERACTIVE MAP ────────────────────────────────────────────────
    map_presenter = MapPresenter(config)
    map_presenter.generate_investment_map(rdtr_data, poi_data, ranking_result)

    # ── 10. SUMMARY REPORT ────────────────────────────────────────────────
    report = viz.generate_summary_report(rdtr_data, models, ranking_result)
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {config.OUTPUT_DIR}")
    print("\nGenerated Files:")
    print("  " + "-" * 70)

    outputs = [
        ("01_eda_skor_distribution.png", "Distribusi SKOR & boxplot"),
        ("02_eda_zona_distribution.png", "Distribusi Zona RDTR"),
        ("03_eda_poi_distribution.png", "Distribusi POI"),
        ("04_kategori_comparison.png", "Kategori original vs adjusted"),
        ("05_confusion_matrix.png", "Confusion Matrix"),
        ("06_feature_importance.png", "Feature Importance"),
        ("feature_importance.csv", "Feature Importance Ranking"),
        ("investment_ranking.csv", "FULL RANKING dengan info regulasi"),
        ("investment_map.html", "Interactive Map"),
        (Path(model_path).name, "Trained Models (joblib)"),
        (Path(ranking_path).name, "Investment Ranking CSV"),
    ]

    for fname, desc in outputs:
        print(f"  ✅ {fname:35s}  ({desc})")

    print(report)


def run_with_loaded_model(config: Config, model_path: str):
    """Load existing model and make predictions."""
    print("\n" + "=" * 80)
    print("LOADING EXISTING MODEL & PREDICTING")
    print("=" * 80)

    # Load model
    model_svc = ModelService(config)
    models = model_svc.load_models(model_path)

    print(f"\n  Model loaded successfully!")
    print(f"  XGBoost F1 Score: {models.xgb_metrics.f1_score:.4f}")
    print(f"  Features: {len(models.valid_features)}")


def train_only(config: Config):
    """Train models without generating visualizations."""
    print("\n" + "=" * 80)
    print("TRAINING MODELS ONLY (No Visualizations)")
    print("=" * 80)

    # Load data
    data_loader = DataLoaderService(config)
    rdtr_data = data_loader.load_rdtr_data()
    poi_data = data_loader.load_poi_data()

    # Clean
    cleaner = DataCleaningService(config)
    rdtr_data = cleaner.clean_rdtr_data(rdtr_data)
    poi_data = cleaner.clean_poi_data(poi_data)

    # Feature engineering
    feature_eng = FeatureEngineeringService(config)
    rdtr_data = feature_eng.process_all_features(rdtr_data, poi_data)

    # Ranking
    ranking_svc = RankingService(config)
    rdtr_data = ranking_svc.calculate_adjusted_skor(rdtr_data)
    rdtr_data = ranking_svc.reclassify_zones(rdtr_data)

    # Train models
    model_svc = ModelService(config)
    models = model_svc.train_models(rdtr_data)

    # Save
    model_path = model_svc.save_models("investment_model_latest.pkl")

    print("\n  ✅ Training complete!")
    print(f"  Model saved: {model_path}")
    print(f"  XGBoost F1: {models.xgb_metrics.f1_score:.4f}")


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="AI-Powered Location Intelligence System — MVP OOP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py              # Full pipeline
  python main.py --load-model ./models/investment_model_latest.pkl
  python main.py --train-only
        """
    )

    parser.add_argument(
        "--load-model",
        type=str,
        help="Load existing model and skip training"
    )

    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Train models only (skip visualizations)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom output directory"
    )

    args = parser.parse_args()

    # Initialize config
    config = Config()

    if args.output_dir:
        config.OUTPUT_DIR = Path(args.output_dir)
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Execute based on mode
    if args.train_only:
        train_only(config)
    elif args.load_model:
        run_with_loaded_model(config, args.load_model)
    else:
        run_full_pipeline(config)


if __name__ == "__main__":
    main()