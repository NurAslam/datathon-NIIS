"""
================================================================================
PERSISTENCE UTILITY
Joblib-based functions for saving and loading models and data
================================================================================
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import joblib


def save_model(model_data: Dict[str, Any], filepath: str) -> str:
    """
    Save model/data to file using joblib.

    Args:
        model_data: Dictionary containing model objects and metadata
        filepath: Path to save the file

    Returns:
        str: Absolute path to saved file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model_data, filepath)
    print(f"  [SAVE] Model saved to: {filepath.absolute()}")

    return str(filepath.absolute())


def load_model(filepath: str) -> Dict[str, Any]:
    """
    Load model/data from file using joblib.

    Args:
        filepath: Path to saved model file

    Returns:
        Dict: Loaded model data dictionary
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")

    print(f"  [LOAD] Loading from: {filepath.absolute()}")
    data = joblib.load(filepath)

    return data


def save_data(data: Any, filepath: str) -> str:
    """
    Save arbitrary data object to file using joblib.

    Args:
        data: Any serializable Python object
        filepath: Path to save the file

    Returns:
        str: Absolute path to saved file
    """
    return save_model({"data": data}, filepath)


def load_data(filepath: str) -> Any:
    """
    Load arbitrary data object from file.

    Args:
        filepath: Path to saved file

    Returns:
        Any: Loaded data object
    """
    data = load_model(filepath)
    return data.get("data", data)


def get_latest_model(model_dir: str) -> Optional[str]:
    """
    Get the most recently saved model file from directory.

    Args:
        model_dir: Directory containing model files

    Returns:
        str or None: Path to latest model file, or None if no models found
    """
    model_dir = Path(model_dir)

    if not model_dir.exists():
        return None

    model_files = list(model_dir.glob("*.pkl"))
    if not model_files:
        return None

    # Sort by modification time, newest first
    latest = sorted(model_files, key=lambda f: f.stat().st_mtime, reverse=True)[0]

    return str(latest)


def list_models(model_dir: str) -> list:
    """
    List all saved model files in directory.

    Args:
        model_dir: Directory containing model files

    Returns:
        list: List of model file paths
    """
    model_dir = Path(model_dir)

    if not model_dir.exists():
        return []

    model_files = sorted(model_dir.glob("*.pkl"))
    return [str(f) for f in model_files]


def delete_model(filepath: str) -> bool:
    """
    Delete a saved model file.

    Args:
        filepath: Path to model file

    Returns:
        bool: True if deleted, False if file didn't exist
    """
    filepath = Path(filepath)

    if filepath.exists():
        filepath.unlink()
        print(f"  [DELETE] Removed: {filepath}")
        return True

    return False