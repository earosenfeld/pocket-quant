"""
Model persistence — save and load trained models to/from disk.

Supports sklearn models (pickle), Keras models (.keras), and
ensemble metadata (JSON).
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")


def save_ensemble(ensemble_result, path: Optional[str] = None) -> str:
    """Save a trained ensemble to disk.

    Creates a directory with individual model files and metadata.

    Args:
        ensemble_result: EnsembleResult from ensemble.py.
        path: Directory to save to. Defaults to models/ensemble/.

    Returns:
        Path to the saved ensemble directory.
    """
    save_dir = Path(path) if path else MODEL_DIR / "ensemble"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save scaler
    with open(save_dir / "scaler.pkl", "wb") as f:
        pickle.dump(ensemble_result.scaler, f)

    # Save each model
    for i, result in enumerate(ensemble_result.model_results):
        model = result.model
        model_name = result.name.lower().replace(" ", "_")

        if hasattr(model, "save"):
            # Keras model
            model.save(save_dir / f"{model_name}.keras")
        else:
            # sklearn model (RF, XGBoost)
            with open(save_dir / f"{model_name}.pkl", "wb") as f:
                pickle.dump(model, f)

        logger.info("Saved %s model to %s", result.name, save_dir)

    # Save metadata
    metadata = {
        "feature_columns": ensemble_result.feature_columns,
        "weights": ensemble_result.weights.tolist(),
        "ensemble_accuracy": ensemble_result.ensemble_accuracy,
        "models": [{
            "name": r.name,
            "cv_score": r.cv_score,
            "train_accuracy": r.train_accuracy,
            "test_accuracy": r.test_accuracy,
        } for r in ensemble_result.model_results],
    }

    with open(save_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Ensemble saved to %s", save_dir)
    return str(save_dir)


def load_ensemble(path: Optional[str] = None):
    """Load a trained ensemble from disk.

    Args:
        path: Directory containing saved ensemble. Defaults to models/ensemble/.

    Returns:
        EnsembleResult with loaded models and metadata.
    """
    import os
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    from ensemble import EnsembleResult, ModelResult

    load_dir = Path(path) if path else MODEL_DIR / "ensemble"

    if not load_dir.exists():
        raise FileNotFoundError(f"No saved ensemble at {load_dir}")

    # Load metadata
    with open(load_dir / "metadata.json") as f:
        metadata = json.load(f)

    # Load scaler
    with open(load_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # Load models
    model_results = []
    for model_meta in metadata["models"]:
        name = model_meta["name"]
        model_name = name.lower().replace(" ", "_")

        keras_path = load_dir / f"{model_name}.keras"
        pkl_path = load_dir / f"{model_name}.pkl"

        if keras_path.exists():
            import tensorflow as tf
            tf.get_logger().setLevel("ERROR")
            model = tf.keras.models.load_model(keras_path)
        elif pkl_path.exists():
            with open(pkl_path, "rb") as f:
                model = pickle.load(f)
        else:
            logger.warning("Model file not found for %s, skipping", name)
            continue

        model_results.append(ModelResult(
            name=name,
            predictions=np.array([]),
            cv_score=model_meta["cv_score"],
            train_accuracy=model_meta["train_accuracy"],
            test_accuracy=model_meta["test_accuracy"],
            model=model,
        ))

    logger.info("Loaded ensemble with %d models from %s", len(model_results), load_dir)

    return EnsembleResult(
        predictions=np.array([]),
        model_results=model_results,
        weights=np.array(metadata["weights"]),
        scaler=scaler,
        feature_columns=metadata["feature_columns"],
        ensemble_accuracy=metadata["ensemble_accuracy"],
    )


def save_single_model(trained_model, path: Optional[str] = None) -> str:
    """Save a single trained model (from model.py) to disk.

    Args:
        trained_model: TrainedModel from model.py.
        path: Directory to save to.

    Returns:
        Path to saved model directory.
    """
    save_dir = Path(path) if path else MODEL_DIR / "single"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save Keras model
    trained_model.model.save(save_dir / "model.keras")

    # Save scaler
    with open(save_dir / "scaler.pkl", "wb") as f:
        pickle.dump(trained_model.scaler, f)

    # Save metadata
    metadata = {
        "feature_columns": trained_model.feature_columns,
        "best_params": {k: _serialize(v) for k, v in trained_model.best_params.items()},
        "cv_score": trained_model.cv_score,
        "train_accuracy": trained_model.train_accuracy,
        "test_accuracy": trained_model.test_accuracy,
    }

    with open(save_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Model saved to %s", save_dir)
    return str(save_dir)


def load_single_model(path: Optional[str] = None):
    """Load a single trained model from disk.

    Args:
        path: Directory containing saved model.

    Returns:
        TrainedModel with loaded model and metadata.
    """
    import os
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")

    from model import TrainedModel

    load_dir = Path(path) if path else MODEL_DIR / "single"

    if not load_dir.exists():
        raise FileNotFoundError(f"No saved model at {load_dir}")

    model = tf.keras.models.load_model(load_dir / "model.keras")

    with open(load_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open(load_dir / "metadata.json") as f:
        metadata = json.load(f)

    logger.info("Model loaded from %s", load_dir)

    return TrainedModel(
        model=model,
        scaler=scaler,
        feature_columns=metadata["feature_columns"],
        best_params=metadata["best_params"],
        cv_score=metadata["cv_score"],
        train_accuracy=metadata["train_accuracy"],
        test_accuracy=metadata["test_accuracy"],
    )


def _serialize(v):
    """Convert numpy types to native Python for JSON serialization."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v
