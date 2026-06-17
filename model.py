"""
Neural network predictor for next-day price direction.

Uses a Keras sequential network with hyperparameter optimization
via RandomizedSearchCV with TimeSeriesSplit cross-validation.
"""

import logging
import os
import warnings
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import RobustScaler


def _keras_auc_scorer(estimator, X, y):
    """AUC scorer for scikeras KerasClassifier — sidesteps scikeras's
    estimator-type detection issue with sklearn's built-in 'roc_auc' string."""
    preds = estimator.predict(X)
    if hasattr(preds, "ndim") and preds.ndim > 1:
        preds = preds.ravel()
    try:
        return roc_auc_score(y, preds)
    except ValueError:
        return 0.5


def _winsorize(X: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    """Clip each feature column to its [lo_pct, hi_pct] percentile range.
    Heavy-tailed financial features compress informative extremes under MinMax;
    winsorization preserves rank while killing only true outliers."""
    lo = np.percentile(X, lo_pct, axis=0)
    hi = np.percentile(X, hi_pct, axis=0)
    return np.clip(X, lo, hi)


class PurgedTimeSeriesSplit:
    """TimeSeriesSplit with a purge/embargo gap between train and test.
    De Prado, Advances in Financial ML, Ch. 7. Prevents leakage when features
    have rolling-window lookback that bleeds future info backward.
    """
    def __init__(self, n_splits: int = 5, embargo: int = 20):
        self.n_splits = n_splits
        self.embargo = embargo

    def split(self, X, y=None, groups=None):
        n = len(X)
        fold_size = n // (self.n_splits + 1)
        for i in range(self.n_splits):
            train_end = fold_size * (i + 1)
            test_start = train_end + self.embargo
            test_end = test_start + fold_size
            if test_end > n:
                test_end = n
            if test_start >= n:
                break
            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)
            yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", category=DeprecationWarning)

import tensorflow as tf
from scikeras.wrappers import KerasClassifier

from data_pipeline import get_feature_columns

logger = logging.getLogger(__name__)

tf.get_logger().setLevel("ERROR")


@dataclass
class TrainedModel:
    """Container for a trained model and its metadata."""

    model: tf.keras.Model
    scaler: RobustScaler
    feature_columns: list[str]
    best_params: dict[str, Any]
    cv_score: float          # CV AUC (was: CV accuracy)
    train_accuracy: float
    test_accuracy: float
    test_auc: float = 0.0
    calibrator: Any = None   # IsotonicRegression-backed calibrator (optional)
    winsor_lo: np.ndarray = None
    winsor_hi: np.ndarray = None


def _build_model(
    n_features: int,
    layer1_size: int = 128,
    layer2_size: int = 64,
    layer3_size: int = 32,
    dropout_rate: float = 0.3,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """Build a 3-layer dense neural network for binary classification.

    Architecture: Dense(ReLU) → Dropout → Dense(ReLU) → Dropout →
                  Dense(ReLU) → Dropout → Dense(sigmoid)

    Args:
        n_features: Number of input features.
        layer1_size: Units in first hidden layer.
        layer2_size: Units in second hidden layer.
        layer3_size: Units in third hidden layer.
        dropout_rate: Dropout fraction after each hidden layer.
        learning_rate: Adam optimizer learning rate.

    Returns:
        Compiled Keras model.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(layer1_size, activation="relu"),
        tf.keras.layers.Dropout(dropout_rate),
        tf.keras.layers.Dense(layer2_size, activation="relu"),
        tf.keras.layers.Dropout(dropout_rate),
        tf.keras.layers.Dense(layer3_size, activation="relu"),
        tf.keras.layers.Dropout(dropout_rate),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _get_param_distributions() -> dict[str, list]:
    """Define the hyperparameter search space."""
    return {
        "model__layer1_size": [64, 128, 256],
        "model__layer2_size": [32, 64, 128],
        "model__layer3_size": [16, 32, 64],
        "model__dropout_rate": [0.2, 0.3, 0.4, 0.5],
        "model__learning_rate": [0.0001, 0.0005, 0.001, 0.005],
        "batch_size": [32, 64, 128],
    }


def train_model(
    df: pd.DataFrame,
    test_fraction: float = 0.2,
    n_iter: int = 50,
    cv_folds: int = 3,
    epochs: int = 100,
    random_state: int = 42,
    verbose: int = 0,
) -> TrainedModel:
    """Train a neural network with hyperparameter optimization.

    Uses RandomizedSearchCV with TimeSeriesSplit cross-validation to
    find optimal hyperparameters, then retrains the best model on the
    full training set.

    Data leakage prevention: MinMaxScaler is fitted only on training data.

    Args:
        df: Feature DataFrame with 'Target' column.
        test_fraction: Fraction of data reserved for final evaluation.
        n_iter: Number of random hyperparameter configurations to try.
        cv_folds: Number of TimeSeriesSplit folds.
        epochs: Training epochs per configuration.
        random_state: Random seed.
        verbose: Verbosity level (0=silent, 1=progress, 2=detailed).

    Returns:
        TrainedModel with the best model, scaler, and metadata.
    """
    feature_cols = get_feature_columns(df)
    # Exclude cluster features if present
    feature_cols = [c for c in feature_cols if c not in ("Cluster", "Regime")]

    X = df[feature_cols].values.astype(np.float64)
    y = df["Target"].values.astype(np.float64)

    # Chronological train/test split (no shuffle for time series)
    split_idx = int(len(X) * (1.0 - test_fraction))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    logger.info("Train: %d samples, Test: %d samples", len(X_train), len(X_test))

    # Winsorize at 1%/99% on training data, apply same bounds to test
    winsor_lo = np.percentile(X_train, 1.0, axis=0)
    winsor_hi = np.percentile(X_train, 99.0, axis=0)
    X_train = np.clip(X_train, winsor_lo, winsor_hi)
    X_test = np.clip(X_test, winsor_lo, winsor_hi)

    # RobustScaler — median + IQR, immune to remaining outliers. MinMax was
    # compressing the fat-tailed informative extremes toward 0/1.
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    n_features = X_train_scaled.shape[1]

    # Wrap Keras model for sklearn compatibility
    keras_clf = KerasClassifier(
        model=_build_model,
        model__n_features=n_features,
        epochs=epochs,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="loss",
                patience=10,
                restore_best_weights=True,
            ),
        ],
    )

    # Purged walk-forward CV — embargo prevents rolling-window feature leakage
    # (RSI-14, MA-20 etc. correlate day-T features with day-(T-1) labels).
    tscv = PurgedTimeSeriesSplit(n_splits=cv_folds, embargo=20)

    search = RandomizedSearchCV(
        estimator=keras_clf,
        param_distributions=_get_param_distributions(),
        n_iter=n_iter,
        cv=tscv,
        scoring=_keras_auc_scorer,   # AUC, threshold-independent, proper for binary class imbalance
        random_state=random_state,
        verbose=verbose,
        n_jobs=1,  # TF doesn't parallelize well with joblib
        error_score="raise",
    )

    logger.info("Starting hyperparameter search: %d configs, %d-fold purged CV (embargo=20)", n_iter, cv_folds)
    search.fit(X_train_scaled, y_train)

    best_params = search.best_params_
    cv_score = search.best_score_
    logger.info("Best CV accuracy: %.4f", cv_score)
    logger.info("Best params: %s", best_params)

    # Retrain best model on full training set
    best_model = _build_model(
        n_features=n_features,
        layer1_size=best_params.get("model__layer1_size", 128),
        layer2_size=best_params.get("model__layer2_size", 64),
        layer3_size=best_params.get("model__layer3_size", 32),
        dropout_rate=best_params.get("model__dropout_rate", 0.3),
        learning_rate=best_params.get("model__learning_rate", 0.001),
    )

    best_model.fit(
        X_train_scaled,
        y_train,
        epochs=epochs,
        batch_size=best_params.get("batch_size", 64),
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="loss",
                patience=10,
                restore_best_weights=True,
            ),
        ],
    )

    # Evaluate raw model
    train_loss, train_acc = best_model.evaluate(X_train_scaled, y_train, verbose=0)
    test_loss, test_acc = best_model.evaluate(X_test_scaled, y_test, verbose=0)

    # Compute test AUC — the metric that actually matters for ranking
    from sklearn.metrics import roc_auc_score
    test_probs_raw = best_model.predict(X_test_scaled, verbose=0).flatten()
    try:
        test_auc = roc_auc_score(y_test, test_probs_raw)
    except ValueError:
        test_auc = float("nan")  # single-class test fold

    # Isotonic calibration: maps raw sigmoid outputs to actual probabilities.
    # Before calibration, "confidence_pct" was just a sigmoid value. After,
    # it means "P(target=1 | features) = X%" — which matches how the dashboard
    # and DCA filter (threshold 0.55) use it.
    from sklearn.isotonic import IsotonicRegression
    train_probs_raw = best_model.predict(X_train_scaled, verbose=0).flatten()
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(train_probs_raw, y_train)

    logger.info("Train acc: %.4f | Test acc: %.4f | Test AUC: %.4f | CV AUC: %.4f",
                train_acc, test_acc, test_auc, cv_score)

    return TrainedModel(
        model=best_model,
        scaler=scaler,
        feature_columns=feature_cols,
        best_params=best_params,
        cv_score=cv_score,
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        test_auc=test_auc,
        calibrator=calibrator,
        winsor_lo=winsor_lo,
        winsor_hi=winsor_hi,
    )


def predict(
    trained: TrainedModel,
    df: pd.DataFrame,
) -> np.ndarray:
    """Generate calibrated probabilities for the positive class.

    Applies the same winsorization bounds and scaler used at training, then
    isotonic calibration so the output represents P(top-half forward Sharpe).
    """
    X = df[trained.feature_columns].values.astype(np.float64)
    if trained.winsor_lo is not None and trained.winsor_hi is not None:
        X = np.clip(X, trained.winsor_lo, trained.winsor_hi)
    X_scaled = trained.scaler.transform(X)
    probs = trained.model.predict(X_scaled, verbose=0).flatten()
    if trained.calibrator is not None:
        probs = trained.calibrator.predict(probs)
    return probs


def print_model_summary(trained: TrainedModel) -> None:
    """Print a summary of the trained model."""
    print("\n" + "=" * 70)
    print("MODEL SUMMARY")
    print("=" * 70)
    print(f"  Features:        {len(trained.feature_columns)}")
    print(f"  CV AUC:          {trained.cv_score:.4f}")
    print(f"  Test AUC:        {trained.test_auc:.4f}")
    print(f"  Train Accuracy:  {trained.train_accuracy:.4f}")
    print(f"  Test Accuracy:   {trained.test_accuracy:.4f}")
    print(f"  Calibrated:      {trained.calibrator is not None}")
    print(f"  Best Params:")
    for k, v in sorted(trained.best_params.items()):
        print(f"    {k}: {v}")
    print("=" * 70)
