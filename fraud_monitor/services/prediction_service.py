from functools import lru_cache
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / 'ml_artifacts' / 'transfer_tree_v3.pkl'
REQUIRED_FEATURES = (
    'amount',
    'oldBalInitiator',
    'newBalInitiator',
    'oldBalRecipient',
    'newBalRecipient',
)


class PredictionServiceError(Exception):
    """Base exception for prediction service failures."""


class ArtifactLoadError(PredictionServiceError):
    """Raised when the model artifact cannot be loaded."""


class InvalidArtifactError(PredictionServiceError):
    """Raised when the loaded artifact has an invalid structure."""


class InvalidTransactionError(PredictionServiceError):
    """Raised when transaction input is missing or invalid."""


class PredictionError(PredictionServiceError):
    """Raised when the classifier cannot produce a prediction."""


@lru_cache(maxsize=1)
def get_model_artifact() -> dict[str, Any]:
    try:
        artifact = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise ArtifactLoadError(f'Unable to load model artifact at {MODEL_PATH}: {exc}') from exc

    if not isinstance(artifact, dict):
        raise InvalidArtifactError('Model artifact must be a dictionary.')

    required_keys = {'model', 'features', 'max_depth', 'min_samples_leaf'}
    missing_keys = required_keys.difference(artifact)
    if missing_keys:
        raise InvalidArtifactError(
            f"Model artifact is missing required keys: {', '.join(sorted(missing_keys))}."
        )

    model = artifact['model']
    features = artifact['features']
    if not isinstance(model, DecisionTreeClassifier):
        raise InvalidArtifactError('Model artifact does not contain a DecisionTreeClassifier.')
    if not callable(getattr(model, 'predict', None)):
        raise InvalidArtifactError('Model artifact does not contain a usable classifier.')

    if not isinstance(features, (list, tuple)):
        raise InvalidArtifactError('Model artifact features must be a list or tuple.')

    features = list(features)
    if tuple(features) != REQUIRED_FEATURES:
        raise InvalidArtifactError(
            f'Unexpected feature order or names. Expected {list(REQUIRED_FEATURES)}; got {features}.'
        )

    model_feature_names = getattr(model, 'feature_names_in_', None)
    if model_feature_names is not None:
        model_feature_names = list(model_feature_names)
        if model_feature_names != features:
            raise InvalidArtifactError(
                f'Model feature_names_in_ does not match artifact features. '
                f'Expected {features}; got {model_feature_names}.'
            )

    if artifact['max_depth'] != 4:
        raise InvalidArtifactError(
            f"Unexpected model max_depth: {artifact['max_depth']}; expected 4."
        )
    if artifact['min_samples_leaf'] != 1000:
        raise InvalidArtifactError(
            f"Unexpected model min_samples_leaf: {artifact['min_samples_leaf']}; expected 1000."
        )

    artifact['features'] = features
    return artifact


def _find_fraud_class_index(model: Any) -> int:
    classes = getattr(model, 'classes_', None)
    if classes is None:
        raise InvalidArtifactError('Classifier does not expose classes_.')

    for index, label in enumerate(classes.tolist() if hasattr(classes, 'tolist') else list(classes)):
        if label == 1:
            return index
        if isinstance(label, str):
            normalized = label.strip().lower()
            if normalized in {'fraud', 'true', 'yes', '1'}:
                return index

    raise InvalidArtifactError(
        f'Could not identify the fraud class in classifier labels: {list(classes)}.'
    )


def _validate_transaction(transaction_data: Mapping[str, Any], features: list[str]) -> list[float]:
    if not isinstance(transaction_data, Mapping):
        raise InvalidTransactionError('Transaction input must be a dictionary-like mapping.')

    missing = [feature for feature in features if feature not in transaction_data]
    if missing:
        raise InvalidTransactionError(
            f"Missing required transaction features: {', '.join(missing)}."
        )

    ordered_values = []
    for feature in features:
        value = transaction_data[feature]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise InvalidTransactionError(
                f'Transaction feature "{feature}" must be numeric.'
            )

        numeric_value = float(value)
        if not np.isfinite(numeric_value):
            raise InvalidTransactionError(
                f'Transaction feature "{feature}" must be finite and cannot be NaN or infinite.'
            )
        if numeric_value < 0:
            raise InvalidTransactionError(
                f'Transaction feature "{feature}" cannot be negative.'
            )
        ordered_values.append(numeric_value)

    return ordered_values


def predict_transaction(transaction_data: Mapping[str, Any]) -> dict[str, Any]:
    artifact = get_model_artifact()
    model = artifact['model']
    features = artifact['features']
    ordered_values = _validate_transaction(transaction_data, features)

    try:
        input_frame = pd.DataFrame([ordered_values], columns=features)
        predicted = model.predict(input_frame)
    except Exception as exc:
        raise PredictionError(f'Model prediction failed: {exc}') from exc

    if predicted is None or len(predicted) == 0:
        raise PredictionError('Model prediction returned no result.')

    predicted_class = predicted[0]
    if hasattr(predicted_class, 'item'):
        predicted_class = predicted_class.item()

    fraud_probability = None
    try:
        if callable(getattr(model, 'predict_proba', None)):
            probabilities = model.predict_proba(input_frame)
            fraud_index = _find_fraud_class_index(model)
            probability_row = np.asarray(probabilities)
            if probability_row.ndim != 2 or probability_row.shape[1] <= fraud_index:
                raise InvalidArtifactError(
                    'Model probability output does not match the classifier classes.'
                )
            fraud_probability = float(probability_row[0, fraud_index])
    except InvalidArtifactError:
        raise
    except Exception as exc:
        raise PredictionError(f'Model probability prediction failed: {exc}') from exc

    if fraud_probability is None:
        raise PredictionError('Classifier does not provide predict_proba().')

    fraud_label = _find_fraud_class_label(model)
    is_fraud = predicted_class == fraud_label
    prediction_label = 'fraud' if is_fraud else 'not_fraud'

    return {
        'predicted_class': predicted_class,
        'fraud_probability': fraud_probability,
        'prediction_label': prediction_label,
        'model_type': type(model).__name__,
        'features_used': features,
    }


def _find_fraud_class_label(model: Any) -> Any:
    classes = getattr(model, 'classes_', None)
    if classes is None:
        raise InvalidArtifactError('Classifier does not expose classes_.')

    for label in (classes.tolist() if hasattr(classes, 'tolist') else list(classes)):
        if label == 1:
            return label
        if isinstance(label, str):
            normalized = label.strip().lower()
            if normalized in {'fraud', 'true', 'yes', '1'}:
                return label

    raise InvalidArtifactError('Could not identify the fraud class in classifier labels.')
