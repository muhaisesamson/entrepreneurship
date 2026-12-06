from typing import Any, Mapping

from .persistence_exceptions import (
    DuplicateTransactionError,
    InvalidPredictionDataError,
    InvalidTransactionDataError,
)
from .persistence_service import (
    mark_prediction_failed,
    mark_transaction_unsupported,
    save_prediction,
    save_transaction,
)
from .prediction_service import PredictionError, PredictionServiceError, predict_transaction
from .transaction_processing_exceptions import (
    DuplicateProcessedTransactionError,
    InvalidTransactionProcessingDataError,
)


SUPPORTED_MODEL_TYPES = {'TRANSFER'}


def process_transaction(transaction_data: Mapping[str, Any]) -> dict[str, Any]:
    try:
        transaction_record = save_transaction(transaction_data)
    except DuplicateTransactionError as exc:
        raise DuplicateProcessedTransactionError(str(exc)) from exc
    except InvalidTransactionDataError as exc:
        raise InvalidTransactionProcessingDataError(str(exc)) from exc

    if transaction_record.transaction_type not in SUPPORTED_MODEL_TYPES:
        mark_transaction_unsupported(transaction_record)
        transaction_record.refresh_from_db()
        return {
            'status': 'unsupported',
            'transaction': transaction_record,
            'prediction': None,
            'message': 'Transaction saved but is unsupported by the TRANSFER model.',
        }

    model_features = {
        'amount': float(transaction_record.amount),
        'oldBalInitiator': float(transaction_record.old_bal_initiator),
        'newBalInitiator': float(transaction_record.new_bal_initiator),
        'oldBalRecipient': float(transaction_record.old_bal_recipient),
        'newBalRecipient': float(transaction_record.new_bal_recipient),
    }

    try:
        prediction_result = predict_transaction(model_features)
    except (PredictionServiceError, PredictionError) as exc:
        mark_prediction_failed(transaction_record)
        transaction_record.refresh_from_db()
        return {
            'status': 'prediction_failed',
            'transaction': transaction_record,
            'prediction': None,
            'message': f'Transaction saved but prediction failed: {exc}',
        }

    try:
        prediction_record = save_prediction(transaction_record, prediction_result)
    except InvalidPredictionDataError as exc:
        mark_prediction_failed(transaction_record)
        transaction_record.refresh_from_db()
        return {
            'status': 'prediction_failed',
            'transaction': transaction_record,
            'prediction': None,
            'message': f'Transaction saved but prediction persistence failed: {exc}',
        }

    transaction_record.refresh_from_db()
    return {
        'status': 'completed',
        'transaction': transaction_record,
        'prediction': prediction_record,
        'message': 'Transaction saved and prediction completed.',
    }
