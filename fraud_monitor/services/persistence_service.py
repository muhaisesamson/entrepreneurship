from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

from django.core.exceptions import ValidationError
from django.db import DatabaseError, IntegrityError, transaction
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from fraud_monitor.models import Prediction, Transaction

from .persistence_exceptions import (
    DuplicateTransactionError,
    InvalidPredictionDataError,
    InvalidTransactionDataError,
)


FINANCIAL_FIELDS = (
    'amount',
    'oldBalInitiator',
    'newBalInitiator',
    'oldBalRecipient',
    'newBalRecipient',
)

DB_FIELD_NAMES = {
    'amount': 'amount',
    'oldBalInitiator': 'old_bal_initiator',
    'newBalInitiator': 'new_bal_initiator',
    'oldBalRecipient': 'old_bal_recipient',
    'newBalRecipient': 'new_bal_recipient',
}


def save_transaction(transaction_data: Mapping[str, Any]) -> Transaction:
    if not isinstance(transaction_data, Mapping):
        raise InvalidTransactionDataError('Transaction data must be a dictionary-like mapping.')

    required = {
        'reference', 'transaction_type', 'amount',
        'oldBalInitiator', 'newBalInitiator',
        'oldBalRecipient', 'newBalRecipient',
    }
    missing = sorted(required.difference(transaction_data))
    if missing:
        raise InvalidTransactionDataError(
            f"Missing required transaction fields: {', '.join(missing)}."
        )

    try:
        values = {DB_FIELD_NAMES[field]: Decimal(str(transaction_data[field])) for field in FINANCIAL_FIELDS}
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise InvalidTransactionDataError('Financial values must be valid numbers.') from exc

    non_finite = [field for field, value in values.items() if not value.is_finite()]
    if non_finite:
        raise InvalidTransactionDataError(
            f"Financial values must be finite: {', '.join(non_finite)}."
        )

    timestamp = transaction_data.get('transaction_timestamp') or transaction_data.get('timestamp')
    if timestamp is None:
        timestamp = timezone.now()
    elif isinstance(timestamp, str):
        parsed_timestamp = parse_datetime(timestamp)
        if parsed_timestamp is None:
            raise InvalidTransactionDataError('transaction_timestamp must be a valid ISO-8601 datetime.')
        timestamp = parsed_timestamp

    record = Transaction(
        reference=str(transaction_data['reference']).strip(),
        transaction_type=str(transaction_data['transaction_type']).strip().upper(),
        transaction_timestamp=timestamp,
        processing_status=Transaction.ProcessingStatus.PENDING,
        **values,
    )

    if record.reference and Transaction.objects.filter(reference=record.reference).exists():
        raise DuplicateTransactionError(
            f"Transaction reference already exists: {record.reference}."
        )

    try:
        record.full_clean()
    except ValidationError as exc:
        raise InvalidTransactionDataError(f'Invalid transaction data: {exc.message_dict}') from exc

    try:
        with transaction.atomic():
            record.save(force_insert=True)
    except IntegrityError as exc:
        if Transaction.objects.filter(reference=record.reference).exists():
            raise DuplicateTransactionError(
                f"Transaction reference already exists: {record.reference}."
            ) from exc
        raise InvalidTransactionDataError('Transaction could not be saved due to invalid database data.') from exc
    except DatabaseError as exc:
        raise InvalidTransactionDataError('Transaction could not be saved due to a database error.') from exc

    return record


def save_prediction(transaction_record: Transaction, prediction_data: Mapping[str, Any]) -> Prediction:
    if not isinstance(prediction_data, Mapping):
        raise InvalidPredictionDataError('Prediction data must be a dictionary-like mapping.')

    required = {'predicted_class', 'fraud_probability', 'prediction_label', 'model_type'}
    missing = sorted(required.difference(prediction_data))
    if missing:
        raise InvalidPredictionDataError(
            f"Missing required prediction fields: {', '.join(missing)}."
        )

    try:
        probability = Decimal(str(prediction_data['fraud_probability']))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise InvalidPredictionDataError('Fraud probability must be a valid number.') from exc

    if not probability.is_finite():
        raise InvalidPredictionDataError('Fraud probability must be finite.')

    try:
        probability = probability.quantize(Decimal('0.000001'))
    except InvalidOperation as exc:
        raise InvalidPredictionDataError('Fraud probability has invalid precision.') from exc

    try:
        predicted_class = int(prediction_data['predicted_class'])
    except (TypeError, ValueError) as exc:
        raise InvalidPredictionDataError('Predicted class must be an integer.') from exc

    prediction_label = str(prediction_data['prediction_label']).strip().lower()
    if prediction_label not in {'fraud', 'not_fraud'}:
        raise InvalidPredictionDataError('Prediction label must be "fraud" or "not_fraud".')

    prediction = Prediction(
        transaction=transaction_record,
        predicted_class=predicted_class,
        fraud_probability=probability,
        prediction_label=prediction_label,
        model_type=str(prediction_data['model_type']).strip(),
        model_identifier=str(prediction_data.get('model_identifier', 'transfer_tree_v3')).strip(),
        status=Prediction.PredictionStatus.COMPLETED,
    )

    try:
        prediction.full_clean()
    except ValidationError as exc:
        raise InvalidPredictionDataError(f'Invalid prediction data: {exc.message_dict}') from exc

    try:
        with transaction.atomic():
            prediction.save(force_insert=True)
            transaction_record.processing_status = Transaction.ProcessingStatus.COMPLETED
            transaction_record.save(update_fields=['processing_status', 'updated_at'])
    except IntegrityError as exc:
        raise InvalidPredictionDataError('Prediction could not be saved.') from exc

    return prediction


def mark_prediction_failed(transaction_record: Transaction) -> Transaction:
    transaction_record.processing_status = Transaction.ProcessingStatus.FAILED
    transaction_record.save(update_fields=['processing_status', 'updated_at'])
    return transaction_record


def mark_transaction_unsupported(transaction_record: Transaction) -> Transaction:
    transaction_record.processing_status = Transaction.ProcessingStatus.UNSUPPORTED
    transaction_record.save(update_fields=['processing_status', 'updated_at'])
    return transaction_record
