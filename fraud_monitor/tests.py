from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pandas as pd
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Permission
from django.test import Client, SimpleTestCase, TestCase
from django.urls import reverse
from django.utils import timezone

from fraud_monitor.forms import TransactionSubmissionForm
from fraud_monitor.models import AnomalyReview, Prediction, Transaction, UserSettings
from fraud_monitor.services.persistence_exceptions import (
    DuplicateTransactionError,
    InvalidPredictionDataError,
    InvalidTransactionDataError,
)
from fraud_monitor.services.persistence_service import (
    mark_prediction_failed,
    mark_transaction_unsupported,
    save_prediction,
    save_transaction,
)
from fraud_monitor.services.transaction_processing_exceptions import (
    DuplicateProcessedTransactionError,
    InvalidTransactionProcessingDataError,
)
from fraud_monitor.services.transaction_processing_service import process_transaction

from fraud_monitor.services.prediction_service import (
    ArtifactLoadError,
    InvalidArtifactError,
    InvalidTransactionError,
    PredictionError,
    get_model_artifact,
    predict_transaction,
)


VALID_TRANSACTION = {
    'amount': 150000,
    'oldBalInitiator': 500000,
    'newBalInitiator': 350000,
    'oldBalRecipient': 100000,
    'newBalRecipient': 250000,
}


class TransactionSubmissionFormTests(SimpleTestCase):
    def valid_data(self):
        return {
            'reference': 'TX-FORM-001',
            'transaction_type': Transaction.TransactionType.TRANSFER,
            'amount': '150000.00',
            'old_bal_initiator': '500000.00',
            'new_bal_initiator': '350000.00',
            'old_bal_recipient': '100000.00',
            'new_bal_recipient': '250000.00',
            'transaction_timestamp': '2026-12-05T12:30',
        }

    def test_valid_submission_cleans_all_model_fields(self):
        form = TransactionSubmissionForm(self.valid_data())

        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data['reference'], 'TX-FORM-001')
        self.assertEqual(
            form.cleaned_data['transaction_type'],
            Transaction.TransactionType.TRANSFER,
        )
        self.assertEqual(form.cleaned_data['amount'], Decimal('150000.00'))
        self.assertEqual(form.cleaned_data['old_bal_initiator'], Decimal('500000.00'))
        self.assertEqual(form.cleaned_data['new_bal_initiator'], Decimal('350000.00'))
        self.assertEqual(form.cleaned_data['old_bal_recipient'], Decimal('100000.00'))
        self.assertEqual(form.cleaned_data['new_bal_recipient'], Decimal('250000.00'))
        self.assertIsNotNone(form.cleaned_data['transaction_timestamp'])

    def test_timestamp_is_optional(self):
        data = self.valid_data()
        data.pop('transaction_timestamp')

        form = TransactionSubmissionForm(data)

        self.assertTrue(form.is_valid(), form.errors)
        self.assertIsNone(form.cleaned_data['transaction_timestamp'])

    def test_negative_amount_and_balances_are_rejected(self):
        for field in (
            'amount',
            'old_bal_initiator',
            'new_bal_initiator',
            'old_bal_recipient',
            'new_bal_recipient',
        ):
            with self.subTest(field=field):
                data = self.valid_data()
                data[field] = '-1'
                form = TransactionSubmissionForm(data)
                self.assertFalse(form.is_valid())
                self.assertIn(field, form.errors)

    def test_invalid_type_and_malformed_timestamp_are_rejected(self):
        data = self.valid_data()
        data['transaction_type'] = 'UNKNOWN'
        data['transaction_timestamp'] = 'not-a-datetime'

        form = TransactionSubmissionForm(data)

        self.assertFalse(form.is_valid())
        self.assertIn('transaction_type', form.errors)
        self.assertIn('transaction_timestamp', form.errors)


class PredictionServiceTests(SimpleTestCase):
    def setUp(self):
        get_model_artifact.cache_clear()

    def tearDown(self):
        get_model_artifact.cache_clear()

    def test_actual_model_loads_successfully(self):
        artifact = get_model_artifact()
        self.assertIsInstance(artifact, dict)
        self.assertEqual(artifact['features'], [
            'amount', 'oldBalInitiator', 'newBalInitiator',
            'oldBalRecipient', 'newBalRecipient',
        ])

    def test_successful_integration_prediction(self):
        result = predict_transaction(VALID_TRANSACTION)
        self.assertIn('predicted_class', result)
        self.assertIn('fraud_probability', result)
        self.assertIn(result['predicted_class'], (0, 1))
        self.assertIn(result['prediction_label'], ('fraud', 'not_fraud'))
        self.assertEqual(result['model_type'], 'DecisionTreeClassifier')
        self.assertEqual(result['features_used'], [
            'amount', 'oldBalInitiator', 'newBalInitiator',
            'oldBalRecipient', 'newBalRecipient',
        ])

    def test_correct_feature_names_and_order_are_used(self):
        model = get_model_artifact()['model']
        expected_columns = [
            'amount', 'oldBalInitiator', 'newBalInitiator',
            'oldBalRecipient', 'newBalRecipient',
        ]
        with patch.object(model, 'predict', wraps=model.predict) as predict_mock, patch.object(
            model, 'predict_proba', wraps=model.predict_proba
        ) as predict_proba_mock:
            predict_transaction(VALID_TRANSACTION)

            predict_frame = predict_mock.call_args.args[0]
            probability_frame = predict_proba_mock.call_args.args[0]
            for frame in (predict_frame, probability_frame):
                self.assertIsInstance(frame, pd.DataFrame)
                self.assertEqual(frame.columns.tolist(), expected_columns)
                self.assertEqual(frame.iloc[0].tolist(), [150000, 500000, 350000, 100000, 250000])

            self.assertEqual(model.feature_names_in_.tolist(), expected_columns)

    def test_missing_input_features_are_rejected(self):
        transaction = dict(VALID_TRANSACTION)
        transaction.pop('oldBalRecipient')
        with self.assertRaises(InvalidTransactionError) as context:
            predict_transaction(transaction)
        self.assertIn('oldBalRecipient', str(context.exception))

    def test_invalid_numeric_values_are_rejected(self):
        for invalid in ('150000', None, object(), True):
            transaction = dict(VALID_TRANSACTION)
            transaction['amount'] = invalid
            with self.subTest(invalid=invalid):
                with self.assertRaises(InvalidTransactionError):
                    predict_transaction(transaction)

    def test_nan_and_infinite_values_are_rejected(self):
        for invalid in (np.nan, np.inf, -np.inf):
            transaction = dict(VALID_TRANSACTION)
            transaction['amount'] = invalid
            with self.subTest(invalid=invalid):
                with self.assertRaises(InvalidTransactionError):
                    predict_transaction(transaction)

    def test_negative_amount_and_balances_are_rejected(self):
        for feature in ('amount', 'oldBalInitiator', 'newBalInitiator', 'oldBalRecipient', 'newBalRecipient'):
            transaction = dict(VALID_TRANSACTION)
            transaction[feature] = -1
            with self.subTest(feature=feature):
                with self.assertRaises(InvalidTransactionError):
                    predict_transaction(transaction)

    def test_probability_is_mapped_from_actual_fraud_class(self):
        result = predict_transaction(VALID_TRANSACTION)
        artifact = get_model_artifact()
        model = artifact['model']
        classes = model.classes_.tolist()
        self.assertEqual(classes, [0, 1])
        fraud_index = classes.index(1)
        probability_frame = pd.DataFrame([[
            150000, 500000, 350000, 100000, 250000,
        ]], columns=artifact['features'])
        probabilities = model.predict_proba(probability_frame)[0]
        self.assertEqual(result['fraud_probability'], float(probabilities[fraud_index]))

    def test_model_artifact_is_cached(self):
        first = get_model_artifact()
        second = get_model_artifact()
        self.assertIs(first, second)

    def test_model_loading_failure_is_reported(self):
        with patch('fraud_monitor.services.prediction_service.joblib.load', side_effect=OSError('cannot read artifact')):
            get_model_artifact.cache_clear()
            with self.assertRaises(ArtifactLoadError):
                get_model_artifact()

    def test_invalid_artifact_structure_is_reported(self):
        with patch('fraud_monitor.services.prediction_service.joblib.load', return_value={'model': object()}):
            get_model_artifact.cache_clear()
            with self.assertRaises(InvalidArtifactError):
                get_model_artifact()

    def test_prediction_failure_is_reported(self):
        artifact = get_model_artifact()
        model = artifact['model']
        with patch.object(model, 'predict', side_effect=RuntimeError('prediction failed')):
            with self.assertRaises(PredictionError):
                predict_transaction(VALID_TRANSACTION)


class DatabaseModelTests(TestCase):
    def make_transaction(self, **overrides):
        from django.utils import timezone

        values = {
            'reference': 'TX-MODEL-001',
            'transaction_type': 'TRANSFER',
            'amount': Decimal('150000.00'),
            'old_bal_initiator': Decimal('500000.00'),
            'new_bal_initiator': Decimal('350000.00'),
            'old_bal_recipient': Decimal('100000.00'),
            'new_bal_recipient': Decimal('250000.00'),
            'transaction_timestamp': timezone.now(),
        }
        values.update(overrides)
        return Transaction.objects.create(**values)

    def test_transaction_creation(self):
        transaction = self.make_transaction()
        self.assertEqual(transaction.reference, 'TX-MODEL-001')
        self.assertEqual(transaction.processing_status, 'PENDING')

    def test_unique_transaction_reference(self):
        self.make_transaction()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                self.make_transaction()

    def test_required_transaction_fields_are_validated(self):
        required_field_transaction = Transaction(transaction_type='TRANSFER')
        with self.assertRaises(ValidationError):
            required_field_transaction.full_clean()

    def test_negative_transaction_amount_is_rejected(self):
        transaction = self.make_transaction(amount=Decimal('-1.00'))
        with self.assertRaises(ValidationError):
            transaction.full_clean()

    def test_negative_balance_is_rejected(self):
        transaction = self.make_transaction(old_bal_initiator=Decimal('-1.00'))
        with self.assertRaises(ValidationError):
            transaction.full_clean()

    def test_prediction_creation_and_relationship(self):
        transaction = self.make_transaction()
        prediction = Prediction.objects.create(
            transaction=transaction,
            predicted_class=1,
            fraud_probability=Decimal('0.775666'),
            prediction_label='fraud',
            model_type='DecisionTreeClassifier',
        )
        self.assertEqual(transaction.predictions.count(), 1)
        self.assertEqual(prediction.transaction, transaction)

    def test_fraud_probability_must_be_between_zero_and_one(self):
        transaction = self.make_transaction()
        prediction = Prediction(
            transaction=transaction,
            predicted_class=1,
            fraud_probability=Decimal('1.000001'),
            prediction_label='fraud',
            model_type='DecisionTreeClassifier',
        )
        with self.assertRaises(ValidationError):
            prediction.full_clean()

    def test_review_status_change_and_audit_fields(self):
        transaction = self.make_transaction()
        review = AnomalyReview.objects.create(transaction=transaction)
        self.assertEqual(review.status, 'AWAITING_REVIEW')
        review.status = 'UNDER_INVESTIGATION'
        review.save()
        review.refresh_from_db()
        self.assertEqual(review.status, 'UNDER_INVESTIGATION')


class PersistenceServiceTests(TestCase):
    def transaction_data(self, reference='TX-PERSIST-001', transaction_type='TRANSFER'):
        return {
            'reference': reference,
            'transaction_type': transaction_type,
            'amount': '150000.00',
            'oldBalInitiator': '500000.00',
            'newBalInitiator': '350000.00',
            'oldBalRecipient': '100000.00',
            'newBalRecipient': '250000.00',
        }

    def prediction_data(self, **overrides):
        values = {
            'predicted_class': 1,
            'fraud_probability': 0.775666,
            'prediction_label': 'fraud',
            'model_type': 'DecisionTreeClassifier',
            'model_identifier': 'transfer_tree_v3',
        }
        values.update(overrides)
        return values

    def test_successful_transaction_persistence(self):
        record = save_transaction(self.transaction_data())
        self.assertEqual(record.reference, 'TX-PERSIST-001')
        self.assertEqual(record.processing_status, 'PENDING')

    def test_duplicate_transaction_reference_is_rejected(self):
        save_transaction(self.transaction_data())
        with self.assertRaises(DuplicateTransactionError):
            save_transaction(self.transaction_data())

    def test_invalid_transaction_data_is_rejected(self):
        data = self.transaction_data()
        data.pop('newBalRecipient')
        with self.assertRaises(InvalidTransactionDataError):
            save_transaction(data)

        negative = self.transaction_data()
        negative['amount'] = '-1.00'
        with self.assertRaises(InvalidTransactionDataError):
            save_transaction(negative)

    def test_successful_prediction_persistence(self):
        record = save_transaction(self.transaction_data())
        prediction = save_prediction(record, self.prediction_data())
        record.refresh_from_db()
        self.assertEqual(prediction.transaction, record)
        self.assertEqual(prediction.fraud_probability, Decimal('0.775666'))
        self.assertEqual(record.processing_status, 'COMPLETED')

    def test_invalid_prediction_data_is_rejected(self):
        record = save_transaction(self.transaction_data())
        with self.assertRaises(InvalidPredictionDataError):
            save_prediction(record, self.prediction_data(fraud_probability=1.1))

    def test_prediction_failure_preserves_transaction_and_marks_failed(self):
        record = save_transaction(self.transaction_data())
        mark_prediction_failed(record)
        record.refresh_from_db()
        self.assertTrue(Transaction.objects.filter(reference=record.reference).exists())
        self.assertEqual(record.processing_status, 'FAILED')
        self.assertFalse(record.predictions.exists())

    def test_unsupported_transaction_is_marked_clearly(self):
        record = save_transaction(self.transaction_data(transaction_type='CASH_OUT'))
        mark_transaction_unsupported(record)
        record.refresh_from_db()
        self.assertEqual(record.processing_status, 'UNSUPPORTED')
        self.assertFalse(record.predictions.exists())

    def test_prediction_save_rollback_keeps_transaction_pending(self):
        record = save_transaction(self.transaction_data())
        with patch.object(Prediction, 'save', side_effect=IntegrityError('database failure')):
            with self.assertRaises(InvalidPredictionDataError):
                save_prediction(record, self.prediction_data())
        record.refresh_from_db()
        self.assertEqual(record.processing_status, 'PENDING')
        self.assertTrue(Transaction.objects.filter(reference=record.reference).exists())


class TransactionProcessingServiceTests(TestCase):
    def transaction_data(self, reference='TX-PROCESS-001', transaction_type='TRANSFER'):
        return {
            'reference': reference,
            'transaction_type': transaction_type,
            'amount': '150000.00',
            'oldBalInitiator': '500000.00',
            'newBalInitiator': '350000.00',
            'oldBalRecipient': '100000.00',
            'newBalRecipient': '250000.00',
            'transaction_timestamp': '2026-12-04T12:00:00Z',
        }

    def mocked_prediction(self, **overrides):
        values = {
            'predicted_class': 1,
            'fraud_probability': 0.775666,
            'prediction_label': 'fraud',
            'model_type': 'DecisionTreeClassifier',
            'model_identifier': 'transfer_tree_v3',
            'features_used': [
                'amount', 'oldBalInitiator', 'newBalInitiator',
                'oldBalRecipient', 'newBalRecipient',
            ],
        }
        values.update(overrides)
        return values

    @patch('fraud_monitor.services.transaction_processing_service.predict_transaction')
    def test_successful_transfer_processing(self, prediction_mock):
        prediction_mock.return_value = self.mocked_prediction()
        result = process_transaction(self.transaction_data())

        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['transaction'].processing_status, 'COMPLETED')
        self.assertEqual(result['prediction'].fraud_probability, Decimal('0.775666'))

        predicted_features = prediction_mock.call_args.args[0]
        self.assertEqual(list(predicted_features), [
            'amount', 'oldBalInitiator', 'newBalInitiator',
            'oldBalRecipient', 'newBalRecipient',
        ])
        self.assertEqual(predicted_features['amount'], 150000.0)

    def test_unsupported_transaction_is_saved_without_prediction(self):
        with patch('fraud_monitor.services.transaction_processing_service.predict_transaction') as prediction_mock:
            result = process_transaction(self.transaction_data(transaction_type='CASH_OUT'))

        prediction_mock.assert_not_called()
        self.assertEqual(result['status'], 'unsupported')
        self.assertEqual(result['transaction'].processing_status, 'UNSUPPORTED')
        self.assertIsNone(result['prediction'])

    @patch('fraud_monitor.services.transaction_processing_service.predict_transaction')
    def test_prediction_failure_preserves_transaction(self, prediction_mock):
        prediction_mock.side_effect = PredictionError('model unavailable')
        result = process_transaction(self.transaction_data())

        self.assertEqual(result['status'], 'prediction_failed')
        self.assertEqual(result['transaction'].processing_status, 'FAILED')
        self.assertTrue(Transaction.objects.filter(reference='TX-PROCESS-001').exists())
        self.assertFalse(result['transaction'].predictions.exists())

    def test_duplicate_transaction_reference_is_reported(self):
        process_transaction(self.transaction_data())
        with self.assertRaises(DuplicateProcessedTransactionError):
            process_transaction(self.transaction_data())

    def test_invalid_transaction_data_is_reported(self):
        data = self.transaction_data()
        data.pop('amount')
        with self.assertRaises(InvalidTransactionProcessingDataError):
            process_transaction(data)

    def test_actual_model_integration_processing(self):
        get_model_artifact.cache_clear()
        result = process_transaction(self.transaction_data(reference='TX-PROCESS-REAL'))
        self.assertIn(result['status'], ('completed', 'prediction_failed'))
        self.assertTrue(Transaction.objects.filter(reference='TX-PROCESS-REAL').exists())
        if result['status'] == 'completed':
            self.assertIn(result['prediction'].predicted_class, (0, 1))
            self.assertIsInstance(result['prediction'].fraud_probability, Decimal)


class OverviewViewTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='overview-user',
            password='test-password',
        )
        self.client.force_login(self.user)

    def create_transaction(self, reference, transaction_type, amount, timestamp=None):
        return Transaction.objects.create(
            reference=reference,
            transaction_type=transaction_type,
            amount=Decimal(amount),
            old_bal_initiator=Decimal('500000.00'),
            new_bal_initiator=Decimal('350000.00'),
            old_bal_recipient=Decimal('100000.00'),
            new_bal_recipient=Decimal('250000.00'),
            transaction_timestamp=timestamp or timezone.now(),
        )

    def test_overview_real_aggregates(self):
        transfer = self.create_transaction('TX-OV-1', 'TRANSFER', '100.00')
        self.create_transaction('TX-OV-2', 'CASH_IN', '200.00')
        self.create_transaction('TX-OV-3', 'CASH_OUT', '300.00')

        Prediction.objects.create(
            transaction=transfer,
            predicted_class=1,
            fraud_probability=Decimal('0.800000'),
            prediction_label='fraud',
            model_type='DecisionTreeClassifier',
        )
        AnomalyReview.objects.create(
            transaction=transfer,
            status='CONFIRMED_FRAUD',
        )

        response = self.client.get(reverse('fraud_monitor:overview'))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['stats']['total_transactions'], 3)
        self.assertEqual(response.context['stats']['flagged_transactions'], 1)
        self.assertEqual(response.context['stats']['confirmed_transactions'], 1)
        self.assertEqual(response.context['stats']['awaiting_review'], 0)
        self.assertEqual(response.context['stats']['total_value'], 'UGX 600')
        self.assertEqual(response.context['stats']['fraud_value'], 'UGX 100')

    def test_overview_counts_awaiting_review(self):
        transaction = self.create_transaction('TX-OV-4', 'TRANSFER', '50.00')
        AnomalyReview.objects.create(
            transaction=transaction,
            status='AWAITING_REVIEW',
        )

        response = self.client.get(reverse('fraud_monitor:overview'))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['stats']['awaiting_review'], 1)

    def test_recent_transactions_are_newest_first(self):
        older = self.create_transaction(
            'TX-OLD', 'TRANSFER', '100.00', timezone.now() - timedelta(hours=2)
        )
        newer = self.create_transaction(
            'TX-NEW', 'CASH_OUT', '200.00', timezone.now()
        )

        response = self.client.get(reverse('fraud_monitor:overview'))
        recent = response.context['recent_transactions']

        self.assertEqual(recent[0]['ref'], newer.reference)
        self.assertEqual(recent[1]['ref'], older.reference)

    def test_empty_database_overview(self):
        response = self.client.get(reverse('fraud_monitor:overview'))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['stats']['total_transactions'], 0)
        self.assertEqual(response.context['stats']['total_value'], 'UGX 0')
        self.assertEqual(response.context['recent_transactions'], [])

    def test_missing_prediction_uses_processing_status(self):
        self.create_transaction('TX-PENDING', 'CASH_IN', '75.00')

        response = self.client.get(reverse('fraud_monitor:overview'))

        recent = response.context['recent_transactions']
        self.assertEqual(recent[0]['status'], 'Pending')


class TransactionsViewTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='transactions-user',
            password='test-password',
        )
        self.client.force_login(self.user)

    def create_transaction(self, reference, transaction_type='TRANSFER', status='PENDING', timestamp=None):
        return Transaction.objects.create(
            reference=reference,
            transaction_type=transaction_type,
            amount=Decimal('150000.00'),
            old_bal_initiator=Decimal('500000.00'),
            new_bal_initiator=Decimal('350000.00'),
            old_bal_recipient=Decimal('100000.00'),
            new_bal_recipient=Decimal('250000.00'),
            transaction_timestamp=timestamp or timezone.now(),
            processing_status=status,
        )

    def test_transactions_are_filtered_by_reference_type_status_and_date_range(self):
        today = timezone.localdate()
        self.create_transaction('TX-FILTER-MATCH', 'TRANSFER', 'COMPLETED')
        self.create_transaction('OTHER-REFERENCE', 'TRANSFER', 'COMPLETED')
        self.create_transaction('TX-FILTER-FAILED', 'TRANSFER', 'FAILED')
        self.create_transaction(
            'TX-FILTER-OLD',
            'TRANSFER',
            'COMPLETED',
            timezone.now() - timedelta(days=3),
        )

        response = self.client.get(reverse('fraud_monitor:transactions'), {
            'reference': 'filter',
            'type': 'TRANSFER',
            'status': 'COMPLETED',
            'date_from': today.isoformat(),
            'date_to': today.isoformat(),
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['page_obj'].paginator.count, 1)
        self.assertEqual(response.context['transactions'][0]['ref'], 'TX-FILTER-MATCH')

    def test_transactions_are_paginated_and_keep_filters_in_page_links(self):
        now = timezone.now()
        for index in range(12):
            self.create_transaction(
                f'TX-PAGE-{index:02d}',
                status='COMPLETED',
                timestamp=now + timedelta(seconds=index),
            )

        response = self.client.get(reverse('fraud_monitor:transactions'), {
            'reference': 'TX-PAGE',
            'page': '2',
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['page_obj'].number, 2)
        self.assertEqual(len(response.context['transactions']), 2)
        self.assertIn('reference=TX-PAGE', response.context['navigation_urls']['previous'])

    def test_transaction_detail_shows_information_and_prediction_history(self):
        transaction = self.create_transaction('TX-DETAIL-001', status='COMPLETED')
        Prediction.objects.create(
            transaction=transaction,
            predicted_class=1,
            fraud_probability=Decimal('0.775666'),
            prediction_label='fraud',
            model_type='DecisionTreeClassifier',
        )

        response = self.client.get(reverse(
            'fraud_monitor:transaction_detail',
            args=[transaction.pk],
        ))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, transaction.reference)
        self.assertContains(response, 'Prediction history')
        self.assertContains(response, 'Fraud')
        self.assertEqual(len(response.context['predictions']), 1)

    def test_transaction_detail_handles_missing_predictions(self):
        transaction = self.create_transaction('TX-DETAIL-EMPTY')

        response = self.client.get(reverse(
            'fraud_monitor:transaction_detail',
            args=[transaction.pk],
        ))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'No predictions have been recorded')
        self.assertEqual(list(response.context['predictions']), [])

    def test_empty_filter_results_show_empty_state(self):
        self.create_transaction('TX-EMPTY-001')

        response = self.client.get(reverse('fraud_monitor:transactions'), {
            'reference': 'does-not-exist',
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['page_obj'].paginator.count, 0)
        self.assertContains(response, 'No transactions match these filters.')


class AnomalyWorkflowTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='anomaly-viewer',
            password='test-password',
        )
        self.client.force_login(self.user)

    def create_anomaly(self, reference, probability='0.850000', timestamp=None, label='fraud'):
        transaction_record = Transaction.objects.create(
            reference=reference,
            transaction_type=Transaction.TransactionType.TRANSFER,
            amount=Decimal('250000.00'),
            old_bal_initiator=Decimal('500000.00'),
            new_bal_initiator=Decimal('250000.00'),
            old_bal_recipient=Decimal('100000.00'),
            new_bal_recipient=Decimal('350000.00'),
            transaction_timestamp=timestamp or timezone.now(),
            processing_status=Transaction.ProcessingStatus.COMPLETED,
        )
        prediction = Prediction.objects.create(
            transaction=transaction_record,
            predicted_class=1 if label == 'fraud' else 0,
            fraud_probability=Decimal(probability),
            prediction_label=label,
            model_type='DecisionTreeClassifier',
        )
        return transaction_record, prediction

    def create_reviewer(self, with_permission=True):
        user = get_user_model().objects.create_user(
            username='reviewer',
            password='strong-test-password',
        )
        if with_permission:
            permission = Permission.objects.get(
                content_type__app_label='fraud_monitor',
                codename='change_anomalyreview',
            )
            user.user_permissions.add(permission)
        self.client.force_login(user)
        return user

    def test_anomalies_are_filtered_by_reference_probability_status_and_dates(self):
        today = timezone.localdate()
        matching, _ = self.create_anomaly(
            'TX-ANOMALY-MATCH',
            '0.930000',
            timezone.now(),
        )
        reviewed, _ = self.create_anomaly(
            'TX-ANOMALY-REVIEWED',
            '0.970000',
            timezone.now(),
        )
        AnomalyReview.objects.create(
            transaction=reviewed,
            status=AnomalyReview.ReviewStatus.CONFIRMED_FRAUD,
        )
        self.create_anomaly('TX-ANOMALY-LOW', '0.650000', timezone.now())
        self.create_anomaly(
            'TX-ANOMALY-OLD',
            '0.990000',
            timezone.now() - timedelta(days=4),
        )

        response = self.client.get(reverse('fraud_monitor:anomalies'), {
            'reference': 'MATCH',
            'probability_min': '0.90',
            'status': AnomalyReview.ReviewStatus.AWAITING_REVIEW,
            'date_from': today.isoformat(),
            'date_to': today.isoformat(),
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context['anomalies']), 1)
        self.assertEqual(response.context['anomalies'][0]['record'], matching)
        self.assertContains(response, '93.00%')

    def test_anomalies_can_be_sorted_by_probability(self):
        lower, _ = self.create_anomaly('TX-SORT-LOW', '0.710000')
        higher, _ = self.create_anomaly('TX-SORT-HIGH', '0.990000')

        response = self.client.get(reverse('fraud_monitor:anomalies'), {
            'sort': 'probability',
        })

        anomalies = response.context['anomalies']
        self.assertEqual(anomalies[0]['record'], higher)
        self.assertEqual(anomalies[1]['record'], lower)

    def test_only_latest_completed_fraud_predictions_are_listed(self):
        transaction_record, _ = self.create_anomaly('TX-ANOMALY-LATEST')
        Prediction.objects.create(
            transaction=transaction_record,
            predicted_class=0,
            fraud_probability=Decimal('0.100000'),
            prediction_label='not_fraud',
            model_type='DecisionTreeClassifier',
        )

        response = self.client.get(reverse('fraud_monitor:anomalies'))

        self.assertEqual(response.context['page_obj'].paginator.count, 0)

    def test_review_actions_record_status_reviewer_and_time(self):
        reviewer = self.create_reviewer()
        statuses = (
            AnomalyReview.ReviewStatus.UNDER_INVESTIGATION,
            AnomalyReview.ReviewStatus.CONFIRMED_FRAUD,
            AnomalyReview.ReviewStatus.REVIEWED_NOT_FRAUD,
        )
        for index, status in enumerate(statuses):
            with self.subTest(status=status):
                transaction_record, _ = self.create_anomaly(f'TX-REVIEW-{index}')
                response = self.client.post(
                    reverse('fraud_monitor:review_anomaly', args=[transaction_record.pk]),
                    {'status': status},
                )
                review = AnomalyReview.objects.get(transaction=transaction_record)

                self.assertEqual(response.status_code, 302)
                self.assertEqual(review.status, status)
                self.assertEqual(review.reviewed_by, reviewer)
                self.assertIsNotNone(review.reviewed_at)

    def test_under_investigation_can_be_resolved_as_not_fraud(self):
        reviewer = self.create_reviewer()
        transaction_record, _ = self.create_anomaly('TX-REVIEW-RESOLVE')
        AnomalyReview.objects.create(
            transaction=transaction_record,
            status=AnomalyReview.ReviewStatus.UNDER_INVESTIGATION,
        )

        response = self.client.post(
            reverse('fraud_monitor:review_anomaly', args=[transaction_record.pk]),
            {'status': AnomalyReview.ReviewStatus.REVIEWED_NOT_FRAUD},
        )

        review = AnomalyReview.objects.get(transaction=transaction_record)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(review.status, AnomalyReview.ReviewStatus.REVIEWED_NOT_FRAUD)
        self.assertEqual(review.reviewed_by, reviewer)
        self.assertIsNotNone(review.reviewed_at)

    def test_unauthenticated_and_unauthorized_users_cannot_review(self):
        transaction_record, _ = self.create_anomaly('TX-REVIEW-AUTH')
        review_url = reverse('fraud_monitor:review_anomaly', args=[transaction_record.pk])
        self.client.logout()

        anonymous_response = self.client.post(
            review_url,
            {'status': AnomalyReview.ReviewStatus.CONFIRMED_FRAUD},
        )
        self.assertEqual(anonymous_response.status_code, 302)
        self.assertIn(reverse('fraud_monitor:login'), anonymous_response.url)

        self.create_reviewer(with_permission=False)
        unauthorized_response = self.client.post(
            review_url,
            {'status': AnomalyReview.ReviewStatus.CONFIRMED_FRAUD},
        )
        self.assertEqual(unauthorized_response.status_code, 403)
        self.assertFalse(AnomalyReview.objects.filter(transaction=transaction_record).exists())

    def test_invalid_transitions_and_unknown_statuses_are_rejected(self):
        self.create_reviewer()
        transaction_record, _ = self.create_anomaly('TX-REVIEW-INVALID')
        review = AnomalyReview.objects.create(
            transaction=transaction_record,
            status=AnomalyReview.ReviewStatus.CONFIRMED_FRAUD,
        )

        response = self.client.post(
            reverse('fraud_monitor:review_anomaly', args=[transaction_record.pk]),
            {'status': AnomalyReview.ReviewStatus.REVIEWED_NOT_FRAUD},
        )
        unknown_status_response = self.client.post(
            reverse('fraud_monitor:review_anomaly', args=[transaction_record.pk]),
            {'status': 'NOT_A_REVIEW_STATUS'},
        )

        review.refresh_from_db()
        self.assertEqual(response.status_code, 400)
        self.assertEqual(unknown_status_response.status_code, 400)
        self.assertEqual(review.status, AnomalyReview.ReviewStatus.CONFIRMED_FRAUD)
        self.assertIsNone(review.reviewed_at)

    def test_invalid_initial_transition_does_not_create_review(self):
        self.create_reviewer()
        transaction_record, _ = self.create_anomaly('TX-REVIEW-INITIAL-INVALID')

        response = self.client.post(
            reverse('fraud_monitor:review_anomaly', args=[transaction_record.pk]),
            {'status': AnomalyReview.ReviewStatus.AWAITING_REVIEW},
        )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(AnomalyReview.objects.filter(transaction=transaction_record).exists())

    def test_review_endpoint_requires_post_and_csrf(self):
        reviewer = self.create_reviewer()
        transaction_record, _ = self.create_anomaly('TX-REVIEW-CSRF')
        review_url = reverse('fraud_monitor:review_anomaly', args=[transaction_record.pk])

        get_response = self.client.get(review_url)
        self.assertEqual(get_response.status_code, 405)

        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(reviewer)
        csrf_client.get(reverse('fraud_monitor:anomalies'))
        response = csrf_client.post(
            review_url,
            {'status': AnomalyReview.ReviewStatus.CONFIRMED_FRAUD},
        )

        self.assertEqual(response.status_code, 403)
        self.assertFalse(AnomalyReview.objects.filter(transaction=transaction_record).exists())

    def test_empty_anomaly_list_and_non_fraud_predictions(self):
        self.create_anomaly('TX-ONLY-LEGIT', '0.020000', label='not_fraud')

        response = self.client.get(reverse('fraud_monitor:anomalies'))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['page_obj'].paginator.count, 0)
        self.assertContains(response, 'No transactions are currently flagged')


class AnalyticsViewTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='analytics-user',
            password='test-password',
        )
        self.client.force_login(self.user)

    def create_transaction(self, reference, transaction_type, amount, timestamp):
        return Transaction.objects.create(
            reference=reference,
            transaction_type=transaction_type,
            amount=Decimal(amount),
            old_bal_initiator=Decimal('500000.00'),
            new_bal_initiator=Decimal('350000.00'),
            old_bal_recipient=Decimal('100000.00'),
            new_bal_recipient=Decimal('250000.00'),
            transaction_timestamp=timestamp,
            processing_status=Transaction.ProcessingStatus.COMPLETED,
        )

    def create_prediction(self, transaction_record, label, probability, status='COMPLETED'):
        return Prediction.objects.create(
            transaction=transaction_record,
            predicted_class=1 if label == 'fraud' else 0,
            fraud_probability=Decimal(probability),
            prediction_label=label,
            model_type='DecisionTreeClassifier',
            status=status,
        )

    def test_analytics_aggregates_transactions_predictions_and_confirmed_reviews(self):
        now = timezone.now()
        fraud_transaction = self.create_transaction('TX-ANALYTICS-FRAUD', 'TRANSFER', '100.00', now)
        legit_transaction = self.create_transaction(
            'TX-ANALYTICS-LEGIT', 'TRANSFER', '200.00', now - timedelta(days=1)
        )
        self.create_transaction(
            'TX-ANALYTICS-NO-PREDICTION', 'CASH_IN', '300.00', now - timedelta(days=2)
        )
        self.create_transaction(
            'TX-ANALYTICS-OLD', 'CASH_OUT', '900.00', now - timedelta(days=8)
        )
        self.create_prediction(fraud_transaction, 'fraud', '0.850000')
        self.create_prediction(legit_transaction, 'fraud', '0.910000')
        self.create_prediction(legit_transaction, 'not_fraud', '0.250000')
        self.create_prediction(legit_transaction, 'fraud', '0.990000', status='FAILED')
        AnomalyReview.objects.create(
            transaction=fraud_transaction,
            status=AnomalyReview.ReviewStatus.CONFIRMED_FRAUD,
        )

        response = self.client.get(reverse('fraud_monitor:analytics'), {'period': '7d'})

        self.assertEqual(response.status_code, 200)
        totals = response.context['totals']
        self.assertEqual(totals['transaction_count'], 3)
        self.assertEqual(totals['transaction_value'], Decimal('600.00'))
        self.assertEqual(totals['flagged_count'], 1)
        self.assertEqual(totals['confirmed_count'], 1)
        self.assertEqual(totals['predicted_fraud_count'], 1)
        self.assertEqual(totals['predicted_legitimate_count'], 1)
        type_data = {row['label']: row for row in response.context['transaction_types']}
        self.assertEqual(type_data['Transfer']['count'], 2)
        self.assertEqual(type_data['Transfer']['value'], Decimal('300.00'))
        self.assertEqual(type_data['Cash in']['count'], 1)
        buckets = {row['label']: row['count'] for row in response.context['probability_distribution']}
        self.assertEqual(buckets['20-40%'], 1)
        self.assertEqual(buckets['80-100%'], 1)

    def test_analytics_custom_date_range_includes_end_date_and_excludes_outside(self):
        today = timezone.localdate()
        start = today - timedelta(days=2)
        start_at = timezone.make_aware(datetime.combine(start, datetime.min.time()))
        end_at = timezone.make_aware(datetime.combine(today, datetime.min.time()))
        after_end = end_at + timedelta(days=1)
        self.create_transaction('TX-CUSTOM-START', 'TRANSFER', '100.00', start_at)
        self.create_transaction('TX-CUSTOM-END', 'CASH_IN', '200.00', end_at)
        self.create_transaction('TX-CUSTOM-OUTSIDE', 'DEBIT', '400.00', after_end)

        response = self.client.get(reverse('fraud_monitor:analytics'), {
            'period': 'custom',
            'date_from': start.isoformat(),
            'date_to': today.isoformat(),
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['date_from'], start)
        self.assertEqual(response.context['date_to'], today)
        self.assertEqual(response.context['totals']['transaction_count'], 2)
        self.assertEqual(response.context['totals']['transaction_value'], Decimal('300.00'))

    def test_invalid_custom_range_displays_errors_and_uses_safe_default_range(self):
        response = self.client.get(reverse('fraud_monitor:analytics'), {
            'period': 'custom',
            'date_from': '2026-12-10',
            'date_to': '2026-12-01',
        })

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context['filter_form'].is_valid())
        self.assertEqual(response.context['period'], '7d')
        self.assertContains(response, 'The end date must be on or after the start date.')

    def test_empty_analytics_returns_zero_aggregates_and_chart_buckets(self):
        response = self.client.get(reverse('fraud_monitor:analytics'))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['totals']['transaction_count'], 0)
        self.assertEqual(response.context['totals']['transaction_value'], Decimal('0.00'))
        self.assertEqual(response.context['totals']['flagged_count'], 0)
        self.assertEqual(response.context['totals']['confirmed_count'], 0)
        self.assertFalse(response.context['has_transactions'])
        self.assertFalse(response.context['has_predictions'])
        self.assertEqual(
            [row['count'] for row in response.context['probability_distribution']],
            [0, 0, 0, 0, 0],
        )


class UserSettingsViewTests(TestCase):
    def setUp(self):
        self.user_model = get_user_model()
        self.user = self.user_model.objects.create_user(
            username='settings-owner',
            email='owner@example.com',
            password='valid-test-password',
        )
        self.client.force_login(self.user)
        self.settings_url = reverse('fraud_monitor:settings')

    def test_settings_access_creates_and_displays_default_values(self):
        self.assertFalse(UserSettings.objects.filter(user=self.user).exists())

        response = self.client.get(self.settings_url)

        settings_record = UserSettings.objects.get(user=self.user)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(settings_record.timezone, UserSettings.DisplayTimezone.KAMPALA)
        self.assertEqual(settings_record.currency, UserSettings.DisplayCurrency.UGX)
        self.assertTrue(settings_record.high_severity_notifications)
        self.assertFalse(settings_record.daily_summary_notifications)
        self.assertContains(response, 'Africa/Kampala')
        self.assertContains(response, 'UGX, Ugandan shilling')
        self.assertContains(response, 'checked')

    def test_profile_changes_are_saved_and_displayed(self):
        response = self.client.post(self.settings_url, {
            'section': 'profile',
            'full_name': 'Alex Reviewer',
            'email': 'alex@example.com',
        })

        self.assertEqual(response.status_code, 302)
        self.user.refresh_from_db()
        self.assertEqual(self.user.first_name, 'Alex')
        self.assertEqual(self.user.last_name, 'Reviewer')
        self.assertEqual(self.user.email, 'alex@example.com')
        response = self.client.get(self.settings_url)
        self.assertContains(response, 'value="Alex Reviewer"')
        self.assertContains(response, 'value="alex@example.com"')

    def test_preferences_are_saved_and_reloaded(self):
        response = self.client.post(self.settings_url, {
            'section': 'preferences',
            'preferences-timezone': UserSettings.DisplayTimezone.UTC,
            'preferences-currency': UserSettings.DisplayCurrency.USD,
        })

        self.assertEqual(response.status_code, 302)
        settings_record = UserSettings.objects.get(user=self.user)
        self.assertEqual(settings_record.timezone, UserSettings.DisplayTimezone.UTC)
        self.assertEqual(settings_record.currency, UserSettings.DisplayCurrency.USD)
        response = self.client.get(self.settings_url)
        self.assertContains(response, '<option value="UTC" selected')
        self.assertContains(response, '<option value="USD" selected')

    def test_notifications_are_saved_and_unchecked_values_become_false(self):
        UserSettings.objects.create(
            user=self.user,
            high_severity_notifications=True,
            daily_summary_notifications=True,
        )

        response = self.client.post(self.settings_url, {
            'section': 'notifications',
            'notifications-high_severity_notifications': 'on',
        })

        self.assertEqual(response.status_code, 302)
        settings_record = UserSettings.objects.get(user=self.user)
        self.assertTrue(settings_record.high_severity_notifications)
        self.assertFalse(settings_record.daily_summary_notifications)
        response = self.client.get(self.settings_url)
        self.assertContains(response, 'notifications-high_severity_notifications')

    def test_invalid_settings_and_profile_values_are_not_saved(self):
        settings_record = UserSettings.objects.create(user=self.user)
        response = self.client.post(self.settings_url, {
            'section': 'preferences',
            'preferences-timezone': 'Mars/Olympus',
            'preferences-currency': 'XYZ',
        })

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Select a valid choice')
        settings_record.refresh_from_db()
        self.assertEqual(settings_record.timezone, UserSettings.DisplayTimezone.KAMPALA)
        self.assertEqual(settings_record.currency, UserSettings.DisplayCurrency.UGX)

        response = self.client.post(self.settings_url, {
            'section': 'profile',
            'full_name': 'Should not save',
            'email': 'not-an-email',
        })
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Enter a valid email address')
        self.user.refresh_from_db()
        self.assertEqual(self.user.first_name, '')
        self.assertEqual(self.user.email, 'owner@example.com')

    def test_unknown_settings_section_is_rejected(self):
        response = self.client.post(self.settings_url, {'section': 'unexpected'})

        self.assertEqual(response.status_code, 400)
        self.assertFalse(UserSettings.objects.filter(user=self.user).exists())

    def test_settings_are_isolated_to_the_authenticated_user(self):
        other_user = self.user_model.objects.create_user(
            username='other-settings-user',
            email='other@example.com',
            password='valid-test-password',
        )
        other_settings = UserSettings.objects.create(
            user=other_user,
            timezone=UserSettings.DisplayTimezone.NAIROBI,
            currency=UserSettings.DisplayCurrency.KES,
            high_severity_notifications=False,
            daily_summary_notifications=True,
        )

        response = self.client.post(self.settings_url, {
            'section': 'preferences',
            'user': str(other_user.pk),
            'preferences-timezone': UserSettings.DisplayTimezone.UTC,
            'preferences-currency': UserSettings.DisplayCurrency.USD,
        })

        self.assertEqual(response.status_code, 302)
        self.assertEqual(UserSettings.objects.get(user=self.user).timezone, UserSettings.DisplayTimezone.UTC)
        other_settings.refresh_from_db()
        self.assertEqual(other_settings.timezone, UserSettings.DisplayTimezone.NAIROBI)
        self.assertEqual(other_settings.currency, UserSettings.DisplayCurrency.KES)

    def test_password_change_uses_django_hashing_and_preserves_session(self):
        response = self.client.post(self.settings_url, {
            'section': 'password',
            'old_password': 'valid-test-password',
            'new_password1': 'Different-valid-test-password-2026',
            'new_password2': 'Different-valid-test-password-2026',
        })

        self.assertEqual(response.status_code, 302)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('Different-valid-test-password-2026'))
        self.assertTrue(self.client.session.get('_auth_user_id'))
        self.assertEqual(self.client.get(self.settings_url).status_code, 200)

    def test_invalid_password_change_is_rejected(self):
        response = self.client.post(self.settings_url, {
            'section': 'password',
            'old_password': 'incorrect-password',
            'new_password1': 'Different-valid-test-password-2026',
            'new_password2': 'Different-valid-test-password-2026',
        })

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Your old password was entered incorrectly')
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('valid-test-password'))

    def test_anonymous_users_are_redirected_to_login(self):
        self.client.logout()

        response = self.client.get(self.settings_url)

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse('fraud_monitor:login'), response.url)

    def test_settings_post_requires_csrf_token(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.user)
        csrf_client.get(self.settings_url)

        response = csrf_client.post(self.settings_url, {
            'section': 'profile',
            'full_name': 'No CSRF Token',
            'email': 'csrf@example.com',
        })

        self.assertEqual(response.status_code, 403)
        self.user.refresh_from_db()
        self.assertEqual(self.user.first_name, '')


class EndToEndWorkflowTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='workflow-user',
            password='workflow-password',
        )
        permission = Permission.objects.get(
            content_type__app_label='fraud_monitor',
            codename='change_anomalyreview',
        )
        self.user.user_permissions.add(permission)
        self.client.force_login(self.user)
        self.submit_url = reverse('fraud_monitor:submit_transaction')

    def submit_payload(self, reference='TX-WORKFLOW-001', transaction_type='TRANSFER'):
        return {
            'reference': reference,
            'transaction_type': transaction_type,
            'amount': '125000.00',
            'old_bal_initiator': '500000.00',
            'new_bal_initiator': '375000.00',
            'old_bal_recipient': '100000.00',
            'new_bal_recipient': '225000.00',
        }

    @patch('fraud_monitor.services.transaction_processing_service.predict_transaction')
    def test_valid_transfer_reaches_prediction_transactions_anomaly_review_and_dashboards(
        self,
        prediction_mock,
    ):
        prediction_mock.return_value = {
            'predicted_class': 1,
            'fraud_probability': 0.910000,
            'prediction_label': 'fraud',
            'model_type': 'DecisionTreeClassifier',
            'model_identifier': 'transfer_tree_v3',
        }

        submit_response = self.client.post(
            self.submit_url,
            self.submit_payload(),
        )
        self.assertRedirects(
            submit_response,
            reverse('fraud_monitor:transactions'),
        )
        record = Transaction.objects.get(reference='TX-WORKFLOW-001')
        prediction = Prediction.objects.get(transaction=record)
        self.assertEqual(record.processing_status, Transaction.ProcessingStatus.COMPLETED)
        self.assertEqual(prediction.prediction_label, 'fraud')

        transactions_response = self.client.get(reverse('fraud_monitor:transactions'))
        self.assertContains(transactions_response, 'TX-WORKFLOW-001')

        anomalies_response = self.client.get(reverse('fraud_monitor:anomalies'))
        self.assertContains(anomalies_response, 'TX-WORKFLOW-001')

        review_response = self.client.post(
            reverse('fraud_monitor:review_anomaly', args=[record.pk]),
            {'status': AnomalyReview.ReviewStatus.CONFIRMED_FRAUD},
        )
        self.assertEqual(review_response.status_code, 302)
        review = AnomalyReview.objects.get(transaction=record)
        self.assertEqual(review.status, AnomalyReview.ReviewStatus.CONFIRMED_FRAUD)
        self.assertEqual(review.reviewed_by, self.user)
        self.assertIsNotNone(review.reviewed_at)

        overview_response = self.client.get(reverse('fraud_monitor:overview'))
        self.assertEqual(overview_response.context['stats']['flagged_transactions'], 1)
        self.assertEqual(overview_response.context['stats']['confirmed_transactions'], 1)

        analytics_response = self.client.get(
            reverse('fraud_monitor:analytics'),
            {'period': '7d'},
        )
        self.assertEqual(analytics_response.context['totals']['transaction_count'], 1)
        self.assertEqual(analytics_response.context['totals']['flagged_count'], 1)
        self.assertEqual(analytics_response.context['totals']['confirmed_count'], 1)

    def test_invalid_duplicate_and_unsupported_submissions_are_handled(self):
        invalid_response = self.client.post(self.submit_url, {
            'reference': '',
            'transaction_type': 'TRANSFER',
            'amount': '-1',
            'old_bal_initiator': '500',
            'new_bal_initiator': '400',
            'old_bal_recipient': '100',
            'new_bal_recipient': '200',
        })
        self.assertRedirects(invalid_response, reverse('fraud_monitor:transactions'))
        self.assertFalse(Transaction.objects.exists())

        first_response = self.client.post(
            self.submit_url,
            self.submit_payload(reference='TX-DUPLICATE-001'),
        )
        self.assertEqual(first_response.status_code, 302)

        with patch(
            'fraud_monitor.services.transaction_processing_service.predict_transaction'
        ) as prediction_mock:
            duplicate_response = self.client.post(
                self.submit_url,
                self.submit_payload(reference='TX-DUPLICATE-001'),
            )
        prediction_mock.assert_not_called()
        self.assertEqual(duplicate_response.status_code, 302)
        self.assertContains(
            self.client.get(reverse('fraud_monitor:transactions'), follow=True),
            'Transaction reference already exists',
        )

        unsupported_response = self.client.post(
            self.submit_url,
            self.submit_payload(
                reference='TX-UNSUPPORTED-001',
                transaction_type='CASH_OUT',
            ),
        )
        self.assertEqual(unsupported_response.status_code, 302)
        unsupported = Transaction.objects.get(reference='TX-UNSUPPORTED-001')
        self.assertEqual(
            unsupported.processing_status,
            Transaction.ProcessingStatus.UNSUPPORTED,
        )
        self.assertFalse(unsupported.predictions.exists())

    def test_submission_requires_authentication_post_and_csrf(self):
        unauthenticated = Client()
        response = unauthenticated.post(
            self.submit_url,
            self.submit_payload(reference='TX-NO-AUTH'),
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse('fraud_monitor:login'), response.url)
        self.assertFalse(Transaction.objects.filter(reference='TX-NO-AUTH').exists())

        get_response = self.client.get(self.submit_url)
        self.assertEqual(get_response.status_code, 405)

        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.user)
        csrf_client.get(reverse('fraud_monitor:transactions'))
        csrf_response = csrf_client.post(
            self.submit_url,
            self.submit_payload(reference='TX-NO-CSRF'),
        )
        self.assertEqual(csrf_response.status_code, 403)
        self.assertFalse(Transaction.objects.filter(reference='TX-NO-CSRF').exists())

    @patch('fraud_monitor.services.transaction_processing_service.predict_transaction')
    def test_low_risk_prediction_is_saved_without_creating_anomaly(self, prediction_mock):
        prediction_mock.return_value = {
            'predicted_class': 0,
            'fraud_probability': 0.075000,
            'prediction_label': 'not_fraud',
            'model_type': 'DecisionTreeClassifier',
            'model_identifier': 'transfer_tree_v3',
        }

        response = self.client.post(
            self.submit_url,
            self.submit_payload(reference='TX-LOW-RISK'),
        )

        self.assertEqual(response.status_code, 302)
        record = Transaction.objects.get(reference='TX-LOW-RISK')
        prediction = Prediction.objects.get(transaction=record)
        self.assertEqual(prediction.prediction_label, 'not_fraud')
        anomalies_response = self.client.get(reverse('fraud_monitor:anomalies'))
        self.assertNotContains(anomalies_response, 'TX-LOW-RISK')

    @patch(
        'fraud_monitor.services.transaction_processing_service.predict_transaction',
        side_effect=PredictionError('model unavailable'),
    )
    def test_prediction_failure_saves_transaction_without_prediction(self, prediction_mock):
        response = self.client.post(
            self.submit_url,
            self.submit_payload(reference='TX-PREDICTION-FAILED'),
        )

        self.assertEqual(response.status_code, 302)
        record = Transaction.objects.get(reference='TX-PREDICTION-FAILED')
        self.assertEqual(record.processing_status, Transaction.ProcessingStatus.FAILED)
        self.assertFalse(record.predictions.exists())


class AuthenticationWorkflowTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='auth-user',
            email='auth@example.com',
            password='Secure-test-password-2026',
        )
        self.login_url = reverse('fraud_monitor:login')
        self.overview_url = reverse('fraud_monitor:overview')

    def test_login_accepts_username_or_unique_email_with_hashed_password(self):
        for identifier in ('auth-user', 'AUTH@example.com'):
            with self.subTest(identifier=identifier):
                client = Client()
                response = client.post(self.login_url, {
                    'username': identifier,
                    'password': 'Secure-test-password-2026',
                })

                self.assertRedirects(response, self.overview_url)
                self.assertTrue(client.session.get('_auth_user_id'))
        self.user.refresh_from_db()
        self.assertNotEqual(self.user.password, 'Secure-test-password-2026')
        self.assertTrue(self.user.check_password('Secure-test-password-2026'))

    def test_invalid_credentials_do_not_authenticate_and_show_error(self):
        response = self.client.post(self.login_url, {
            'username': self.user.username,
            'password': 'incorrect-password',
        })

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context['user'].is_authenticated)
        self.assertContains(response, 'Please enter a correct username and password')

    def test_duplicate_email_addresses_are_not_used_for_email_login(self):
        get_user_model().objects.create_user(
            username='auth-user-two',
            email='auth@example.com',
            password='Another-secure-password-2026',
        )

        response = self.client.post(self.login_url, {
            'username': 'auth@example.com',
            'password': 'Secure-test-password-2026',
        })

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context['user'].is_authenticated)
        self.assertContains(response, 'Please enter a correct username and password')

    def test_login_redirects_to_safe_next_url_and_blocks_external_redirect(self):
        safe_target = reverse('fraud_monitor:transactions')
        safe_response = self.client.post(
            f'{self.login_url}?next={safe_target}',
            {'username': self.user.username, 'password': 'Secure-test-password-2026'},
        )
        self.assertRedirects(safe_response, safe_target)

        self.client.logout()
        unsafe_response = self.client.post(
            f'{self.login_url}?next=https://attacker.example/',
            {'username': self.user.username, 'password': 'Secure-test-password-2026'},
        )
        self.assertRedirects(unsafe_response, self.overview_url)

    def test_authenticated_user_visiting_login_is_redirected(self):
        self.client.force_login(self.user)

        response = self.client.get(self.login_url)

        self.assertRedirects(response, self.overview_url)

    def test_all_application_data_pages_require_authentication(self):
        transaction_record = Transaction.objects.create(
            reference='TX-AUTH-PROTECTED',
            transaction_type=Transaction.TransactionType.TRANSFER,
            amount=Decimal('100.00'),
            old_bal_initiator=Decimal('500.00'),
            new_bal_initiator=Decimal('400.00'),
            old_bal_recipient=Decimal('0.00'),
            new_bal_recipient=Decimal('100.00'),
            transaction_timestamp=timezone.now(),
        )
        urls = [
            self.overview_url,
            reverse('fraud_monitor:transactions'),
            reverse('fraud_monitor:transaction_detail', args=[transaction_record.pk]),
            reverse('fraud_monitor:anomalies'),
            reverse('fraud_monitor:analytics'),
            reverse('fraud_monitor:settings'),
        ]

        for url in urls:
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 302)
                self.assertIn(self.login_url, response.url)

    def test_logout_requires_post_and_clears_session(self):
        self.client.force_login(self.user)
        logout_url = reverse('fraud_monitor:logout')

        get_response = self.client.get(logout_url)
        self.assertEqual(get_response.status_code, 405)

        response = self.client.post(logout_url, follow=True)

        self.assertRedirects(response, self.login_url, status_code=302, target_status_code=200)
        self.assertFalse(response.context['user'].is_authenticated)
        self.assertContains(response, 'Signed out successfully.')
        self.assertEqual(self.client.get(self.overview_url).status_code, 302)

    def test_login_and_logout_enforce_csrf(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.get(self.login_url)
        login_response = csrf_client.post(self.login_url, {
            'username': self.user.username,
            'password': 'Secure-test-password-2026',
        })
        self.assertEqual(login_response.status_code, 403)

        csrf_client.force_login(self.user)
        csrf_client.get(self.overview_url)
        logout_response = csrf_client.post(reverse('fraud_monitor:logout'))
        self.assertEqual(logout_response.status_code, 403)
        self.assertTrue(csrf_client.session.get('_auth_user_id'))

    def test_session_security_settings_are_configured(self):
        from django.conf import settings

        self.assertTrue(settings.SESSION_COOKIE_HTTPONLY)
        self.assertEqual(settings.SESSION_COOKIE_SAMESITE, 'Lax')
        self.assertTrue(settings.SESSION_EXPIRE_AT_BROWSER_CLOSE)
        self.assertEqual(settings.SESSION_COOKIE_AGE, 8 * 60 * 60)
        self.assertEqual(settings.LOGIN_URL, 'fraud_monitor:login')
        self.assertIsInstance(settings.SESSION_COOKIE_SECURE, bool)
        self.assertIsInstance(settings.CSRF_COOKIE_SECURE, bool)
        self.assertTrue(settings.CSRF_COOKIE_HTTPONLY)
