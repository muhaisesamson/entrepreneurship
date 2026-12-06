from decimal import Decimal

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models


NON_NEGATIVE_DECIMAL = MinValueValidator(Decimal('0.00'))


class Transaction(models.Model):
    class TransactionType(models.TextChoices):
        TRANSFER = 'TRANSFER', 'Transfer'
        CASH_IN = 'CASH_IN', 'Cash in'
        CASH_OUT = 'CASH_OUT', 'Cash out'
        DEBIT = 'DEBIT', 'Debit'
        PAYMENT = 'PAYMENT', 'Payment'

    class ProcessingStatus(models.TextChoices):
        PENDING = 'PENDING', 'Pending prediction'
        PROCESSING = 'PROCESSING', 'Processing prediction'
        COMPLETED = 'COMPLETED', 'Prediction completed'
        FAILED = 'FAILED', 'Prediction failed'
        UNSUPPORTED = 'UNSUPPORTED', 'Unsupported by model'

    reference = models.CharField(max_length=64, unique=True)
    transaction_type = models.CharField(
        max_length=16,
        choices=TransactionType.choices,
        db_index=True,
    )
    amount = models.DecimalField(
        max_digits=20,
        decimal_places=2,
        validators=[NON_NEGATIVE_DECIMAL],
    )
    old_bal_initiator = models.DecimalField(
        max_digits=20,
        decimal_places=2,
        validators=[NON_NEGATIVE_DECIMAL],
    )
    new_bal_initiator = models.DecimalField(
        max_digits=20,
        decimal_places=2,
        validators=[NON_NEGATIVE_DECIMAL],
    )
    old_bal_recipient = models.DecimalField(
        max_digits=20,
        decimal_places=2,
        validators=[NON_NEGATIVE_DECIMAL],
    )
    new_bal_recipient = models.DecimalField(
        max_digits=20,
        decimal_places=2,
        validators=[NON_NEGATIVE_DECIMAL],
    )
    transaction_timestamp = models.DateTimeField(db_index=True)
    processing_status = models.CharField(
        max_length=16,
        choices=ProcessingStatus.choices,
        default=ProcessingStatus.PENDING,
        db_index=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=['transaction_type', 'transaction_timestamp'], name='txn_type_time_idx'),
            models.Index(fields=['processing_status', 'transaction_timestamp'], name='txn_status_time_idx'),
        ]
        ordering = ['-transaction_timestamp', '-created_at']

    def __str__(self):
        return self.reference


class Prediction(models.Model):
    class PredictionStatus(models.TextChoices):
        PENDING = 'PENDING', 'Pending'
        COMPLETED = 'COMPLETED', 'Completed'
        FAILED = 'FAILED', 'Failed'

    transaction = models.ForeignKey(
        Transaction,
        on_delete=models.CASCADE,
        related_name='predictions',
    )
    predicted_class = models.IntegerField()
    fraud_probability = models.DecimalField(
        max_digits=7,
        decimal_places=6,
        validators=[
            MinValueValidator(Decimal('0.000000')),
            MaxValueValidator(Decimal('1.000000')),
        ],
    )
    prediction_label = models.CharField(
        max_length=16,
        choices=(('fraud', 'Fraud'), ('not_fraud', 'Not fraud')),
    )
    model_type = models.CharField(max_length=128)
    model_identifier = models.CharField(max_length=128, blank=True, default='transfer_tree_v3')
    predicted_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(
        max_length=16,
        choices=PredictionStatus.choices,
        default=PredictionStatus.COMPLETED,
        db_index=True,
    )

    class Meta:
        indexes = [
            models.Index(fields=['status', 'predicted_at'], name='prediction_status_time_idx'),
            models.Index(fields=['fraud_probability'], name='prediction_probability_idx'),
        ]
        ordering = ['-predicted_at']

    def __str__(self):
        return f'{self.transaction.reference}: {self.prediction_label}'


class AnomalyReview(models.Model):
    class ReviewStatus(models.TextChoices):
        AWAITING_REVIEW = 'AWAITING_REVIEW', 'Awaiting review'
        UNDER_INVESTIGATION = 'UNDER_INVESTIGATION', 'Under investigation'
        CONFIRMED_FRAUD = 'CONFIRMED_FRAUD', 'Confirmed fraud'
        REVIEWED_NOT_FRAUD = 'REVIEWED_NOT_FRAUD', 'Reviewed - not fraudulent'

    transaction = models.OneToOneField(
        Transaction,
        on_delete=models.CASCADE,
        related_name='anomaly_review',
    )
    status = models.CharField(
        max_length=24,
        choices=ReviewStatus.choices,
        default=ReviewStatus.AWAITING_REVIEW,
        db_index=True,
    )
    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='fraud_reviews',
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=['status', 'updated_at'], name='review_status_time_idx'),
        ]

    def __str__(self):
        return f'{self.transaction.reference}: {self.get_status_display()}'


class UserSettings(models.Model):
    class DisplayTimezone(models.TextChoices):
        KAMPALA = 'Africa/Kampala', 'Africa/Kampala (EAT, UTC+3)'
        NAIROBI = 'Africa/Nairobi', 'Africa/Nairobi (EAT, UTC+3)'
        DAR_ES_SALAAM = 'Africa/Dar_es_Salaam', 'Africa/Dar es Salaam (EAT, UTC+3)'
        UTC = 'UTC', 'UTC'

    class DisplayCurrency(models.TextChoices):
        UGX = 'UGX', 'UGX, Ugandan shilling'
        KES = 'KES', 'KES, Kenyan shilling'
        TZS = 'TZS', 'TZS, Tanzanian shilling'
        USD = 'USD', 'USD, US dollar'

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='preferences',
    )
    timezone = models.CharField(
        max_length=64,
        choices=DisplayTimezone.choices,
        default=DisplayTimezone.KAMPALA,
    )
    currency = models.CharField(
        max_length=3,
        choices=DisplayCurrency.choices,
        default=DisplayCurrency.UGX,
    )
    high_severity_notifications = models.BooleanField(default=True)
    daily_summary_notifications = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f'Settings for {self.user}'
