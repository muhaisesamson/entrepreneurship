from datetime import datetime, time, timedelta
from decimal import Decimal

from django.core.paginator import Paginator
from django.contrib import messages
from django.contrib.auth import login as auth_login, logout as auth_logout
from django.contrib.auth import update_session_auth_hash
from django.contrib.auth.decorators import login_required, permission_required
from django.contrib.auth.forms import PasswordChangeForm
from django.db import transaction as db_transaction
from django.db.models import Case, Count, OuterRef, Prefetch, Q, Subquery, Sum, Value, When
from django.http import HttpResponseBadRequest
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme
from django.db.models.functions import TruncDate
from django.views.decorators.http import require_POST, require_http_methods

from fraud_monitor.forms import (
    AnomalyFilterForm,
    AnalyticsFilterForm,
    EmailOrUsernameAuthenticationForm,
    NotificationPreferencesForm,
    TransactionFilterForm,
    TransactionSubmissionForm,
    UserProfileForm,
    UserPreferencesForm,
)
from fraud_monitor.models import AnomalyReview, Prediction, Transaction, UserSettings
from fraud_monitor.services.transaction_processing_exceptions import (
    DuplicateProcessedTransactionError,
    InvalidTransactionProcessingDataError,
)
from fraud_monitor.services.transaction_processing_service import process_transaction


@require_http_methods(['GET', 'POST'])
def login_view(request):
    if request.user.is_authenticated:
        return redirect('fraud_monitor:overview')

    next_url = request.POST.get('next') or request.GET.get('next', '')
    form = EmailOrUsernameAuthenticationForm(
        request=request,
        data=request.POST if request.method == 'POST' else None,
    )
    if request.method == 'POST' and form.is_valid():
        auth_login(request, form.get_user())
        messages.success(request, 'Signed in successfully.')
        if next_url and url_has_allowed_host_and_scheme(
            next_url,
            allowed_hosts={request.get_host()},
            require_https=request.is_secure(),
        ):
            return redirect(next_url)
        return redirect('fraud_monitor:overview')

    return render(request, 'registration/login.html', {
        'form': form,
        'next': next_url,
    })


@require_POST
def logout_view(request):
    auth_logout(request)
    messages.success(request, 'Signed out successfully.')
    return redirect('fraud_monitor:login')


def _format_ugx(amount):
    if amount is None:
        amount = Decimal('0')
    if not isinstance(amount, Decimal):
        amount = Decimal(str(amount))
    return f"UGX {amount:,.0f}"


def _overview_status(transaction):
    if transaction.prediction_history:
        return 'Completed'
    status_map = {
        Transaction.ProcessingStatus.PENDING: 'Pending',
        Transaction.ProcessingStatus.PROCESSING: 'Pending',
        Transaction.ProcessingStatus.COMPLETED: 'Completed',
        Transaction.ProcessingStatus.FAILED: 'Failed',
        Transaction.ProcessingStatus.UNSUPPORTED: 'Failed',
    }
    return status_map.get(transaction.processing_status, 'Pending')


def _transaction_status(transaction):
    status_map = {
        Transaction.ProcessingStatus.PENDING: 'Pending',
        Transaction.ProcessingStatus.PROCESSING: 'Processing',
        Transaction.ProcessingStatus.COMPLETED: 'Completed',
        Transaction.ProcessingStatus.FAILED: 'Failed',
        Transaction.ProcessingStatus.UNSUPPORTED: 'Unsupported',
    }
    return status_map.get(transaction.processing_status, transaction.get_processing_status_display())


@login_required
def overview_view(request):
    total_transactions = Transaction.objects.count()
    aggregate = Transaction.objects.aggregate(total_value=Sum('amount'))
    flagged_transactions = Transaction.objects.filter(
        predictions__prediction_label='fraud',
        predictions__status=Prediction.PredictionStatus.COMPLETED,
    ).distinct().count()
    fraud_aggregate = Transaction.objects.filter(
        predictions__prediction_label='fraud',
        predictions__status=Prediction.PredictionStatus.COMPLETED,
    ).aggregate(fraud_value=Sum('amount'))

    confirmed_transactions = Transaction.objects.filter(
        anomaly_review__status='CONFIRMED_FRAUD'
    ).count()
    awaiting_review = Transaction.objects.filter(
        anomaly_review__status='AWAITING_REVIEW'
    ).count()

    today = timezone.localdate()
    today_transactions = Transaction.objects.filter(
        transaction_timestamp__date=today
    )
    deposits_today = today_transactions.filter(
        transaction_type=Transaction.TransactionType.CASH_IN
    ).aggregate(total=Sum('amount'))['total']
    withdrawals_today = today_transactions.filter(
        transaction_type=Transaction.TransactionType.CASH_OUT
    ).aggregate(total=Sum('amount'))['total']

    recent_records = Transaction.objects.select_related(
        'anomaly_review'
    ).prefetch_related(Prefetch(
        'predictions',
        queryset=Prediction.objects.filter(
            status=Prediction.PredictionStatus.COMPLETED
        ).order_by('-predicted_at'),
        to_attr='prediction_history',
    )).order_by('-transaction_timestamp', '-created_at')[:5]

    recent_transactions = [{
        'ref': record.reference,
        'type': record.get_transaction_type_display(),
        'amount_text': _format_ugx(record.amount),
        'when': timezone.localtime(record.transaction_timestamp).strftime('%d %b %Y, %H:%M') if timezone.is_aware(record.transaction_timestamp) else record.transaction_timestamp.strftime('%d %b %Y, %H:%M'),
        'status': _overview_status(record),
    } for record in recent_records]

    stats = {
        'total_transactions': total_transactions,
        'flagged_transactions': flagged_transactions,
        'confirmed_transactions': confirmed_transactions,
        'awaiting_review': awaiting_review,
        'total_value': _format_ugx(aggregate['total_value']),
        'fraud_value': _format_ugx(fraud_aggregate['fraud_value']),
        'deposits_today': _format_ugx(deposits_today),
        'withdrawals_today': _format_ugx(withdrawals_today),
    }

    return render(request, 'fraud_monitor/overview.html', {
        'recent_transactions': recent_transactions,
        'stats': stats,
    })


@login_required
def transactions_view(request):
    filters = TransactionFilterForm(request.GET or None)
    submission_form = TransactionSubmissionForm()
    transactions = Transaction.objects.all()
    if filters.is_valid():
        cleaned_data = filters.cleaned_data
        reference = cleaned_data.get('reference')
        transaction_type = cleaned_data.get('type')
        status = cleaned_data.get('status')
        date_from = cleaned_data.get('date_from')
        date_to = cleaned_data.get('date_to')
        if reference:
            transactions = transactions.filter(reference__icontains=reference)
        if transaction_type:
            transactions = transactions.filter(transaction_type=transaction_type)
        if status:
            transactions = transactions.filter(processing_status=status)
        if date_from:
            transactions = transactions.filter(transaction_timestamp__date__gte=date_from)
        if date_to:
            transactions = transactions.filter(transaction_timestamp__date__lte=date_to)

    paginator = Paginator(transactions, 10)
    page_obj = paginator.get_page(request.GET.get('page'))
    rows = [{
        'ref': record.reference,
        'type': record.get_transaction_type_display(),
        'amount_text': _format_ugx(record.amount),
        'when': timezone.localtime(record.transaction_timestamp).strftime('%d %b %Y, %H:%M') if timezone.is_aware(record.transaction_timestamp) else record.transaction_timestamp.strftime('%d %b %Y, %H:%M'),
        'status': _transaction_status(record),
        'detail_url': reverse('fraud_monitor:transaction_detail', args=[record.pk]),
    } for record in page_obj.object_list]
    count_text = f'{paginator.count} transaction' if paginator.count == 1 else f'{paginator.count} transactions'
    page_links = []
    for page_number in paginator.get_elided_page_range(page_obj.number):
        if isinstance(page_number, int):
            query_params = request.GET.copy()
            query_params['page'] = page_number
            page_links.append({
                'number': page_number,
                'url': f'?{query_params.urlencode()}',
                'current': page_number == page_obj.number,
            })
        else:
            page_links.append({'ellipsis': True})

    navigation_urls = {}
    for key, page_number in (
        ('previous', page_obj.previous_page_number() if page_obj.has_previous() else None),
        ('next', page_obj.next_page_number() if page_obj.has_next() else None),
    ):
        if page_number is not None:
            query_params = request.GET.copy()
            query_params['page'] = page_number
            navigation_urls[key] = f'?{query_params.urlencode()}'
    return render(request, 'fraud_monitor/transactions.html', {
        'transactions': rows,
        'count_text': count_text,
        'filter_form': filters,
        'page_obj': page_obj,
        'page_links': page_links,
        'navigation_urls': navigation_urls,
        'submission_form': submission_form,
    })


@login_required
@require_POST
def submit_transaction_view(request):
    submission_form = TransactionSubmissionForm(request.POST)
    if not submission_form.is_valid():
        messages.error(request, 'Transaction submission contains invalid data.')
        return redirect('fraud_monitor:transactions')

    cleaned_data = submission_form.cleaned_data
    transaction_data = {
        'reference': cleaned_data['reference'],
        'transaction_type': cleaned_data['transaction_type'],
        'amount': cleaned_data['amount'],
        'oldBalInitiator': cleaned_data['old_bal_initiator'],
        'newBalInitiator': cleaned_data['new_bal_initiator'],
        'oldBalRecipient': cleaned_data['old_bal_recipient'],
        'newBalRecipient': cleaned_data['new_bal_recipient'],
    }
    if cleaned_data['transaction_timestamp']:
        transaction_data['transaction_timestamp'] = cleaned_data['transaction_timestamp']

    try:
        result = process_transaction(transaction_data)
    except (DuplicateProcessedTransactionError, InvalidTransactionProcessingDataError) as exc:
        messages.error(request, str(exc))
        return redirect('fraud_monitor:transactions')

    if result['status'] == 'completed':
        messages.success(request, result['message'])
    elif result['status'] == 'unsupported':
        messages.warning(request, result['message'])
    else:
        messages.warning(request, result['message'])
    return redirect('fraud_monitor:transactions')


@login_required
def transaction_detail_view(request, pk):
    transaction = get_object_or_404(
        Transaction.objects.prefetch_related('predictions'),
        pk=pk,
    )
    return render(request, 'fraud_monitor/transaction_detail.html', {
        'transaction': transaction,
        'transaction_status': _transaction_status(transaction),
        'predictions': transaction.predictions.all(),
    })


def _fraud_anomaly_queryset():
    latest_completed_prediction = Prediction.objects.filter(
        transaction_id=OuterRef('pk'),
        status=Prediction.PredictionStatus.COMPLETED,
    ).order_by('-predicted_at', '-pk')
    return Transaction.objects.annotate(
        latest_prediction_label=Subquery(
            latest_completed_prediction.values('prediction_label')[:1]
        ),
        latest_fraud_probability=Subquery(
            latest_completed_prediction.values('fraud_probability')[:1]
        ),
    ).filter(
        latest_prediction_label='fraud',
    ).select_related('anomaly_review')


@login_required
def anomalies_view(request):
    filters = AnomalyFilterForm(request.GET or None)
    anomalies = _fraud_anomaly_queryset()
    if filters.is_valid():
        cleaned_data = filters.cleaned_data
        reference = cleaned_data.get('reference')
        probability_min = cleaned_data.get('probability_min')
        probability_max = cleaned_data.get('probability_max')
        status = cleaned_data.get('status')
        date_from = cleaned_data.get('date_from')
        date_to = cleaned_data.get('date_to')
        if reference:
            anomalies = anomalies.filter(reference__icontains=reference)
        if probability_min is not None:
            anomalies = anomalies.filter(latest_fraud_probability__gte=probability_min)
        if probability_max is not None:
            anomalies = anomalies.filter(latest_fraud_probability__lte=probability_max)
        if status == AnomalyReview.ReviewStatus.AWAITING_REVIEW:
            anomalies = anomalies.filter(
                Q(anomaly_review__isnull=True)
                | Q(anomaly_review__status=AnomalyReview.ReviewStatus.AWAITING_REVIEW)
            )
        elif status:
            anomalies = anomalies.filter(anomaly_review__status=status)
        if date_from:
            anomalies = anomalies.filter(transaction_timestamp__date__gte=date_from)
        if date_to:
            anomalies = anomalies.filter(transaction_timestamp__date__lte=date_to)

        if cleaned_data.get('sort') == 'probability':
            anomalies = anomalies.order_by(
                '-latest_fraud_probability',
                '-transaction_timestamp',
                '-pk',
            )
        else:
            anomalies = anomalies.order_by('-transaction_timestamp', '-pk')
    else:
        anomalies = anomalies.order_by('-transaction_timestamp', '-pk')

    paginator = Paginator(anomalies, 25)
    page_obj = paginator.get_page(request.GET.get('page'))
    anomaly_records = list(page_obj.object_list)
    selected_id = request.GET.get('selected')
    selected = next(
        (item for item in anomaly_records if str(item.pk) == selected_id),
        anomaly_records[0] if anomaly_records else None,
    )
    selected_review = getattr(selected, 'anomaly_review', None) if selected else None
    rows = [{
        'record': item,
        'probability_percent': item.latest_fraud_probability * Decimal('100'),
        'review_status': (
            item.anomaly_review.get_status_display()
            if hasattr(item, 'anomaly_review')
            else AnomalyReview.ReviewStatus.AWAITING_REVIEW.label
        ),
        'detail_url': _anomaly_detail_url(request, item.pk),
    } for item in anomaly_records]
    page_links = []
    for page_number in paginator.get_elided_page_range(page_obj.number):
        if isinstance(page_number, int):
            query_params = request.GET.copy()
            query_params.pop('selected', None)
            query_params['page'] = page_number
            page_links.append({
                'number': page_number,
                'url': f'?{query_params.urlencode()}',
                'current': page_number == page_obj.number,
            })
        else:
            page_links.append({'ellipsis': True})
    navigation_urls = {}
    for key, page_number in (
        ('previous', page_obj.previous_page_number() if page_obj.has_previous() else None),
        ('next', page_obj.next_page_number() if page_obj.has_next() else None),
    ):
        if page_number is not None:
            query_params = request.GET.copy()
            query_params.pop('selected', None)
            query_params['page'] = page_number
            navigation_urls[key] = f'?{query_params.urlencode()}'
    return render(request, 'fraud_monitor/anomalies.html', {
        'filter_form': filters,
        'anomalies': rows,
        'selected': selected,
        'selected_probability_percent': (
            selected.latest_fraud_probability * Decimal('100')
            if selected else None
        ),
        'selected_review': selected_review,
        'can_review': request.user.has_perm('fraud_monitor.change_anomalyreview'),
        'page_obj': page_obj,
        'page_links': page_links,
        'navigation_urls': navigation_urls,
    })


def _anomaly_detail_url(request, transaction_id):
    query_params = request.GET.copy()
    query_params['selected'] = transaction_id
    return f'?{query_params.urlencode()}'


@login_required(login_url='fraud_monitor:login')
@permission_required(
    'fraud_monitor.change_anomalyreview',
    login_url='fraud_monitor:login',
    raise_exception=True,
)
@require_POST
def review_anomaly_view(request, transaction_id):
    target_status = request.POST.get('status')
    allowed_transitions = {
        AnomalyReview.ReviewStatus.AWAITING_REVIEW: {
            AnomalyReview.ReviewStatus.UNDER_INVESTIGATION,
            AnomalyReview.ReviewStatus.CONFIRMED_FRAUD,
            AnomalyReview.ReviewStatus.REVIEWED_NOT_FRAUD,
        },
        AnomalyReview.ReviewStatus.UNDER_INVESTIGATION: {
            AnomalyReview.ReviewStatus.CONFIRMED_FRAUD,
            AnomalyReview.ReviewStatus.REVIEWED_NOT_FRAUD,
        },
        AnomalyReview.ReviewStatus.CONFIRMED_FRAUD: set(),
        AnomalyReview.ReviewStatus.REVIEWED_NOT_FRAUD: set(),
    }

    with db_transaction.atomic():
        anomaly = get_object_or_404(
            _fraud_anomaly_queryset().select_for_update(),
            pk=transaction_id,
        )
        existing_review = getattr(anomaly, 'anomaly_review', None)
        current_status = (
            existing_review.status
            if existing_review
            else AnomalyReview.ReviewStatus.AWAITING_REVIEW
        )
        if target_status not in allowed_transitions.get(current_status, set()):
            return HttpResponseBadRequest('Invalid anomaly review status transition.')
        review, _ = AnomalyReview.objects.select_for_update().get_or_create(
            transaction=anomaly,
        )
        review.status = target_status
        review.reviewed_by = request.user
        review.reviewed_at = timezone.now()
        review.save(update_fields=['status', 'reviewed_by', 'reviewed_at', 'updated_at'])

    messages.success(request, 'Anomaly review status updated.')
    return redirect(
        f'{reverse("fraud_monitor:anomalies")}?selected={transaction_id}'
    )


@login_required
def analytics_view(request):
    filters = AnalyticsFilterForm(request.GET or {'period': '7d'})
    if filters.is_valid():
        cleaned_data = filters.cleaned_data
        period = cleaned_data['period']
    else:
        cleaned_data = {}
        period = '7d'

    local_today = timezone.localdate()
    if period == 'custom':
        date_from = cleaned_data['date_from']
        date_to = cleaned_data['date_to']
    else:
        days = {'7d': 7, '30d': 30, '90d': 90}[period]
        date_to = local_today
        date_from = date_to - timedelta(days=days - 1)

    current_timezone = timezone.get_current_timezone()
    start_at = timezone.make_aware(
        datetime.combine(date_from, time.min),
        current_timezone,
    )
    end_before = timezone.make_aware(
        datetime.combine(date_to + timedelta(days=1), time.min),
        current_timezone,
    )
    transactions = Transaction.objects.filter(
        transaction_timestamp__gte=start_at,
        transaction_timestamp__lt=end_before,
    )

    totals = transactions.aggregate(
        transaction_count=Count('pk'),
        transaction_value=Sum('amount'),
    )
    type_rows = transactions.values('transaction_type').annotate(
        count=Count('pk'),
        value=Sum('amount'),
    )
    type_data = {
        row['transaction_type']: row
        for row in type_rows
    }
    transaction_types = [{
        'label': label,
        'count': type_data.get(value, {}).get('count', 0),
        'value': type_data.get(value, {}).get('value') or Decimal('0.00'),
    } for value, label in Transaction.TransactionType.choices]

    latest_completed_prediction = Prediction.objects.filter(
        transaction_id=OuterRef('pk'),
        status=Prediction.PredictionStatus.COMPLETED,
    ).order_by('-predicted_at', '-pk')
    predicted_transactions = transactions.annotate(
        latest_prediction_label=Subquery(
            latest_completed_prediction.values('prediction_label')[:1]
        ),
        latest_fraud_probability=Subquery(
            latest_completed_prediction.values('fraud_probability')[:1]
        ),
    ).filter(latest_prediction_label__isnull=False)
    prediction_rows = predicted_transactions.values(
        'latest_prediction_label'
    ).annotate(count=Count('pk'))
    prediction_counts = {
        row['latest_prediction_label']: row['count']
        for row in prediction_rows
    }
    flagged_count = prediction_counts.get('fraud', 0)
    confirmed_count = transactions.filter(
        anomaly_review__status=AnomalyReview.ReviewStatus.CONFIRMED_FRAUD
    ).count()

    probability_buckets = predicted_transactions.annotate(
        probability_bucket=Case(
            When(latest_fraud_probability__lt=Decimal('0.20'), then=Value('0-20%')),
            When(latest_fraud_probability__lt=Decimal('0.40'), then=Value('20-40%')),
            When(latest_fraud_probability__lt=Decimal('0.60'), then=Value('40-60%')),
            When(latest_fraud_probability__lt=Decimal('0.80'), then=Value('60-80%')),
            default=Value('80-100%'),
        )
    ).values('probability_bucket').annotate(count=Count('pk'))
    probability_counts = {
        row['probability_bucket']: row['count']
        for row in probability_buckets
    }
    probability_distribution = [{
        'label': label,
        'count': probability_counts.get(label, 0),
    } for label in ('0-20%', '20-40%', '40-60%', '60-80%', '80-100%')]

    local_timezone = timezone.get_current_timezone()
    transaction_trend_rows = transactions.annotate(
        day=TruncDate('transaction_timestamp', tzinfo=local_timezone)
    ).values('day').annotate(count=Count('pk'), value=Sum('amount'))
    transaction_trend = {
        row['day']: row
        for row in transaction_trend_rows
    }
    fraud_trend_rows = predicted_transactions.filter(
        latest_prediction_label='fraud'
    ).annotate(
        day=TruncDate('transaction_timestamp', tzinfo=local_timezone)
    ).values('day').annotate(count=Count('pk'))
    fraud_trend = {row['day']: row['count'] for row in fraud_trend_rows}

    dates = []
    current_date = date_from
    while current_date <= date_to:
        dates.append(current_date)
        current_date += timedelta(days=1)

    label_interval = max(1, (len(dates) + 7) // 8)

    def chart_points(values):
        maximum = max((value or 0 for value in values), default=0)
        points = []
        for index, (date, value) in enumerate(zip(dates, values)):
            points.append({
                'label': date.strftime('%d %b'),
                'value': value or 0,
                'height': max(2, round((value or 0) * 100 / maximum)) if maximum else 2,
                'show_label': index % label_interval == 0 or index == len(dates) - 1,
            })
        return points

    transaction_counts_by_day = [
        transaction_trend.get(date, {}).get('count', 0)
        for date in dates
    ]
    transaction_values_by_day = [
        transaction_trend.get(date, {}).get('value') or Decimal('0.00')
        for date in dates
    ]
    fraud_counts_by_day = [fraud_trend.get(date, 0) for date in dates]
    for row in transaction_types:
        row['count_height'] = row['count']
        row['value_height'] = row['value']

    max_type_count = max((row['count'] for row in transaction_types), default=0)
    max_type_value = max((row['value'] for row in transaction_types), default=Decimal('0'))
    for row in transaction_types:
        row['count_height'] = max(2, round(row['count'] * 100 / max_type_count)) if max_type_count else 2
        row['value_height'] = max(2, round(row['value'] * 100 / max_type_value)) if max_type_value else 2

    for row in probability_distribution:
        row['height'] = max(2, round(row['count'] * 100 / max(
            (bucket['count'] for bucket in probability_distribution),
            default=0,
        ))) if any(bucket['count'] for bucket in probability_distribution) else 2

    return render(request, 'fraud_monitor/analytics.html', {
        'filter_form': filters,
        'period': period,
        'date_from': date_from,
        'date_to': date_to,
        'totals': {
            'transaction_count': totals['transaction_count'],
            'transaction_value': totals['transaction_value'] or Decimal('0.00'),
            'flagged_count': flagged_count,
            'confirmed_count': confirmed_count,
            'predicted_fraud_count': prediction_counts.get('fraud', 0),
            'predicted_legitimate_count': prediction_counts.get('not_fraud', 0),
        },
        'transaction_types': transaction_types,
        'probability_distribution': probability_distribution,
        'transaction_trend': chart_points(transaction_counts_by_day),
        'transaction_value_trend': chart_points(transaction_values_by_day),
        'fraud_trend': chart_points(fraud_counts_by_day),
        'has_transactions': totals['transaction_count'] > 0,
        'has_predictions': predicted_transactions.exists(),
    })


@login_required(login_url='fraud_monitor:login')
def settings_view(request):
    if request.method == 'POST' and request.POST.get('section') not in {
        'profile',
        'preferences',
        'notifications',
        'password',
    }:
        return HttpResponseBadRequest('Unknown settings section.')

    settings_record, _ = UserSettings.objects.get_or_create(user=request.user)
    profile_form = UserProfileForm(instance=request.user)
    preferences_form = UserPreferencesForm(
        instance=settings_record,
        prefix='preferences',
    )
    notifications_form = NotificationPreferencesForm(
        instance=settings_record,
        prefix='notifications',
    )
    password_form = PasswordChangeForm(user=request.user)
    if request.method == 'POST':
        section = request.POST.get('section')
        if section == 'profile':
            profile_form = UserProfileForm(request.POST, instance=request.user)
            if profile_form.is_valid():
                profile_form.save()
                messages.success(request, 'Profile saved.')
                return redirect('fraud_monitor:settings')
        elif section == 'preferences':
            preferences_form = UserPreferencesForm(
                request.POST,
                instance=settings_record,
                prefix='preferences',
            )
            if preferences_form.is_valid():
                preferences_form.save()
                messages.success(request, 'Preferences saved.')
                return redirect('fraud_monitor:settings')
        elif section == 'notifications':
            notifications_form = NotificationPreferencesForm(
                request.POST,
                instance=settings_record,
                prefix='notifications',
            )
            if notifications_form.is_valid():
                notifications_form.save()
                messages.success(request, 'Notification preferences saved.')
                return redirect('fraud_monitor:settings')
        elif section == 'password':
            password_form = PasswordChangeForm(request.user, request.POST)
            if password_form.is_valid():
                user = password_form.save()
                update_session_auth_hash(request, user)
                messages.success(request, 'Password updated.')
                return redirect('fraud_monitor:settings')

    return render(request, 'fraud_monitor/settings.html', {
        'profile_form': profile_form,
        'preferences_form': preferences_form,
        'notifications_form': notifications_form,
        'password_form': password_form,
    })
