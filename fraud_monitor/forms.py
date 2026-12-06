from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.forms import AuthenticationForm

from .models import AnomalyReview, Transaction, UserSettings


class EmailOrUsernameAuthenticationForm(AuthenticationForm):
    username = forms.CharField(
        label='Email address or username',
        widget=forms.TextInput(attrs={
            'autofocus': True,
            'autocomplete': 'username',
        }),
    )

    def clean(self):
        identifier = self.cleaned_data.get('username')
        user_model = get_user_model()
        if identifier and '@' in identifier and any(
            field.name == 'email' for field in user_model._meta.get_fields()
        ):
            matches = list(
                user_model._default_manager.filter(
                    email__iexact=identifier,
                ).values_list(user_model.USERNAME_FIELD, flat=True)[:2]
            )
            if len(matches) == 1:
                self.cleaned_data['username'] = matches[0]
            elif len(matches) > 1:
                self.cleaned_data['username'] = ''
        return super().clean()


class UserProfileForm(forms.ModelForm):
    full_name = forms.CharField(label='Full name', max_length=150)

    class Meta:
        model = get_user_model()
        fields = ('email',)
        widgets = {
            'email': forms.EmailInput(attrs={'autocomplete': 'email'}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance.pk:
            self.fields['full_name'].initial = ' '.join(
                name for name in (self.instance.first_name, self.instance.last_name) if name
            )
            self.fields['full_name'].widget.attrs['autocomplete'] = 'name'

    def clean_full_name(self):
        full_name = self.cleaned_data['full_name'].strip()
        if not full_name:
            raise forms.ValidationError('Enter your full name.')
        return full_name

    def save(self, commit=True):
        user = super().save(commit=False)
        full_name = self.cleaned_data['full_name'].strip().split(maxsplit=1)
        user.first_name = full_name[0] if full_name else ''
        user.last_name = full_name[1] if len(full_name) > 1 else ''
        if commit:
            user.save()
            self.save_m2m()
        return user


class UserPreferencesForm(forms.ModelForm):
    class Meta:
        model = UserSettings
        fields = ('timezone', 'currency')


class NotificationPreferencesForm(forms.ModelForm):
    class Meta:
        model = UserSettings
        fields = ('high_severity_notifications', 'daily_summary_notifications')


class TransactionFilterForm(forms.Form):
    reference = forms.CharField(
        required=False,
        label='Reference',
        widget=forms.TextInput(attrs={'placeholder': 'Search by reference'}),
    )
    type = forms.ChoiceField(
        required=False,
        choices=[('', 'All types'), *Transaction.TransactionType.choices],
        label='Type',
    )
    status = forms.ChoiceField(
        required=False,
        choices=[('', 'All statuses'), *Transaction.ProcessingStatus.choices],
        label='Status',
    )
    date_from = forms.DateField(
        required=False,
        label='From date',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    date_to = forms.DateField(
        required=False,
        label='To date',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )

    def clean(self):
        cleaned_data = super().clean()
        date_from = cleaned_data.get('date_from')
        date_to = cleaned_data.get('date_to')
        if date_from and date_to and date_from > date_to:
            self.add_error('date_to', 'The end date must be on or after the start date.')
        return cleaned_data


class AnomalyFilterForm(forms.Form):
    reference = forms.CharField(
        required=False,
        label='Reference',
        widget=forms.TextInput(attrs={'placeholder': 'Search reference'}),
    )
    probability_min = forms.DecimalField(
        required=False,
        min_value=0,
        max_value=1,
        decimal_places=6,
        label='Min probability',
        widget=forms.NumberInput(attrs={'min': '0', 'max': '1', 'step': '0.01'}),
    )
    probability_max = forms.DecimalField(
        required=False,
        min_value=0,
        max_value=1,
        decimal_places=6,
        label='Max probability',
        widget=forms.NumberInput(attrs={'min': '0', 'max': '1', 'step': '0.01'}),
    )
    status = forms.ChoiceField(
        required=False,
        choices=[('', 'All review statuses'), *AnomalyReview.ReviewStatus.choices],
        label='Review status',
    )
    date_from = forms.DateField(
        required=False,
        label='From date',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    date_to = forms.DateField(
        required=False,
        label='To date',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    sort = forms.ChoiceField(
        required=False,
        choices=[('newest', 'Newest transaction'), ('probability', 'Highest probability')],
        label='Sort by',
        initial='newest',
    )

    def clean(self):
        cleaned_data = super().clean()
        probability_min = cleaned_data.get('probability_min')
        probability_max = cleaned_data.get('probability_max')
        date_from = cleaned_data.get('date_from')
        date_to = cleaned_data.get('date_to')
        if probability_min is not None and probability_max is not None and probability_min > probability_max:
            self.add_error('probability_max', 'Maximum probability must be at least the minimum.')
        if date_from and date_to and date_from > date_to:
            self.add_error('date_to', 'The end date must be on or after the start date.')
        return cleaned_data


class AnalyticsFilterForm(forms.Form):
    period = forms.ChoiceField(
        choices=[
            ('7d', 'Last 7 days'),
            ('30d', 'Last 30 days'),
            ('90d', 'Last 90 days'),
            ('custom', 'Custom range'),
        ],
        initial='7d',
        label='Time range',
    )
    date_from = forms.DateField(
        required=False,
        label='From date',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    date_to = forms.DateField(
        required=False,
        label='To date',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )

    def clean(self):
        cleaned_data = super().clean()
        date_from = cleaned_data.get('date_from')
        date_to = cleaned_data.get('date_to')
        if cleaned_data.get('period') == 'custom':
            if not date_from:
                self.add_error('date_from', 'Choose a start date for the custom range.')
            if not date_to:
                self.add_error('date_to', 'Choose an end date for the custom range.')
        if date_from and date_to and date_from > date_to:
            self.add_error('date_to', 'The end date must be on or after the start date.')
        return cleaned_data


class TransactionSubmissionForm(forms.Form):
    reference = forms.CharField(max_length=64, label='Transaction reference')
    transaction_type = forms.ChoiceField(
        choices=Transaction.TransactionType.choices,
        label='Transaction type',
    )
    amount = forms.DecimalField(
        max_digits=20,
        decimal_places=2,
        min_value=0,
        label='Amount',
    )
    old_bal_initiator = forms.DecimalField(
        max_digits=20,
        decimal_places=2,
        min_value=0,
        label='Initiator old balance',
    )
    new_bal_initiator = forms.DecimalField(
        max_digits=20,
        decimal_places=2,
        min_value=0,
        label='Initiator new balance',
    )
    old_bal_recipient = forms.DecimalField(
        max_digits=20,
        decimal_places=2,
        min_value=0,
        label='Recipient old balance',
    )
    new_bal_recipient = forms.DecimalField(
        max_digits=20,
        decimal_places=2,
        min_value=0,
        label='Recipient new balance',
    )
    transaction_timestamp = forms.DateTimeField(
        required=False,
        label='Transaction timestamp',
        widget=forms.DateTimeInput(attrs={'type': 'datetime-local'}),
    )
