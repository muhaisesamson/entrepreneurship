from django.urls import path

from . import views

app_name = 'fraud_monitor'

urlpatterns = [
    path('', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('overview/', views.overview_view, name='overview'),
    path('transactions/', views.transactions_view, name='transactions'),
    path('transactions/submit/', views.submit_transaction_view, name='submit_transaction'),
    path('transactions/<int:pk>/', views.transaction_detail_view, name='transaction_detail'),
    path('anomalies/', views.anomalies_view, name='anomalies'),
    path('anomalies/<int:transaction_id>/review/', views.review_anomaly_view, name='review_anomaly'),
    path('analytics/', views.analytics_view, name='analytics'),
    path('settings/', views.settings_view, name='settings'),
]
