class TransactionProcessingError(Exception):
    """Base exception for transaction-processing workflow failures."""


class InvalidTransactionProcessingDataError(TransactionProcessingError):
    """Raised when processing input cannot produce a valid transaction."""


class DuplicateProcessedTransactionError(TransactionProcessingError):
    """Raised when the transaction reference already exists."""
