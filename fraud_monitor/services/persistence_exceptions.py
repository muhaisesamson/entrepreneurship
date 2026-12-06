class PersistenceError(Exception):
    """Base exception for transaction and prediction persistence failures."""


class InvalidTransactionDataError(PersistenceError):
    """Raised when transaction data is missing or invalid."""


class DuplicateTransactionError(PersistenceError):
    """Raised when a transaction reference already exists."""


class InvalidPredictionDataError(PersistenceError):
    """Raised when model prediction data is invalid."""
