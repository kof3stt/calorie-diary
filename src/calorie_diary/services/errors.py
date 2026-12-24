"""Define errors raised by prediction and history services."""

from collections.abc import Iterable


class UnknownModelClassError(RuntimeError):
    """Indicate that one or more classifier labels are missing from the database.

    Attributes:
        names: Missing technical labels in alphabetical order.
    """

    def __init__(self, names: Iterable[str]) -> None:
        """Initialize the error with the missing labels.

        Args:
            names: Technical labels absent from the model class table.
        """
        self.names: tuple[str, ...] = tuple(sorted(set(names)))
        super().__init__(f"Unknown model classes: {', '.join(self.names)}")


class InvalidPredictionError(RuntimeError):
    """Indicate that a recognition result failed validation."""


class HistoryDataError(RuntimeError):
    """Indicate that stored prediction data could not be converted to a response."""
