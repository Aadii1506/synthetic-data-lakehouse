"""Custom statistical quality checks."""


def check_distribution_shift(real_series, synthetic_series, threshold: float = 0.1) -> bool:
    """Return True if distributions are within acceptable drift."""
    raise NotImplementedError
