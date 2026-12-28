from __future__ import annotations

from collections.abc import Mapping, Sequence


REQUIRED_FIELDS = ("subject", "style", "colors", "composition", "text")


def is_valid_analysis(value: object) -> bool:
    """Return whether a provider result follows the stable VLM contract."""

    if not isinstance(value, Mapping):
        return False
    if any(field not in value for field in REQUIRED_FIELDS):
        return False
    if not all(isinstance(value[field], str) for field in ("subject", "style", "composition")):
        return False
    return all(isinstance(value[field], list) for field in ("colors", "text"))


def has_nonempty_value(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(has_nonempty_value(item) for item in value)
    return value is not None


def percentile(values: Sequence[float], quantile: float) -> float:
    """Compute an interpolated percentile without a NumPy dependency."""

    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

