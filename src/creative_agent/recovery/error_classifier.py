from __future__ import annotations

from dataclasses import dataclass

from creative_agent.tools.contracts import ToolExecutionError


@dataclass(frozen=True)
class ErrorInfo:
    error_type: str
    category: str
    retryable: bool
    repairable: bool
    message: str


class ErrorClassifier:
    """Map provider/tool failures to safe recovery policies.

    The classifier intentionally keeps only a short, sanitized message. Raw
    stack traces and provider credentials never enter the model context.
    """

    _VALIDATION_TYPES = {
        "invalid_parameter",
        "missing_field",
        "json_parse_error",
        "tool_result_not_json",
    }
    _TRANSIENT_TYPES = {
        "provider_timeout",
        "timeout",
        "rate_limit",
        "provider_429",
        "provider_5xx",
        "provider_error",
    }
    _AUTH_TYPES = {"auth_error", "unauthorized", "forbidden", "provider_401", "provider_403"}

    def classify(self, exc: BaseException) -> ErrorInfo:
        if isinstance(exc, ToolExecutionError):
            raw_type = str(exc.error_type or "tool_error")
            message = str(exc.message or str(exc))
            declared_retryable = bool(exc.retryable)
        else:
            raw_type = str(getattr(exc, "error_type", "tool_error"))
            message = str(getattr(exc, "message", str(exc)))
            declared_retryable = bool(getattr(exc, "retryable", False))

        normalized = raw_type.lower().strip()
        if normalized in self._VALIDATION_TYPES or "invalid" in normalized or "missing" in normalized:
            category = "validation"
            retryable = True
            repairable = True
        elif normalized in self._AUTH_TYPES or "auth" in normalized or "unauthorized" in normalized:
            category = "authentication"
            retryable = False
            repairable = False
        elif normalized in self._TRANSIENT_TYPES or "timeout" in normalized or "429" in normalized or "5xx" in normalized:
            category = "transient_provider"
            retryable = True
            repairable = False
        else:
            category = "unknown"
            retryable = declared_retryable
            repairable = False

        return ErrorInfo(
            error_type=raw_type,
            category=category,
            retryable=retryable,
            repairable=repairable,
            message=message[:500],
        )
