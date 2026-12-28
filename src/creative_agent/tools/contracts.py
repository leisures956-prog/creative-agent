from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    tool_name: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    message: str | None = None
    retryable: bool = False


class ToolExecutionError(RuntimeError):
    def __init__(self, error_type: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.retryable = retryable
