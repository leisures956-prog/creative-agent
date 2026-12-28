from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from creative_agent.tools.contracts import ToolExecutionError, ToolResult

from .error_classifier import ErrorClassifier
from .repair_agent import RepairAgent


class RecoveryState:
    PLANNING = "PLANNING"
    TOOL_CALL = "TOOL_CALL"
    VALIDATE = "VALIDATE"
    REPAIR = "REPAIR"
    RETRY = "RETRY"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


@dataclass
class RecoveryEvent:
    step: int
    state: str
    tool_name: str
    status: str
    attempt: int = 0
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    error_category: str | None = None
    message: str | None = None
    repair_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryResult:
    ok: bool
    tool_name: str
    state: str
    attempts: int
    output: dict[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    message: str | None = None
    events: list[RecoveryEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["events"] = [event.to_dict() for event in self.events]
        return payload


class RecoveryStateMachine:
    """Execute one tool call with bounded repair and retry transitions."""

    def __init__(
        self,
        max_attempts: int = 3,
        classifier: ErrorClassifier | None = None,
        repair_agent: RepairAgent | None = None,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.max_attempts = max_attempts
        self.classifier = classifier or ErrorClassifier()
        self.repair_agent = repair_agent or RepairAgent()

    def execute(
        self,
        tool_name: str,
        call: Callable[..., ToolResult | dict[str, Any]],
        params: dict[str, Any],
    ) -> RecoveryResult:
        current_params = dict(params)
        events: list[RecoveryEvent] = []
        events.append(
            RecoveryEvent(
                step=1,
                state=RecoveryState.PLANNING,
                tool_name=tool_name,
                status="started",
                input=dict(current_params),
            )
        )

        for attempt in range(1, self.max_attempts + 1):
            events.append(
                RecoveryEvent(
                    step=len(events) + 1,
                    state=RecoveryState.TOOL_CALL,
                    tool_name=tool_name,
                    status="running",
                    attempt=attempt,
                    input=dict(current_params),
                )
            )
            try:
                raw_result = call(**current_params)
                if isinstance(raw_result, ToolResult):
                    if not raw_result.ok:
                        raise ToolExecutionError(
                            raw_result.error_type or "tool_error",
                            raw_result.message or "tool returned an unsuccessful result",
                            raw_result.retryable,
                        )
                    output = dict(raw_result.data)
                else:
                    output = dict(raw_result)
                events.append(
                    RecoveryEvent(
                        step=len(events) + 1,
                        state=RecoveryState.VALIDATE,
                        tool_name=tool_name,
                        status="success",
                        attempt=attempt,
                        output=output,
                    )
                )
                events.append(
                    RecoveryEvent(
                        step=len(events) + 1,
                        state=RecoveryState.SUCCEEDED,
                        tool_name=tool_name,
                        status="success",
                        attempt=attempt,
                        output=output,
                    )
                )
                return RecoveryResult(
                    ok=True,
                    tool_name=tool_name,
                    state=RecoveryState.SUCCEEDED,
                    attempts=attempt,
                    output=output,
                    events=events,
                )
            except Exception as exc:  # noqa: BLE001 - classifier owns policy
                error = self.classifier.classify(exc)
                events.append(
                    RecoveryEvent(
                        step=len(events) + 1,
                        state=RecoveryState.VALIDATE,
                        tool_name=tool_name,
                        status="failed",
                        attempt=attempt,
                        input=dict(current_params),
                        error_type=error.error_type,
                        error_category=error.category,
                        message=error.message,
                    )
                )

                if attempt >= self.max_attempts or not (error.retryable or error.repairable):
                    events.append(
                        RecoveryEvent(
                            step=len(events) + 1,
                            state=RecoveryState.FAILED,
                            tool_name=tool_name,
                            status="failed",
                            attempt=attempt,
                            error_type=error.error_type,
                            error_category=error.category,
                            message=error.message,
                        )
                    )
                    return RecoveryResult(
                        ok=False,
                        tool_name=tool_name,
                        state=RecoveryState.FAILED,
                        attempts=attempt,
                        error_type=error.error_type,
                        message=error.message,
                        events=events,
                    )

                if error.repairable:
                    events.append(
                        RecoveryEvent(
                            step=len(events) + 1,
                            state=RecoveryState.REPAIR,
                            tool_name=tool_name,
                            status="running",
                            attempt=attempt,
                            input=dict(current_params),
                            error_type=error.error_type,
                            error_category=error.category,
                            message=error.message,
                        )
                    )
                    action = self.repair_agent.repair(tool_name, current_params, error)
                    current_params = action.params
                    events.append(
                        RecoveryEvent(
                            step=len(events) + 1,
                            state=RecoveryState.REPAIR,
                            tool_name=tool_name,
                            status="success" if action.changed else "unchanged",
                            attempt=attempt,
                            input=dict(current_params),
                            repair_reason=action.reason,
                        )
                    )

                events.append(
                    RecoveryEvent(
                        step=len(events) + 1,
                        state=RecoveryState.RETRY,
                        tool_name=tool_name,
                        status="scheduled",
                        attempt=attempt,
                        input=dict(current_params),
                        error_type=error.error_type,
                        error_category=error.category,
                        message=error.message,
                    )
                )

        # The loop always returns, but retaining a defensive terminal result
        # keeps the contract explicit if the implementation changes later.
        return RecoveryResult(
            ok=False,
            tool_name=tool_name,
            state=RecoveryState.FAILED,
            attempts=self.max_attempts,
            error_type="recovery_exhausted",
            message="recovery budget exhausted",
            events=events,
        )
