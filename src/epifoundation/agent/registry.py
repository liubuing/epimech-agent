"""Whitelisted tool registry with validation, permissions, and audit records."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Iterable

import jsonschema

from .schemas import AgentContext, RiskLevel, ToolResult, ToolSpec, ToolStatus


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def list(self, tags: Iterable[str] | None = None) -> list[ToolSpec]:
        tags = set(tags or [])
        return [spec for spec in self._tools.values() if not tags or tags.intersection(spec.tags)]

    def execute(self, name: str, arguments: dict, context: AgentContext) -> ToolResult:
        spec = self.get(name)
        if not context.has_permission(spec.required_permission):
            return ToolResult(
                status=ToolStatus.NEEDS_APPROVAL,
                error=f"Missing permission: {spec.required_permission}",
                warnings=["This tool requires explicit human approval."],
            )
        try:
            jsonschema.validate(arguments, spec.input_schema)
        except jsonschema.ValidationError as exc:
            return ToolResult(status=ToolStatus.ERROR, error=f"Invalid tool arguments: {exc.message}")

        started = time.perf_counter()
        attempts = 0
        last_error: Exception | None = None
        while attempts <= spec.retries:
            attempts += 1
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(spec.handler, arguments, context)
            try:
                result = future.result(timeout=spec.timeout_seconds)
                if isinstance(result, ToolResult):
                    result.duration_ms = (time.perf_counter() - started) * 1000.0
                else:
                    result = ToolResult(
                        status=ToolStatus.SUCCESS,
                        data=result if isinstance(result, dict) else {"result": result},
                        duration_ms=(time.perf_counter() - started) * 1000.0,
                    )
                self._audit(context, name, arguments, result)
                return result
            except FutureTimeout:
                last_error = TimeoutError(f"Tool exceeded {spec.timeout_seconds}s")
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception as exc:  # tool failures are data, not agent crashes
                last_error = exc
                executor.shutdown(wait=False, cancel_futures=True)
            if attempts <= spec.retries:
                time.sleep(min(0.25 * (2 ** (attempts - 1)), 2.0))
        result = ToolResult(
            status=ToolStatus.ERROR,
            error=str(last_error) if last_error else "Unknown tool failure",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
        self._audit(context, name, arguments, result)
        return result

    def _audit(self, context: AgentContext, name: str, arguments: dict, result: ToolResult) -> None:
        memory = context.memory
        if memory is None or not hasattr(memory, "record_tool_call"):
            return
        try:
            memory.record_tool_call(
                task_id=context.task_id,
                tool_name=name,
                arguments=arguments,
                result=result.to_dict(),
                status=result.status.value,
                duration_ms=result.duration_ms,
            )
        except Exception:
            # Audit failure must not silently pass in production; the agent records a warning.
            result.warnings.append("Audit logging failed; tool result may be incomplete.")
