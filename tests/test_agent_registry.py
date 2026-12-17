import pytest

from epifoundation.agent.registry import ToolRegistry
from epifoundation.agent.schemas import AgentContext, RiskLevel, ToolResult, ToolSpec, ToolStatus


def dummy_handler(arguments, context):
    return ToolResult(status=ToolStatus.SUCCESS, data={"echo": arguments["value"]})


def spec(permission=None):
    return ToolSpec(
        name="test.echo",
        description="Echo a value.",
        input_schema={"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]},
        output_schema={"type": "object"},
        handler=dummy_handler,
        required_permission=permission,
    )


def test_registry_success_and_validation():
    registry = ToolRegistry()
    registry.register(spec())
    context = AgentContext(task_id="t1")
    assert registry.execute("test.echo", {"value": 3}, context).data == {"echo": 3}
    assert registry.execute("test.echo", {"value": "bad"}, context).status == ToolStatus.ERROR


def test_registry_permission_gate():
    registry = ToolRegistry()
    registry.register(spec(permission="approve:test"))
    context = AgentContext(task_id="t1")
    assert registry.execute("test.echo", {"value": 3}, context).status == ToolStatus.NEEDS_APPROVAL
    context.permissions.add("approve:test")
    assert registry.execute("test.echo", {"value": 3}, context).status == ToolStatus.SUCCESS
