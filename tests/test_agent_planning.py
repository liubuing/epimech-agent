from epifoundation.agent.planning import build_plan, classify_task
from epifoundation.agent.schemas import Domain, Intent, TaskRequest


def test_classify_human_governance():
    domain, intent = classify_task("新型呼吸道病毒暴发，请给出治理方案")
    assert domain == Domain.HUMAN
    assert intent == Intent.GOVERNANCE


def test_classify_plant_bio_control():
    domain, intent = classify_task("作物害虫暴发，需要生物防治方案")
    assert domain == Domain.PLANT
    assert intent == Intent.BIO_CONTROL


def test_plan_has_dependencies_and_governance():
    plan = build_plan(TaskRequest(text="给出人类传染病治理方案", domain=Domain.HUMAN, intent=Intent.GOVERNANCE))
    names = [step.tool_name for step in plan.steps]
    assert "evidence.search" in names
    assert "epi.forecast" in names
    assert "governance.compose" in names
    governance = plan.steps[-1]
    assert governance.depends_on
