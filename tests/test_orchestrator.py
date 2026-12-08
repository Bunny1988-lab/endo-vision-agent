"""Unit tests for LangGraph orchestrator and semi-autonomous approval gates."""

import pytest

from agents.orchestrator.graph import OrchestratorService


@pytest.mark.unit
def test_low_risk_workflow_completes_autonomously() -> None:
    """Low-risk action flows through plan -> policy_gate -> execute."""
    service = OrchestratorService()
    state = service.start_workflow(
        goal="Inspect repository and runtime configuration",
        requested_action="inspect_environment",
        selected_agents=["research", "dataset"],
    )
    assert state["risk_level"] == "low"
    assert state["approval_status"] == "not_required"
    assert state["status"] == "completed"
    assert [entry["node"] for entry in state["history"]] == [
        "plan",
        "policy_gate",
        "execute",
    ]
    assert state["result"]["orchestrator"] == "langgraph"


@pytest.mark.unit
def test_high_risk_workflow_requires_approval_to_execute() -> None:
    """High-risk action pauses at awaiting_approval until approved."""
    service = OrchestratorService()
    paused = service.start_workflow(
        goal="Replace lesion segmentation weights",
        requested_action="replace_model_checkpoint",
        selected_agents=["spatial"],
    )
    assert paused["risk_level"] == "high"
    assert paused["approval_status"] == "pending"
    assert paused["status"] == "awaiting_approval"

    completed = service.decide_approval(paused["run_id"], approved=True, actor="lead_eng")
    assert completed["approval_status"] == "approved"
    assert completed["approved_by"] == "lead_eng"
    assert completed["status"] == "completed"


@pytest.mark.unit
def test_high_risk_workflow_can_be_rejected() -> None:
    """High-risk action halts cleanly when rejected by operator."""
    service = OrchestratorService()
    paused = service.start_workflow(
        goal="Promote unverified model",
        requested_action="promote_model_deployment",
        selected_agents=["optimization"],
    )
    rejected = service.decide_approval(paused["run_id"], approved=False, actor="reviewer")
    assert rejected["approval_status"] == "rejected"
    assert rejected["status"] == "rejected"
