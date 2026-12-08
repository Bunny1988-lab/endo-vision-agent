"""Integration tests for FastAPI endpoints and LangGraph API routes."""

from fastapi.testclient import TestClient
import pytest

from apps.backend.main import app


client = TestClient(app)


@pytest.mark.integration
def test_health_endpoint() -> None:
    """Health endpoint returns service status and compute diagnostics."""
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["orchestrator"] == "langgraph"
    assert "torch_version" in body["compute"]
    assert isinstance(body["compute"]["cuda_available"], bool)


@pytest.mark.integration
def test_agents_metadata_endpoint() -> None:
    """Agents endpoint lists the six domain agents and risk policies."""
    response = client.get("/api/agents")
    assert response.status_code == 200
    body = response.json()
    agent_ids = {a["id"] for a in body["agents"]}
    assert agent_ids == {
        "research",
        "dataset",
        "spatial",
        "temporal",
        "optimization",
        "evaluation",
    }
    assert "inspect_environment" in body["low_risk_actions"]
    assert "replace_model_checkpoint" in body["high_risk_actions"]


@pytest.mark.integration
def test_workflow_execution_and_approval_api() -> None:
    """Workflow API supports low-risk execution and high-risk approval resume."""
    low_resp = client.post(
        "/api/agents/workflows",
        json={
            "goal": "Run environment check",
            "requested_action": "inspect_environment",
            "selected_agents": ["research"],
        },
    )
    assert low_resp.status_code == 200
    assert low_resp.json()["status"] == "completed"

    high_resp = client.post(
        "/api/agents/workflows",
        json={
            "goal": "Install major dependency",
            "requested_action": "install_major_dependencies",
            "selected_agents": ["optimization"],
        },
    )
    assert high_resp.status_code == 200
    run_id = high_resp.json()["run_id"]
    assert high_resp.json()["status"] == "awaiting_approval"

    approve_resp = client.post(
        f"/api/agents/workflows/{run_id}/approval",
        json={"decision": "approve", "actor": "qa_user"},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["status"] == "completed"

    # Re-approving an already completed run returns 409 Conflict
    conflict_resp = client.post(
        f"/api/agents/workflows/{run_id}/approval",
        json={"decision": "reject", "actor": "qa_user"},
    )
    assert conflict_resp.status_code == 409

    # Missing run returns 404
    missing_resp = client.get("/api/agents/workflows/nonexistent")
    assert missing_resp.status_code == 404
