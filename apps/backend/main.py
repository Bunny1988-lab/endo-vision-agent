"""FastAPI application entrypoint for EndoVision AI."""

import logging
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.orchestrator.graph import OrchestratorService
from agents.orchestrator.state import AGENT_REGISTRY, HIGH_RISK_ACTIONS, LOW_RISK_ACTIONS
from apps.backend.config import configure_logging, get_settings
from apps.backend.system_info import get_compute_diagnostics

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("endovision.backend")

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Semi-autonomous agentic CV engineering platform for endoscopic video analysis.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = OrchestratorService()


class WorkflowRequest(BaseModel):
    """Request payload for starting an orchestrator workflow."""

    goal: str = Field(..., min_length=3, max_length=500)
    requested_action: str = Field(default="inspect_environment", min_length=2, max_length=100)
    selected_agents: list[str] = Field(default_factory=lambda: ["research"])


class ApprovalRequest(BaseModel):
    """Human-in-the-loop approval decision payload."""

    decision: Literal["approve", "reject"]
    actor: str = Field(default="operator", min_length=1, max_length=80)


@app.get("/api/health")
def health() -> dict:
    """Return service health, environment diagnostics, and GPU/PyTorch status."""
    compute = get_compute_diagnostics()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.env,
        "phase": "Phase 1: Foundation",
        "orchestrator": "langgraph",
        "compute": compute,
    }


@app.get("/api/agents")
def list_agents() -> dict:
    """Return registered domain agents and supported action policies."""
    return {
        "agents": AGENT_REGISTRY,
        "low_risk_actions": LOW_RISK_ACTIONS,
        "high_risk_actions": HIGH_RISK_ACTIONS,
    }


@app.post("/api/agents/workflows")
def start_workflow(payload: WorkflowRequest) -> dict:
    """Execute a LangGraph workflow with automatic risk classification."""
    logger.info("Starting workflow for action=%s", payload.requested_action)
    state = orchestrator.start_workflow(
        goal=payload.goal,
        requested_action=payload.requested_action,
        selected_agents=payload.selected_agents,
    )
    return dict(state)


@app.get("/api/agents/workflows")
def list_workflows() -> dict:
    """List workflow runs and execution history."""
    runs = orchestrator.list_runs()
    return {"runs": [dict(run) for run in runs]}


@app.get("/api/agents/workflows/{run_id}")
def get_workflow(run_id: str) -> dict:
    """Fetch a single workflow run by ID."""
    run = orchestrator.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Workflow run '{run_id}' not found")
    return dict(run)


@app.post("/api/agents/workflows/{run_id}/approval")
def decide_workflow_approval(run_id: str, payload: ApprovalRequest) -> dict:
    """Approve or reject a paused high-risk workflow."""
    try:
        updated = orchestrator.decide_approval(
            run_id=run_id,
            approved=(payload.decision == "approve"),
            actor=payload.actor,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return dict(updated)
