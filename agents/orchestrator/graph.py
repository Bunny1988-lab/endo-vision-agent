"""LangGraph orchestrator for EndoVision AI semi-autonomous workflows."""

from typing import Any, Literal
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.orchestrator.state import (
    AGENT_REGISTRY,
    AgentState,
    HIGH_RISK_ACTIONS,
    LOW_RISK_ACTIONS,
    make_history_entry,
)


def _plan_node(state: AgentState) -> dict[str, Any]:
    """Validate requested agents and initialize the orchestration plan."""
    known_ids = {agent["id"] for agent in AGENT_REGISTRY}
    valid_agents = [a for a in state["selected_agents"] if a in known_ids]
    if not valid_agents:
        valid_agents = ["research"]

    return {
        "selected_agents": valid_agents,
        "current_step": "plan",
        "status": "running",
        "history": [
            make_history_entry(
                node="plan",
                event="workflow_planned",
                detail=f"Planned workflow for agents: {', '.join(valid_agents)}",
                risk_level=state["risk_level"],
            )
        ],
    }


def _policy_gate_node(state: AgentState) -> dict[str, Any]:
    """Classify action risk and enforce approval before high-risk actions."""
    action = state["requested_action"]
    if action in HIGH_RISK_ACTIONS:
        risk_level: Literal["low", "high"] = "high"
        risk_reason = HIGH_RISK_ACTIONS[action]
        if state["approval_status"] == "approved":
            return {
                "risk_level": risk_level,
                "risk_reason": risk_reason,
                "current_step": "policy_gate",
                "history": [
                    make_history_entry(
                        node="policy_gate",
                        event="approval_verified",
                        detail=f"High-risk action '{action}' approved by {state.get('approved_by') or 'operator'}.",
                        risk_level=risk_level,
                    )
                ],
            }
        if state["approval_status"] == "rejected":
            return {
                "risk_level": risk_level,
                "risk_reason": risk_reason,
                "current_step": "policy_gate",
                "status": "rejected",
                "history": [
                    make_history_entry(
                        node="policy_gate",
                        event="action_rejected",
                        detail=f"High-risk action '{action}' rejected by {state.get('approved_by') or 'operator'}.",
                        risk_level=risk_level,
                    )
                ],
            }
        return {
            "risk_level": risk_level,
            "risk_reason": risk_reason,
            "approval_status": "pending",
            "current_step": "policy_gate",
            "status": "awaiting_approval",
            "history": [
                make_history_entry(
                    node="policy_gate",
                    event="approval_requested",
                    detail=f"Paused before high-risk action '{action}': {risk_reason}",
                    risk_level=risk_level,
                )
            ],
        }

    reason = LOW_RISK_ACTIONS.get(
        action, f"Low-risk Phase 1 orchestration check for action '{action}'"
    )
    return {
        "risk_level": "low",
        "risk_reason": reason,
        "approval_status": "not_required",
        "current_step": "policy_gate",
        "history": [
            make_history_entry(
                node="policy_gate",
                event="low_risk_cleared",
                detail=f"Action '{action}' cleared automatically ({reason}).",
                risk_level="low",
            )
        ],
    }


def _route_after_policy(state: AgentState) -> str:
    """Route to execution only when cleared or explicitly approved."""
    if state["approval_status"] in ("not_required", "approved"):
        return "execute"
    return "halt"


def _execute_node(state: AgentState) -> dict[str, Any]:
    """Execute Phase 1 orchestration step without fabricating domain ML results."""
    agent_status = {
        agent["id"]: {
            "implemented": agent["implemented"],
            "phase": agent["phase"],
        }
        for agent in AGENT_REGISTRY
        if agent["id"] in state["selected_agents"]
    }
    summary = {
        "goal": state["goal"],
        "requested_action": state["requested_action"],
        "orchestrator": "langgraph",
        "phase": "Phase 1 Foundation",
        "agents_checked": agent_status,
        "note": (
            "Orchestration graph executed. Domain agents (research, dataset, spatial, "
            "temporal, optimization) are scheduled for Phases 2-5 and did not run fake tasks."
        ),
    }
    return {
        "current_step": "execute",
        "status": "completed",
        "result": summary,
        "history": [
            make_history_entry(
                node="execute",
                event="workflow_completed",
                detail=f"Completed Phase 1 orchestration for action '{state['requested_action']}'.",
                risk_level=state["risk_level"],
            )
        ],
    }


def _halt_node(state: AgentState) -> dict[str, Any]:
    """Terminal node when workflow is awaiting human approval or rejected."""
    return {
        "current_step": "halt",
        "result": {
            "goal": state["goal"],
            "requested_action": state["requested_action"],
            "approval_status": state["approval_status"],
            "risk_reason": state["risk_reason"],
        },
    }


class OrchestratorService:
    """Manages compiled LangGraph workflows and run history."""

    def __init__(self) -> None:
        self._checkpointer = MemorySaver()
        builder = StateGraph(AgentState)
        builder.add_node("plan", _plan_node)
        builder.add_node("policy_gate", _policy_gate_node)
        builder.add_node("execute", _execute_node)
        builder.add_node("halt", _halt_node)

        builder.add_edge(START, "plan")
        builder.add_edge("plan", "policy_gate")
        builder.add_conditional_edges(
            "policy_gate",
            _route_after_policy,
            {"execute": "execute", "halt": "halt"},
        )
        builder.add_edge("execute", END)
        builder.add_edge("halt", END)

        self.graph = builder.compile(checkpointer=self._checkpointer)
        self._runs: dict[str, AgentState] = {}

    def start_workflow(
        self,
        goal: str,
        requested_action: str = "inspect_environment",
        selected_agents: list[str] | None = None,
    ) -> AgentState:
        """Start a new LangGraph workflow run."""
        run_id = uuid4().hex[:12]
        initial_state: AgentState = {
            "run_id": run_id,
            "goal": goal,
            "requested_action": requested_action,
            "selected_agents": selected_agents or ["research"],
            "risk_level": "high" if requested_action in HIGH_RISK_ACTIONS else "low",
            "risk_reason": "",
            "approval_status": "not_required",
            "approved_by": None,
            "current_step": "start",
            "status": "running",
            "result": None,
            "history": [],
        }
        final_state = self.graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": run_id}},
        )
        self._runs[run_id] = final_state
        return final_state

    def decide_approval(
        self,
        run_id: str,
        approved: bool,
        actor: str = "operator",
    ) -> AgentState:
        """Approve or reject a paused high-risk workflow and resume graph execution."""
        existing = self._runs.get(run_id)
        if existing is None:
            raise KeyError(f"Workflow run '{run_id}' not found")
        if existing["status"] != "awaiting_approval":
            raise ValueError(
                f"Workflow '{run_id}' is '{existing['status']}', not awaiting_approval"
            )

        decision: Literal["approved", "rejected"] = "approved" if approved else "rejected"
        resume_state: AgentState = {
            **existing,
            "approval_status": decision,
            "approved_by": actor,
            "status": "running",
            "history": [],
        }
        updated_state = self.graph.invoke(
            resume_state,
            config={"configurable": {"thread_id": run_id}},
        )
        self._runs[run_id] = updated_state
        return updated_state

    def get_run(self, run_id: str) -> AgentState | None:
        """Return state for a specific workflow run."""
        return self._runs.get(run_id)

    def list_runs(self) -> list[AgentState]:
        """Return all workflow runs ordered most recent first."""
        return list(reversed(list(self._runs.values())))
