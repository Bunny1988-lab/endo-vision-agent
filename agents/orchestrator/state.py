"""Shared state and semi-autonomous approval policy for EndoVision agents."""

from datetime import datetime, timezone
import operator
from typing import Annotated, Any, Literal, Optional, TypedDict


RiskLevel = Literal["low", "high"]
ApprovalStatus = Literal["not_required", "pending", "approved", "rejected"]
WorkflowStatus = Literal[
    "running",
    "awaiting_approval",
    "completed",
    "rejected",
    "failed",
]

HIGH_RISK_ACTIONS: dict[str, str] = {
    "delete_or_overwrite_files": "Deleting or overwriting important project files",
    "install_major_dependencies": "Installing major Python or system dependencies",
    "start_cloud_gpu_job": "Starting an expensive cloud GPU training job",
    "upload_sensitive_dataset": "Uploading sensitive endoscopic datasets",
    "replace_model_checkpoint": "Replacing an existing model checkpoint",
    "promote_model_deployment": "Promoting a model checkpoint to deployment",
}

LOW_RISK_ACTIONS: dict[str, str] = {
    "inspect_environment": "Inspect project environment, GPU, and repository status",
    "read_project_files": "Read project source files and configuration",
    "analyze_logs": "Analyze system and experiment logs",
    "research_literature": "Research CV architectures and scientific literature",
    "run_safe_unit_tests": "Run safe local unit tests",
    "propose_changes": "Generate code or architecture recommendations",
}

AGENT_REGISTRY: list[dict[str, Any]] = [
    {
        "id": "research",
        "name": "Research Agent",
        "phase": 2,
        "implemented": False,
        "description": "Discovers and summarizes endoscopic CV papers and architectures.",
    },
    {
        "id": "dataset",
        "name": "Dataset Agent",
        "phase": 2,
        "implemented": False,
        "description": "Validates endoscopic datasets, frame extraction, and DVC metadata.",
    },
    {
        "id": "spatial",
        "name": "Spatial Detection Agent",
        "phase": 3,
        "implemented": False,
        "description": "Manages CNN/YOLO detection and U-Net lesion segmentation.",
    },
    {
        "id": "temporal",
        "name": "Temporal Analysis Agent",
        "phase": 4,
        "implemented": False,
        "description": "Coordinates ConvLSTM, 3D CNN, and cross-frame lesion tracking.",
    },
    {
        "id": "optimization",
        "name": "Optimization Agent",
        "phase": 5,
        "implemented": False,
        "description": "Benchmarks mixed precision, quantization, ONNX Runtime, and TensorRT.",
    },
    {
        "id": "evaluation",
        "name": "Evaluation Agent",
        "phase": 3,
        "implemented": False,
        "description": "Computes standardized detection, segmentation, and latency metrics.",
    },
]


class AgentState(TypedDict):
    """Shared LangGraph state passed across orchestrator nodes."""

    run_id: str
    goal: str
    requested_action: str
    selected_agents: list[str]
    risk_level: RiskLevel
    risk_reason: str
    approval_status: ApprovalStatus
    approved_by: Optional[str]
    current_step: str
    status: WorkflowStatus
    result: Optional[dict[str, Any]]
    history: Annotated[list[dict[str, Any]], operator.add]


def make_history_entry(
    node: str,
    event: str,
    detail: str,
    risk_level: RiskLevel,
) -> dict[str, Any]:
    """Create a timestamped audit entry for agent execution history."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "node": node,
        "event": event,
        "detail": detail,
        "risk_level": risk_level,
    }
