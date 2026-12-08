import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";

const NAV_ITEMS = [
  { id: "overview", label: "Overview" },
  { id: "workspace", label: "AI Workspace" },
  { id: "video", label: "Video Analysis" },
  { id: "models", label: "Model Laboratory" },
  { id: "datasets", label: "Dataset Manager" },
  { id: "experiments", label: "Experiments" },
  { id: "performance", label: "Performance Monitoring" },
  { id: "research", label: "Research Library" },
  { id: "settings", label: "Settings" },
];

const PLANNED_SECTIONS = {
  video: {
    title: "Video Analysis",
    phase: "Phases 2–4",
    description:
      "Endoscopic video ingestion, frame extraction, lesion detection overlays, segmentation masks, and cross-frame tracking are not implemented yet.",
  },
  models: {
    title: "Model Laboratory",
    phase: "Phases 3–5",
    description:
      "CNN/YOLO detection, U-Net segmentation, ConvLSTM/3D CNN temporal models, and ONNX Runtime/TensorRT exports are scheduled for Phases 3–5.",
  },
  datasets: {
    title: "Dataset Manager",
    phase: "Phase 2",
    description:
      "Dataset registration, Kvasir-SEG / CVC-ClinicDB / SUN-SEG inspection, preprocessing previews, and DVC versioning are scheduled for Phase 2.",
  },
  experiments: {
    title: "Experiments",
    phase: "Phases 2–3",
    description:
      "MLflow experiment tracking, hyperparameter runs, and standardized metric comparisons are not implemented yet.",
  },
  research: {
    title: "Research Library",
    phase: "Phase 2",
    description:
      "Automated literature discovery and architecture summaries are scheduled for Phase 2.",
  },
};

function StatusBadge({ status }) {
  const styles = {
    ok: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    completed: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    awaiting_approval: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    rejected: "bg-rose-500/15 text-rose-300 border-rose-500/30",
    error: "bg-rose-500/15 text-rose-300 border-rose-500/30",
    low: "bg-sky-500/15 text-sky-300 border-sky-500/30",
    high: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  };
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${
        styles[status] || "bg-slate-800 text-slate-300 border-slate-700"
      }`}
    >
      {status}
    </span>
  );
}

function Card({ title, subtitle, children }) {
  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
      <div className="mb-3">
        <h2 className="text-base font-semibold text-slate-100">{title}</h2>
        {subtitle && <p className="text-xs text-slate-400">{subtitle}</p>}
      </div>
      {children}
    </section>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);
  const [agentMeta, setAgentMeta] = useState(null);
  const [runs, setRuns] = useState([]);
  const [goal, setGoal] = useState("Verify Phase 1 LangGraph agent orchestration");
  const [selectedAction, setSelectedAction] = useState("inspect_environment");
  const [selectedAgents, setSelectedAgents] = useState(["research"]);
  const [busy, setBusy] = useState(false);
  const [workflowError, setWorkflowError] = useState(null);

  const refreshAll = useCallback(async () => {
    try {
      const [h, a, w] = await Promise.all([
        api.getHealth(),
        api.getAgents(),
        api.listWorkflows(),
      ]);
      setHealth(h);
      setHealthError(null);
      setAgentMeta(a);
      setRuns(w.runs || []);
    } catch (err) {
      setHealthError(err.message);
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  async function handleStartWorkflow(e) {
    e.preventDefault();
    setBusy(true);
    setWorkflowError(null);
    try {
      await api.startWorkflow({
        goal,
        requested_action: selectedAction,
        selected_agents: selectedAgents,
      });
      const w = await api.listWorkflows();
      setRuns(w.runs || []);
    } catch (err) {
      setWorkflowError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleDecision(runId, decision) {
    setBusy(true);
    setWorkflowError(null);
    try {
      await api.decideApproval(runId, decision);
      const w = await api.listWorkflows();
      setRuns(w.runs || []);
    } catch (err) {
      setWorkflowError(err.message);
    } finally {
      setBusy(false);
    }
  }

  function toggleAgent(agentId) {
    setSelectedAgents((prev) =>
      prev.includes(agentId) ? prev.filter((id) => id !== agentId) : [...prev, agentId]
    );
  }

  const compute = health?.compute;
  const gpus = compute?.nvidia_driver?.gpus || [];
  const allActions = {
    ...(agentMeta?.low_risk_actions || {}),
    ...(agentMeta?.high_risk_actions || {}),
  };

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      <aside className="w-64 shrink-0 border-r border-slate-800 bg-slate-900/60 p-4">
        <div className="mb-6">
          <div className="text-lg font-bold tracking-tight text-cyan-400">
            EndoVision AI
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Research &amp; CV Engineering Prototype
          </p>
        </div>
        <nav className="space-y-1">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`w-full rounded-lg px-3 py-2 text-left text-sm transition ${
                activeTab === item.id
                  ? "bg-cyan-500/15 font-medium text-cyan-300"
                  : "text-slate-300 hover:bg-slate-800/70"
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </aside>

      <main className="flex-1 p-6">
        <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <h1 className="text-xl font-semibold">
              {NAV_ITEMS.find((i) => i.id === activeTab)?.label}
            </h1>
            <p className="text-xs text-slate-400">
              {health ? `${health.phase} · Orchestrator: ${health.orchestrator}` : "Connecting to backend..."}
            </p>
          </div>
          <div className="flex items-center gap-3">
            <StatusBadge status={healthError ? "error" : health?.status || "connecting"} />
            <button
              type="button"
              onClick={refreshAll}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              Refresh Status
            </button>
          </div>
        </header>

        {healthError && (
          <div className="mb-6 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
            Backend connection failed: {healthError}
          </div>
        )}

        {activeTab === "overview" && (
          <div className="grid gap-5 md:grid-cols-2">
            <Card title="System & Backend Health" subtitle="Live response from GET /api/health">
              {health ? (
                <dl className="grid grid-cols-2 gap-y-2 text-sm">
                  <dt className="text-slate-400">Service</dt>
                  <dd>{health.service} v{health.version}</dd>
                  <dt className="text-slate-400">Environment</dt>
                  <dd>{health.environment}</dd>
                  <dt className="text-slate-400">Python</dt>
                  <dd>{compute?.python_version}</dd>
                  <dt className="text-slate-400">PyTorch</dt>
                  <dd>{compute?.torch_version}</dd>
                  <dt className="text-slate-400">CUDA Available</dt>
                  <dd>{compute?.cuda_available ? "Yes" : "No"}</dd>
                </dl>
              ) : (
                <p className="text-sm text-slate-400">Waiting for health check...</p>
              )}
            </Card>

            <Card title="GPU Hardware Diagnostics" subtitle="Detected via torch.cuda and nvidia-smi">
              {gpus.length > 0 ? (
                <div className="space-y-3 text-sm">
                  {gpus.map((gpu) => (
                    <div key={gpu.name} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                      <div className="font-medium text-slate-100">{gpu.name}</div>
                      <div className="mt-1 text-xs text-slate-400">
                        Driver {gpu.driver_version} · Free {gpu.memory_free} / {gpu.memory_total}
                      </div>
                    </div>
                  ))}
                  {compute?.warning && (
                    <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
                      {compute.warning}
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-sm text-slate-400">No NVIDIA GPU reported by driver.</p>
              )}
            </Card>

            <Card title="Domain Agents Registry" subtitle="Phase 1 orchestration & upcoming modules">
              <div className="space-y-2">
                {(agentMeta?.agents || []).map((agent) => (
                  <div
                    key={agent.id}
                    className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/50 px-3 py-2 text-sm"
                  >
                    <div>
                      <div className="font-medium">{agent.name}</div>
                      <div className="text-xs text-slate-400">{agent.description}</div>
                    </div>
                    <span className="ml-3 shrink-0 rounded border border-slate-700 px-2 py-0.5 text-xs text-slate-300">
                      Phase {agent.phase}
                    </span>
                  </div>
                ))}
              </div>
            </Card>

            <Card title="Phase 1 Scope Notice" subtitle="Engineering transparency">
              <p className="text-sm leading-relaxed text-slate-300">
                Phase 1 establishes the FastAPI backend, React dashboard, compute diagnostics, and
                LangGraph semi-autonomous orchestrator with human-in-the-loop approval gates.
                Dataset pipelines, lesion detectors, temporal models, and benchmarks are not
                fabricated and will be implemented in Phases 2–6.
              </p>
            </Card>
          </div>
        )}

        {activeTab === "workspace" && (
          <div className="grid gap-5 lg:grid-cols-5">
            <div className="lg:col-span-2">
              <Card
                title="Launch LangGraph Workflow"
                subtitle="Low-risk actions run directly; high-risk actions require approval"
              >
                <form onSubmit={handleStartWorkflow} className="space-y-4">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Workflow Goal
                    </label>
                    <textarea
                      rows={3}
                      value={goal}
                      onChange={(e) => setGoal(e.target.value)}
                      required
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Requested Action
                    </label>
                    <select
                      value={selectedAction}
                      onChange={(e) => setSelectedAction(e.target.value)}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-sm text-slate-100"
                    >
                      <optgroup label="Low-Risk (Autonomous)">
                        {Object.entries(agentMeta?.low_risk_actions || {}).map(([key, desc]) => (
                          <option key={key} value={key}>
                            {key} — {desc}
                          </option>
                        ))}
                      </optgroup>
                      <optgroup label="High-Risk (Requires Approval)">
                        {Object.entries(agentMeta?.high_risk_actions || {}).map(([key, desc]) => (
                          <option key={key} value={key}>
                            {key} — {desc}
                          </option>
                        ))}
                      </optgroup>
                    </select>
                  </div>
                  <div>
                    <span className="mb-1.5 block text-xs font-medium text-slate-300">
                      Target Agents
                    </span>
                    <div className="flex flex-wrap gap-2">
                      {(agentMeta?.agents || []).map((agent) => {
                        const active = selectedAgents.includes(agent.id);
                        return (
                          <button
                            key={agent.id}
                            type="button"
                            onClick={() => toggleAgent(agent.id)}
                            className={`rounded-md border px-2.5 py-1 text-xs ${
                              active
                                ? "border-cyan-500 bg-cyan-500/20 text-cyan-200"
                                : "border-slate-700 bg-slate-950 text-slate-400"
                            }`}
                          >
                            {agent.id}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                  {workflowError && (
                    <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-200">
                      {workflowError}
                    </div>
                  )}
                  <button
                    type="submit"
                    disabled={busy}
                    className="w-full rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
                  >
                    {busy ? "Running..." : "Execute Workflow"}
                  </button>
                </form>
              </Card>
            </div>

            <div className="lg:col-span-3">
              <Card
                title="Execution History & Approval Queue"
                subtitle="Live state tracked by LangGraph MemorySaver"
              >
                {runs.length === 0 ? (
                  <p className="text-sm text-slate-400">
                    No workflows executed yet. Submit one to verify LangGraph orchestration.
                  </p>
                ) : (
                  <div className="space-y-4">
                    {runs.map((run) => (
                      <div
                        key={run.run_id}
                        className="rounded-lg border border-slate-800 bg-slate-950/60 p-4"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="font-mono text-xs text-slate-400">
                            run_id: {run.run_id} · action: {run.requested_action}
                          </div>
                          <div className="flex items-center gap-2">
                            <StatusBadge status={run.risk_level} />
                            <StatusBadge status={run.status} />
                          </div>
                        </div>
                        <p className="mt-2 text-sm text-slate-100">{run.goal}</p>
                        <p className="mt-1 text-xs text-slate-400">
                          {allActions[run.requested_action] || run.risk_reason}
                        </p>

                        {run.status === "awaiting_approval" && (
                          <div className="mt-3 flex items-center gap-2">
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => handleDecision(run.run_id, "approve")}
                              className="rounded-md bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
                            >
                              Approve Action
                            </button>
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => handleDecision(run.run_id, "reject")}
                              className="rounded-md bg-rose-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-rose-400"
                            >
                              Reject Action
                            </button>
                          </div>
                        )}

                        <div className="mt-3 border-t border-slate-800 pt-2">
                          <div className="text-xs font-medium text-slate-400">Trace</div>
                          <ul className="mt-1 space-y-1 text-xs text-slate-300">
                            {(run.history || []).map((entry, idx) => (
                              <li key={`${run.run_id}-${idx}`}>
                                <span className="font-mono text-cyan-400">[{entry.node}]</span>{" "}
                                {entry.detail}
                              </li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </Card>
            </div>
          </div>
        )}

        {activeTab === "performance" && (
          <Card
            title="Performance & Compute Telemetry"
            subtitle="Hardware status only — latency and FPS benchmarks begin in Phase 5"
          >
            <pre className="overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-4 text-xs text-slate-300">
              {JSON.stringify(compute || { status: "Unavailable" }, null, 2)}
            </pre>
          </Card>
        )}

        {activeTab === "settings" && (
          <Card
            title="Platform Configuration"
            subtitle="Runtime settings exposed by FastAPI"
          >
            <dl className="grid max-w-xl grid-cols-2 gap-y-2 text-sm">
              <dt className="text-slate-400">Environment</dt>
              <dd>{health?.environment || "unknown"}</dd>
              <dt className="text-slate-400">API Proxy Target</dt>
              <dd className="font-mono text-xs">/api -&gt; http://127.0.0.1:8000</dd>
              <dt className="text-slate-400">PostgreSQL / MLflow / DVC</dt>
              <dd className="text-slate-400">Scheduled for Phase 2</dd>
            </dl>
          </Card>
        )}

        {PLANNED_SECTIONS[activeTab] && (
          <Card
            title={PLANNED_SECTIONS[activeTab].title}
            subtitle={`Scheduled for ${PLANNED_SECTIONS[activeTab].phase}`}
          >
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 text-sm text-slate-300">
              {PLANNED_SECTIONS[activeTab].description}
            </div>
          </Card>
        )}
      </main>
    </div>
  );
}
