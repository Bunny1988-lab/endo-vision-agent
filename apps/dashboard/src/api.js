/** Minimal API client for communicating with the FastAPI backend. */

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed with status ${response.status}`);
  }
  return response.json();
}

export const api = {
  getHealth: () => request("/api/health"),
  getAgents: () => request("/api/agents"),
  listWorkflows: () => request("/api/agents/workflows"),
  startWorkflow: (payload) =>
    request("/api/agents/workflows", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  decideApproval: (runId, decision, actor = "operator") =>
    request(`/api/agents/workflows/${runId}/approval`, {
      method: "POST",
      body: JSON.stringify({ decision, actor }),
    }),
};
