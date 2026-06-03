export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export type ResearchTask = {
  task_id: string;
  topic: string;
  status: string;
  completed_at?: string;
  run_directory?: string;
  metadata_path?: string;
};

export type HarnessRun = {
  run_id: string;
  run_directory: string;
};

export type TraceEvent = {
  run_id?: string;
  task_id?: string;
  ts?: string;
  stage?: string;
  event_type?: string;
  agent?: string | null;
  metrics?: Record<string, unknown>;
  error?: string | null;
};

export type Proposal = {
  proposal_id: string;
  title?: string;
  status: string;
  target_files?: string[];
  rejection_reason?: string;
};

export type HarnessArtifacts = {
  run_id: string;
  run_directory: string;
  final_report: string;
  final_state: Record<string, unknown> | null;
  execution_summary: Record<string, unknown> | null;
  eval_result: Record<string, unknown> | null;
  eval_summary: string;
  paths: Record<string, string>;
};

export type HarnessRunSummary = {
  round_id: string;
  run_ids: string[];
  artifacts: Array<Record<string, unknown>>;
  eval_results: Array<Record<string, unknown>>;
};

export async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!response.ok) {
    let message = response.statusText || "Request failed";
    try {
      const payload = await response.json();
      message = String(payload.detail || payload.message || message);
    } catch {
      // Keep the status text when the response is not JSON.
    }
    throw new ApiError(response.status, message);
  }
  return response.json() as Promise<T>;
}

export function listResearchTasks(): Promise<{ tasks: ResearchTask[] }> {
  return fetchJson("/api/v1/tasks");
}

export function submitResearchTask(topic: string, webhookUrl: string) {
  return fetchJson<{ task_id: string; status: string; message: string }>("/api/v1/research", {
    method: "POST",
    body: JSON.stringify({ topic, webhook_url: webhookUrl }),
  });
}

export function listHarnessRuns(): Promise<{ runs: HarnessRun[] }> {
  return fetchJson("/api/v1/harness/runs");
}

export function runHarnessDataset() {
  return fetchJson<HarnessRunSummary>("/api/v1/harness/runs", {
    method: "POST",
    body: JSON.stringify({
      dataset_path: "evals/datasets/smoke_5.jsonl",
      config_path: "configs/baseline.yaml",
      live: false,
    }),
  });
}

export function getHarnessTrace(runId: string): Promise<{ run_id: string; events: TraceEvent[] }> {
  return fetchJson(`/api/v1/harness/runs/${encodeURIComponent(runId)}/trace`);
}

export function getHarnessArtifacts(runId: string): Promise<HarnessArtifacts> {
  return fetchJson(`/api/v1/harness/runs/${encodeURIComponent(runId)}/artifacts`);
}

export function listProposals(): Promise<{ proposals: Proposal[] }> {
  return fetchJson("/api/v1/harness/proposals");
}

export function approveProposal(proposalId: string): Promise<Proposal> {
  return fetchJson(`/api/v1/harness/proposals/${encodeURIComponent(proposalId)}/approve`, {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export function rejectProposal(proposalId: string, reason: string): Promise<Proposal> {
  return fetchJson(`/api/v1/harness/proposals/${encodeURIComponent(proposalId)}/reject`, {
    method: "POST",
    body: JSON.stringify({ reason }),
  });
}
