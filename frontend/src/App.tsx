import {
  Activity,
  Beaker,
  CheckCircle2,
  CircleDot,
  FileText,
  GitPullRequest,
  LayoutDashboard,
  ListChecks,
  Loader2,
  Network,
  Play,
  Search,
  ShieldCheck,
  Workflow,
  XCircle,
} from "lucide-react";
import { FormEvent, useEffect, useMemo, useState } from "react";

import {
  HarnessArtifacts,
  HarnessRun,
  Proposal,
  ResearchTask,
  TraceEvent,
  approveProposal,
  getHarnessArtifacts,
  getHarnessTrace,
  listHarnessRuns,
  listProposals,
  listResearchTasks,
  rejectProposal,
  runHarnessDataset,
  submitResearchTask,
} from "./apiClient";

type ViewKey =
  | "Overview"
  | "Research Tasks"
  | "Harness Runs"
  | "Trace Viewer"
  | "Evaluations"
  | "Proposals";

const navItems: Array<{ key: ViewKey; icon: typeof LayoutDashboard }> = [
  { key: "Overview", icon: LayoutDashboard },
  { key: "Research Tasks", icon: Search },
  { key: "Harness Runs", icon: Workflow },
  { key: "Trace Viewer", icon: Network },
  { key: "Evaluations", icon: Beaker },
  { key: "Proposals", icon: GitPullRequest },
];

const statusTone: Record<string, string> = {
  completed: "good",
  accepted: "info",
  running: "info",
  failed: "bad",
  pending: "warn",
  approved: "good",
  rejected: "bad",
};

function compactId(value = "") {
  return value.length > 18 ? `${value.slice(0, 8)}...${value.slice(-6)}` : value || "-";
}

function asNumber(value: unknown, fallback = 0) {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function metricFromArtifacts(artifacts: HarnessArtifacts | null, key: string) {
  const evalResult = artifacts?.eval_result;
  const scores = evalResult?.scores as Record<string, unknown> | undefined;
  const metrics = evalResult?.metrics as Record<string, unknown> | undefined;
  return asNumber(scores?.[key] ?? metrics?.[key], 0);
}

function EmptyState({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="empty-state">
      <CircleDot size={18} />
      <strong>{title}</strong>
      <span>{detail}</span>
    </div>
  );
}

function ErrorStrip({ message }: { message: string }) {
  return (
    <div className="error-strip" role="alert">
      <XCircle size={16} />
      <span>{message}</span>
    </div>
  );
}

function StatusPill({ value }: { value: string }) {
  const tone = statusTone[value] || "neutral";
  return <span className={`pill ${tone}`}>{value || "unknown"}</span>;
}

function ScoreBar({ label, value }: { label: string; value: number }) {
  const normalized = value > 1 ? value : value * 100;
  return (
    <div className="score-bar">
      <span>{label}</span>
      <div className="score-track">
        <div style={{ width: `${Math.max(4, Math.min(100, normalized))}%` }} />
      </div>
      <strong>{Math.round(normalized)}</strong>
    </div>
  );
}

function SummaryStat({
  label,
  value,
  detail,
}: {
  label: string;
  value: string | number;
  detail: string;
}) {
  return (
    <div className="summary-stat">
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </div>
  );
}

function RunwayStep({
  icon: Icon,
  label,
  value,
  active,
}: {
  icon: typeof LayoutDashboard;
  label: string;
  value: string;
  active?: boolean;
}) {
  return (
    <div className={active ? "runway-step active" : "runway-step"}>
      <div className="runway-icon">
        <Icon size={16} />
      </div>
      <div>
        <strong>{label}</strong>
        <span>{value}</span>
      </div>
    </div>
  );
}

export function App() {
  const [activeView, setActiveView] = useState<ViewKey>("Overview");
  const [tasks, setTasks] = useState<ResearchTask[]>([]);
  const [runs, setRuns] = useState<HarnessRun[]>([]);
  const [proposals, setProposals] = useState<Proposal[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [traceEvents, setTraceEvents] = useState<TraceEvent[]>([]);
  const [artifacts, setArtifacts] = useState<HarnessArtifacts | null>(null);
  const [loading, setLoading] = useState("Loading workspace");
  const [error, setError] = useState("");
  const [topic, setTopic] = useState("分析 Deep Research Harness 当前质量瓶颈");
  const [webhookUrl, setWebhookUrl] = useState("https://example.com/");
  const [proposalReason, setProposalReason] = useState("Needs a smaller patch scope");

  async function refreshWorkspace(nextRunId = selectedRunId) {
    setError("");
    setLoading("Refreshing workspace");
    try {
      const [taskResponse, runResponse, proposalResponse] = await Promise.all([
        listResearchTasks(),
        listHarnessRuns(),
        listProposals(),
      ]);
      const nextRuns = runResponse.runs;
      const activeRun = nextRunId || nextRuns[0]?.run_id || "";
      setTasks(taskResponse.tasks);
      setRuns(nextRuns);
      setProposals(proposalResponse.proposals);
      setSelectedRunId(activeRun);
      if (activeRun) {
        const [traceResponse, artifactResponse] = await Promise.all([
          getHarnessTrace(activeRun),
          getHarnessArtifacts(activeRun),
        ]);
        setTraceEvents(traceResponse.events);
        setArtifacts(artifactResponse);
      } else {
        setTraceEvents([]);
        setArtifacts(null);
      }
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to load studio data");
    } finally {
      setLoading("");
    }
  }

  useEffect(() => {
    void refreshWorkspace();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function selectRun(runId: string) {
    setSelectedRunId(runId);
    setActiveView("Trace Viewer");
    setError("");
    setLoading("Loading run artifacts");
    try {
      const [traceResponse, artifactResponse] = await Promise.all([
        getHarnessTrace(runId),
        getHarnessArtifacts(runId),
      ]);
      setTraceEvents(traceResponse.events);
      setArtifacts(artifactResponse);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to load run");
    } finally {
      setLoading("");
    }
  }

  async function handleRunDataset() {
    setError("");
    setLoading("Running smoke dataset");
    try {
      const summary = await runHarnessDataset();
      await refreshWorkspace(summary.run_ids[0] || "");
      setActiveView("Harness Runs");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to run dataset");
      setLoading("");
    }
  }

  async function handleSubmitResearch(event: FormEvent) {
    event.preventDefault();
    setError("");
    setLoading("Submitting research task");
    try {
      await submitResearchTask(topic, webhookUrl);
      await refreshWorkspace();
      setActiveView("Research Tasks");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to submit research");
      setLoading("");
    }
  }

  async function handleApprove(proposalId: string) {
    setLoading("Approving proposal");
    try {
      await approveProposal(proposalId);
      await refreshWorkspace();
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to approve proposal");
      setLoading("");
    }
  }

  async function handleReject(proposalId: string) {
    setLoading("Rejecting proposal");
    try {
      await rejectProposal(proposalId, proposalReason);
      await refreshWorkspace();
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to reject proposal");
      setLoading("");
    }
  }

  const recentTasks = useMemo(() => tasks.slice(-6).reverse(), [tasks]);
  const recentRuns = useMemo(() => runs.slice(-8).reverse(), [runs]);
  const tracePreview = traceEvents.slice(0, 18);
  const overallScore = metricFromArtifacts(artifacts, "overall_score");
  const citationScore = metricFromArtifacts(artifacts, "citation_grounding");
  const sourceScore = metricFromArtifacts(artifacts, "source_quality");
  const coverageScore = metricFromArtifacts(artifacts, "coverage");
  const completedTaskCount = tasks.filter((task) => task.status === "completed").length;
  const failedTaskCount = tasks.filter((task) => task.status === "failed").length;
  const pendingProposalCount = proposals.filter((proposal) => proposal.status === "pending").length;

  return (
    <div className="studio-shell">
      <aside className="sidebar">
        <div className="brand-mark">
          <div className="mark-grid">
            <span />
            <span />
            <span />
            <span />
          </div>
          <div>
            <strong>Deep Research</strong>
            <small>Studio</small>
          </div>
        </div>
        <nav>
          {navItems.map(({ key, icon: Icon }) => (
            <button
              className={activeView === key ? "active" : ""}
              key={key}
              onClick={() => setActiveView(key)}
              type="button"
            >
              <Icon size={16} />
              <span>{key}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="connection-dot" />
          local harness
        </div>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <div>
            <h1>Deep Research Studio</h1>
            <p>Canvas control surface for research tasks, harness runs, traces, evals, and proposals.</p>
          </div>
          <div className="topbar-actions">
            {loading ? (
              <span className="loading-chip">
                <Loader2 size={14} className="spin" />
                {loading}
              </span>
            ) : (
              <span className="status-chip">
                <CheckCircle2 size={14} />
                ready
              </span>
            )}
            <button className="primary" onClick={handleRunDataset} type="button">
              <Play size={15} />
              Run Dataset
            </button>
          </div>
        </header>

        {error ? <ErrorStrip message={error} /> : null}

        <section className="operations-runway" aria-label="Operations Runway">
          <div className="runway-copy">
            <span className="label">control plane</span>
            <h2>Operations Runway</h2>
            <p>Follow the local research loop from task intake to harness evidence, evaluation, and gated code evolution.</p>
          </div>
          <div className="runway-map">
            <RunwayStep
              active={activeView === "Research Tasks" || activeView === "Overview"}
              icon={Search}
              label="Task Intake"
              value={`${tasks.length} archived`}
            />
            <RunwayStep
              active={activeView === "Harness Runs"}
              icon={Workflow}
              label="Harness Matrix"
              value={`${runs.length} local runs`}
            />
            <RunwayStep
              active={activeView === "Trace Viewer"}
              icon={Network}
              label="Trace Flow"
              value={`${traceEvents.length} events`}
            />
            <RunwayStep
              active={activeView === "Proposals"}
              icon={ShieldCheck}
              label="Approval Gate"
              value={`${pendingProposalCount} pending`}
            />
          </div>
          <div className="runway-stats">
            <SummaryStat label="completed" value={completedTaskCount} detail="research tasks" />
            <SummaryStat label="failed" value={failedTaskCount} detail="needs review" />
            <SummaryStat label="overall" value={Math.round(overallScore)} detail="selected run" />
            <SummaryStat label="coverage" value={Math.round(coverageScore > 1 ? coverageScore : coverageScore * 100)} detail="eval metric" />
          </div>
        </section>

        <section className="canvas-grid">
          <div className="canvas-primary">
            <div className="canvas-toolbar">
              <div>
                <span className="label">active surface</span>
                <h2>{activeView}</h2>
              </div>
              <button onClick={() => void refreshWorkspace()} type="button">
                <Activity size={15} />
                Refresh
              </button>
            </div>

            {(activeView === "Overview" || activeView === "Research Tasks") && (
              <section className="surface-zone">
                <div className="zone-header">
                  <h3>Research Task Board</h3>
                  <span>{tasks.length} archived tasks</span>
                </div>
                <form className="submit-grid" onSubmit={handleSubmitResearch}>
                  <label>
                    Topic
                    <input value={topic} onChange={(event) => setTopic(event.target.value)} />
                  </label>
                  <label>
                    Webhook
                    <input
                      value={webhookUrl}
                      onChange={(event) => setWebhookUrl(event.target.value)}
                    />
                  </label>
                  <button type="submit">
                    <Play size={15} />
                    Submit
                  </button>
                </form>
                <div className="task-lanes">
                  {recentTasks.length ? (
                    recentTasks.map((task, index) => (
                      <article className="task-node" key={`${task.task_id}-${index}`}>
                        <div>
                          <strong>{task.topic || "Untitled task"}</strong>
                          <span>{compactId(task.task_id)}</span>
                        </div>
                        <StatusPill value={task.status} />
                        <small>{task.completed_at || "queued locally"}</small>
                      </article>
                    ))
                  ) : (
                    <EmptyState title="No archived tasks" detail="Empty state: submit a research task to populate this board." />
                  )}
                </div>
              </section>
            )}

            {(activeView === "Overview" || activeView === "Harness Runs") && (
              <section className="surface-zone">
                <div className="zone-header">
                  <h3>Harness Run Matrix</h3>
                  <span>{runs.length} local runs</span>
                </div>
                <div className="run-matrix">
                  {recentRuns.length ? (
                    recentRuns.map((run) => (
                      <button
                        className={selectedRunId === run.run_id ? "run-row selected" : "run-row"}
                        key={run.run_id}
                        onClick={() => void selectRun(run.run_id)}
                        type="button"
                      >
                        <span>{compactId(run.run_id)}</span>
                        <div className="micro-bars">
                          <i style={{ width: "82%" }} />
                          <i style={{ width: "64%" }} />
                          <i style={{ width: "74%" }} />
                          <i style={{ width: "58%" }} />
                        </div>
                        <span className="path-cell">{run.run_directory}</span>
                      </button>
                    ))
                  ) : (
                    <EmptyState title="No harness runs" detail="Empty state: run the smoke dataset to create trace and eval artifacts." />
                  )}
                </div>
              </section>
            )}

            {(activeView === "Overview" || activeView === "Trace Viewer") && (
              <section className="surface-zone trace-zone">
                <div className="zone-header">
                  <h3>Trace Event Flow</h3>
                  <span>{traceEvents.length} events</span>
                </div>
                <div className="trace-canvas">
                  {tracePreview.length ? (
                    tracePreview.map((event, index) => (
                      <div className="trace-node" key={`${event.ts}-${index}`}>
                        <span className={`event-dot ${event.event_type || "metric"}`} />
                        <strong>{event.stage || event.event_type || "event"}</strong>
                        <small>{event.agent || event.event_type || "system"}</small>
                      </div>
                    ))
                  ) : (
                    <EmptyState title="No trace events" detail="Empty state: select a run with trace.jsonl output." />
                  )}
                </div>
              </section>
            )}

            {activeView === "Evaluations" && (
              <section className="surface-zone">
                <div className="zone-header">
                  <h3>Evaluation Metrics</h3>
                  <span>{selectedRunId ? compactId(selectedRunId) : "no run selected"}</span>
                </div>
                <div className="score-panel">
                  <ScoreBar label="overall" value={overallScore} />
                  <ScoreBar label="citation" value={citationScore} />
                  <ScoreBar label="source" value={sourceScore} />
                  <ScoreBar label="coverage" value={coverageScore} />
                </div>
              </section>
            )}

            {activeView === "Proposals" && (
              <section className="surface-zone">
                <div className="zone-header">
                  <h3>Evolution Proposals</h3>
                  <span>{proposals.length} proposals</span>
                </div>
                <label className="reject-reason">
                  Reject reason
                  <input
                    value={proposalReason}
                    onChange={(event) => setProposalReason(event.target.value)}
                  />
                </label>
                <div className="proposal-list">
                  {proposals.length ? (
                    proposals.map((proposal) => (
                      <article className="proposal-row" key={proposal.proposal_id}>
                        <div>
                          <strong>{proposal.title || proposal.proposal_id}</strong>
                          <span>{proposal.target_files?.join(", ") || "no target files"}</span>
                        </div>
                        <StatusPill value={proposal.status} />
                        <button onClick={() => void handleApprove(proposal.proposal_id)} type="button">
                          <ShieldCheck size={14} />
                          Approve
                        </button>
                        <button onClick={() => void handleReject(proposal.proposal_id)} type="button">
                          <XCircle size={14} />
                          Reject
                        </button>
                      </article>
                    ))
                  ) : (
                    <EmptyState title="No proposals" detail="Empty state: generate proposals from eval diagnostics before approval." />
                  )}
                </div>
              </section>
            )}
          </div>

          <aside className="inspector">
            <div className="inspector-header">
              <span className="label">inspector</span>
              <strong>{selectedRunId ? compactId(selectedRunId) : "No run selected"}</strong>
            </div>
            <div className="score-stack">
              <ScoreBar label="overall" value={overallScore} />
              <ScoreBar label="citation" value={citationScore} />
              <ScoreBar label="source" value={sourceScore} />
              <ScoreBar label="coverage" value={coverageScore} />
            </div>
            <div className="artifact-list">
              <h4>Artifacts</h4>
              {artifacts ? (
                Object.entries(artifacts.paths).map(([key, value]) => (
                  <div className="artifact-row" key={key}>
                    <FileText size={14} />
                    <span>{key}</span>
                    <small>{value}</small>
                  </div>
                ))
              ) : (
                <EmptyState title="No artifact loaded" detail="Select a harness run to inspect files." />
              )}
            </div>
            <pre className="json-preview">
              {JSON.stringify(
                {
                  summary: artifacts?.execution_summary ?? null,
                  eval: artifacts?.eval_result ?? null,
                },
                null,
                2,
              )}
            </pre>
          </aside>
        </section>

        <footer className="timeline-band">
          <span className="label">trace timeline</span>
          <div>
            {tracePreview.length ? (
              tracePreview.map((event, index) => (
                <span className="timeline-dot" key={`${event.ts}-dot-${index}`} title={event.stage}>
                  {index + 1}
                </span>
              ))
            ) : (
              <span className="timeline-empty">No selected trace</span>
            )}
          </div>
        </footer>
      </main>
    </div>
  );
}
