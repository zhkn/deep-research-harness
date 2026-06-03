import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { App } from "./App";

vi.mock("./apiClient", async () => {
  const actual = await vi.importActual<typeof import("./apiClient")>("./apiClient");
  return {
    ...actual,
    listResearchTasks: vi.fn(),
    listHarnessRuns: vi.fn(),
    listProposals: vi.fn(),
    getHarnessTrace: vi.fn(),
    getHarnessArtifacts: vi.fn(),
    runHarnessDataset: vi.fn(),
    submitResearchTask: vi.fn(),
    approveProposal: vi.fn(),
    rejectProposal: vi.fn(),
  };
});

const api = await import("./apiClient");

describe("App", () => {
  it("renders empty workspace states when the backend returns no local artifacts", async () => {
    vi.mocked(api.listResearchTasks).mockResolvedValue({ tasks: [] });
    vi.mocked(api.listHarnessRuns).mockResolvedValue({ runs: [] });
    vi.mocked(api.listProposals).mockResolvedValue({ proposals: [] });

    render(<App />);

    expect(await screen.findByText("Deep Research Studio")).toBeInTheDocument();
    expect(await screen.findByText("Operations Runway")).toBeInTheDocument();
    expect(await screen.findByText("No archived tasks")).toBeInTheDocument();
    expect(screen.getByText("No harness runs")).toBeInTheDocument();
    expect(screen.getByText("No trace events")).toBeInTheDocument();
  });

  it("shows an explicit error strip when the backend request fails", async () => {
    vi.mocked(api.listResearchTasks).mockRejectedValue(new Error("backend offline"));
    vi.mocked(api.listHarnessRuns).mockResolvedValue({ runs: [] });
    vi.mocked(api.listProposals).mockResolvedValue({ proposals: [] });

    render(<App />);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("backend offline");
    });
  });
});
