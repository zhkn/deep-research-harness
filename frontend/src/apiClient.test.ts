import { describe, expect, it, vi } from "vitest";

import { ApiError, fetchJson, listHarnessRuns, listResearchTasks } from "./apiClient";

describe("apiClient", () => {
  it("throws ApiError with response detail when an endpoint fails", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: false,
        status: 404,
        json: async () => ({ detail: "missing" }),
      })),
    );

    await expect(fetchJson("/api/missing")).rejects.toMatchObject({
      name: "ApiError",
      status: 404,
      message: "missing",
    });
    expect(ApiError).toBeDefined();
    vi.unstubAllGlobals();
  });

  it("loads research tasks and harness runs from real API paths", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/v1/tasks") {
        return {
          ok: true,
          json: async () => ({ tasks: [{ task_id: "task-1", topic: "topic" }] }),
        };
      }
      if (url === "/api/v1/harness/runs") {
        return {
          ok: true,
          json: async () => ({ runs: [{ run_id: "run-1" }] }),
        };
      }
      throw new Error(`unexpected url ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    await expect(listResearchTasks()).resolves.toEqual({
      tasks: [{ task_id: "task-1", topic: "topic" }],
    });
    await expect(listHarnessRuns()).resolves.toEqual({ runs: [{ run_id: "run-1" }] });

    vi.unstubAllGlobals();
  });
});
