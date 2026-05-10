/**
 * React hook for the live fhe-evolve SSE stream at POST /api/evolve/stream.
 *
 * Consumes ``iteration``, ``checkpoint``, ``evolve_baseline``, ``thinking``,
 * and ``evolve_result`` events; exposes the normalised state that the
 * 4-evolve page's D3 visualisations already understand (``CheckpointData``
 * shape for the tree and MAP-Elites grid; convergence curve derived from
 * the iteration stream).
 *
 * Update throttling: all mutations land in refs, then a single
 * ``requestAnimationFrame`` flush copies them into React state — so fast
 * iteration bursts don't cause per-event renders.
 */

"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  openAgentStream,
  cancelAgentStream,
  type AgentStreamEvent,
} from "@/lib/stream";
import type { CheckpointNode } from "@/lib/api";
import type { EvolutionTraceEntry } from "@/lib/types";

export type EvolveStreamStatus =
  | "idle"
  | "connecting"
  | "streaming"
  | "completed"
  | "cancelled"
  | "error";

export interface EvolveBaseline {
  benchmark: string;
  expression: string;
  iterations: number;
  outputDir: string;
}

export interface EvolveResult {
  bestId: string | null;
  bestCode: string | null;
  bestMetrics: Record<string, number | string | boolean | null>;
  totalIterations: number;
  elapsedSeconds: number;
  cancelled: boolean;
}

export interface ConvergencePoint {
  iteration: number;
  best_score: number;
}

export interface UseEvolveStreamResult {
  status: EvolveStreamStatus;
  requestId: string | null;
  baseline: EvolveBaseline | null;
  iterations: EvolutionTraceEntry[];
  nodes: CheckpointNode[];
  edges: Array<{ source: string; target: string }>;
  convergence: ConvergencePoint[];
  thinking: string;
  result: EvolveResult | null;
  errorMessage: string | null;
  start: (req: {
    benchmark?: string;
    expression?: string;
    iterations?: number;
    keep_output?: boolean;
    version?: "v1" | "v2";
    live_options?: {
      reflection?: boolean;
      stagnation_diagnosis?: boolean;
      breakthrough_guidance?: boolean;
      skill_memory?: boolean;
    };
  }) => void;
  stop: () => void;
  reset: () => void;
}

const emptyState = {
  baseline: null as EvolveBaseline | null,
  iterations: [] as EvolutionTraceEntry[],
  nodes: [] as CheckpointNode[],
  edges: [] as Array<{ source: string; target: string }>,
  convergence: [] as ConvergencePoint[],
  thinking: "",
  result: null as EvolveResult | null,
};

function asNumber(v: unknown): number | null {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  if (typeof v === "string") {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

/** Build a synthetic CheckpointNode from an iteration trace entry. */
function synthNode(entry: EvolutionTraceEntry): CheckpointNode {
  const metrics: Record<string, number | null | undefined> = {};
  const raw = (entry.child_metrics ?? {}) as Record<string, unknown>;
  for (const [k, v] of Object.entries(raw)) {
    if (typeof v === "number") metrics[k] = v;
    else if (v == null) metrics[k] = null;
    else {
      const n = asNumber(v);
      if (n != null) metrics[k] = n;
    }
  }
  return {
    id: entry.child_id,
    parent_id: entry.parent_id,
    island: entry.island_id,
    generation: entry.generation,
    metrics,
    metadata: entry.metadata,
  };
}

export function useEvolveStream(): UseEvolveStreamResult {
  const [status, setStatus] = useState<EvolveStreamStatus>("idle");
  const [requestId, setRequestId] = useState<string | null>(null);
  const [baseline, setBaseline] = useState<EvolveBaseline | null>(null);
  const [iterations, setIterations] = useState<EvolutionTraceEntry[]>([]);
  const [nodes, setNodes] = useState<CheckpointNode[]>([]);
  const [edges, setEdges] = useState<Array<{ source: string; target: string }>>([]);
  const [convergence, setConvergence] = useState<ConvergencePoint[]>([]);
  const [thinking, setThinking] = useState("");
  const [result, setResult] = useState<EvolveResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Mutable refs — flushed to React state via rAF.
  const baselineRef = useRef<EvolveBaseline | null>(null);
  const iterationsRef = useRef<EvolutionTraceEntry[]>([]);
  const nodeMapRef = useRef<Map<string, CheckpointNode>>(new Map());
  const nodeOrderRef = useRef<string[]>([]);
  const edgeKeySetRef = useRef<Set<string>>(new Set());
  const edgeListRef = useRef<Array<{ source: string; target: string }>>([]);
  const convergenceRef = useRef<ConvergencePoint[]>([]);
  const thinkingBufRef = useRef("");
  const resultRef = useRef<EvolveResult | null>(null);
  const checkpointSeenRef = useRef<number>(-1);

  const abortRef = useRef<AbortController | null>(null);
  const rafScheduled = useRef<boolean>(false);
  const requestIdRef = useRef<string | null>(null);

  const scheduleFlush = useCallback(() => {
    if (rafScheduled.current) return;
    rafScheduled.current = true;
    const raf =
      typeof window !== "undefined" && typeof window.requestAnimationFrame === "function"
        ? window.requestAnimationFrame
        : (cb: FrameRequestCallback) => setTimeout(() => cb(performance.now()), 16) as unknown as number;
    raf(() => {
      rafScheduled.current = false;
      setBaseline(baselineRef.current);
      setIterations(iterationsRef.current.slice());
      setNodes(
        nodeOrderRef.current
          .map((id) => nodeMapRef.current.get(id))
          .filter((n): n is CheckpointNode => n !== undefined),
      );
      setEdges(edgeListRef.current.slice());
      setConvergence(convergenceRef.current.slice());
      setThinking(thinkingBufRef.current);
      setResult(resultRef.current);
    });
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    baselineRef.current = null;
    iterationsRef.current = [];
    nodeMapRef.current = new Map();
    nodeOrderRef.current = [];
    edgeKeySetRef.current = new Set();
    edgeListRef.current = [];
    convergenceRef.current = [];
    thinkingBufRef.current = "";
    resultRef.current = null;
    checkpointSeenRef.current = -1;
    requestIdRef.current = null;
    setStatus("idle");
    setRequestId(null);
    setBaseline(null);
    setIterations([]);
    setNodes([]);
    setEdges([]);
    setConvergence([]);
    setThinking("");
    setResult(null);
    setErrorMessage(null);
  }, []);

  const stop = useCallback(() => {
    const rid = requestIdRef.current;
    abortRef.current?.abort();
    if (rid) void cancelAgentStream(rid);
    setStatus((prev) => (prev === "completed" || prev === "error" ? prev : "cancelled"));
  }, []);

  const addOrUpdateNode = useCallback((node: CheckpointNode) => {
    const existing = nodeMapRef.current.get(node.id);
    if (existing) {
      nodeMapRef.current.set(node.id, { ...existing, ...node });
    } else {
      nodeMapRef.current.set(node.id, node);
      nodeOrderRef.current.push(node.id);
    }
  }, []);

  const addEdge = useCallback((source: string, target: string) => {
    const key = `${source}\u0000${target}`;
    if (edgeKeySetRef.current.has(key)) return;
    edgeKeySetRef.current.add(key);
    edgeListRef.current.push({ source, target });
  }, []);

  const handleEvent = useCallback(
    (ev: AgentStreamEvent) => {
      switch (ev.type) {
        case "start": {
          requestIdRef.current = ev.request_id;
          setRequestId(ev.request_id);
          setStatus("streaming");
          break;
        }
        case "evolve_baseline": {
          baselineRef.current = {
            benchmark: ev.benchmark,
            expression: ev.expression,
            iterations: ev.iterations,
            outputDir: ev.output_dir,
          };
          scheduleFlush();
          break;
        }
        case "iteration": {
          const entry = ev.entry;
          if (!entry || typeof entry.iteration !== "number") break;
          iterationsRef.current.push(entry);
          const node = synthNode(entry);
          addOrUpdateNode(node);
          if (entry.parent_id) addEdge(entry.parent_id, entry.child_id);
          const scoreRaw = (entry.child_metrics as Record<string, unknown> | undefined)?.combined_score;
          const score = asNumber(scoreRaw);
          if (score != null) {
            const prev = convergenceRef.current[convergenceRef.current.length - 1];
            const best = prev ? Math.max(prev.best_score, score) : score;
            convergenceRef.current.push({ iteration: entry.iteration, best_score: best });
          }
          scheduleFlush();
          break;
        }
        case "checkpoint": {
          // Canonical snapshot — replaces synthesised nodes/edges.
          if (ev.iteration <= checkpointSeenRef.current) break;
          checkpointSeenRef.current = ev.iteration;
          const map = new Map<string, CheckpointNode>();
          const order: string[] = [];
          for (const n of ev.nodes) {
            map.set(n.id, n);
            order.push(n.id);
          }
          nodeMapRef.current = map;
          nodeOrderRef.current = order;
          edgeListRef.current = ev.edges.slice();
          const keySet = new Set<string>();
          for (const e of ev.edges) keySet.add(`${e.source}\u0000${e.target}`);
          edgeKeySetRef.current = keySet;
          scheduleFlush();
          break;
        }
        case "thinking": {
          thinkingBufRef.current += ev.delta ?? "";
          scheduleFlush();
          break;
        }
        case "evolve_result": {
          resultRef.current = {
            bestId: ev.best_id ?? null,
            bestCode: ev.best_code,
            bestMetrics: ev.best_metrics,
            totalIterations: ev.total_iterations,
            elapsedSeconds: ev.elapsed_seconds,
            cancelled: ev.cancelled,
          };
          scheduleFlush();
          break;
        }
        case "error": {
          setErrorMessage(ev.message);
          setStatus("error");
          break;
        }
        case "done": {
          setStatus((prev) => {
            if (prev === "error") return "error";
            if (ev.reason === "cancelled") return "cancelled";
            if (ev.reason === "error") return "error";
            return "completed";
          });
          break;
        }
        default:
          break;
      }
    },
    [addEdge, addOrUpdateNode, scheduleFlush],
  );

  const start = useCallback(
    (req: {
      benchmark?: string;
      expression?: string;
      iterations?: number;
      keep_output?: boolean;
      version?: "v1" | "v2";
      live_options?: {
        reflection?: boolean;
        stagnation_diagnosis?: boolean;
        breakthrough_guidance?: boolean;
        skill_memory?: boolean;
      };
    }) => {
      reset();
      setStatus("connecting");
      const controller = new AbortController();
      abortRef.current = controller;

      void openAgentStream({
        path: "/api/evolve/stream",
        body: req,
        signal: controller.signal,
        onEvent: handleEvent,
        onNetworkError: (err) => {
          setErrorMessage(err instanceof Error ? err.message : String(err));
          setStatus("error");
        },
      });
    },
    [handleEvent, reset],
  );

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  return {
    status,
    requestId,
    baseline,
    iterations,
    nodes,
    edges,
    convergence,
    thinking,
    result,
    errorMessage,
    start,
    stop,
    reset,
  };
}
