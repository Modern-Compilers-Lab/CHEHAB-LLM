"use client";

import { useEffect, useState } from "react";
import { API_BASE } from "@/lib/api";
import type { AgenticVariantId, BenchmarkSummary } from "@/lib/api";
import type { SolutionId } from "@/lib/types";

type Mapping = Record<SolutionId, BenchmarkSummary[]>;

interface UseBenchmarksOptions {
  /** Refilter the 3-agentic benchmark list to the chosen variant. Ignored
   *  for other solutions. */
  agenticVariant?: AgenticVariantId;
}

export function useBenchmarks(
  solution: SolutionId | null,
  opts: UseBenchmarksOptions = {},
) {
  const { agenticVariant } = opts;
  const [data, setData] = useState<BenchmarkSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!solution) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    const qs =
      solution === "3-agentic" && agenticVariant
        ? `?agentic_variant=${agenticVariant}`
        : "";
    fetch(`${API_BASE}/api/benchmarks${qs}`, { cache: "no-store" })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<Mapping>;
      })
      .then((j) => {
        if (cancelled) return;
        setData(j[solution] ?? []);
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
        setData([]);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [solution, agenticVariant]);

  return { data, loading, error };
}
