"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ClockIcon } from "lucide-react";
import {
  formatRelativeTime,
  listSessions,
  previewLabel,
} from "@/lib/history";
import type { SessionMeta, SolutionId } from "@/lib/history";
import { cn } from "@/lib/utils";

interface RecentRunsProps {
  solution: SolutionId;
  limit?: number;
  className?: string;
}

/**
 * Compact strip showing the last few runs for a single solution. Surfaces
 * itself only when at least one run exists; collapses silently otherwise so
 * a fresh empty state isn't littered with placeholder UI.
 */
export function RecentRuns({ solution, limit = 5, className }: RecentRunsProps) {
  const [rows, setRows] = useState<SessionMeta[] | null>(null);

  useEffect(() => {
    let cancelled = false;
    const ac = new AbortController();
    listSessions({ solution, limit, signal: ac.signal })
      .then((items) => {
        if (cancelled) return;
        setRows(items);
      })
      .catch(() => {
        if (cancelled) return;
        setRows([]);
      });
    return () => {
      cancelled = true;
      ac.abort();
    };
  }, [solution, limit]);

  if (rows == null || rows.length === 0) return null;

  return (
    <div
      className={cn(
        "flex flex-col gap-2 rounded-md border bg-muted/20 p-3",
        className,
      )}
    >
      <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
        <ClockIcon className="size-3.5" />
        Recent runs
      </div>
      <ul className="flex flex-col gap-1">
        {rows.map((s) => (
          <li key={s.run_id}>
            <Link
              href={`/history/${s.solution}/${s.run_id}`}
              prefetch={false}
              className="group flex items-center gap-2 rounded px-2 py-1.5 text-xs transition-colors hover:bg-accent"
            >
              <span className="truncate flex-1">{previewLabel(s)}</span>
              <span className="shrink-0 text-muted-foreground">
                {formatRelativeTime(s.started_at)}
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
