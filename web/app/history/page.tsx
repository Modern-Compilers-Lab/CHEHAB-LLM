"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ClockIcon, SearchIcon, Trash2Icon } from "lucide-react";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import {
  deleteSession,
  formatDuration,
  formatRelativeTime,
  listSessions,
  previewLabel,
  solutionLabel,
  summaryLine,
} from "@/lib/history";
import type { SessionMeta, SolutionId } from "@/lib/history";
import { cn } from "@/lib/utils";

const SOLUTION_FILTERS: Array<{ id: SolutionId | "all"; label: string }> = [
  { id: "all", label: "All" },
  { id: "1-mcp", label: "FHE-Assistant" },
  { id: "2-grpo", label: "GRPO" },
  { id: "3-agentic", label: "FHE-Agentic" },
  { id: "4-evolve", label: "FHE-Evolve" },
];

export default function HistoryIndexPage() {
  const [sessions, setSessions] = useState<SessionMeta[] | null>(null);
  const [filter, setFilter] = useState<SolutionId | "all">("all");
  const [query, setQuery] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    setSessions(null);
    listSessions({ limit: 500 })
      .then((rows) => {
        if (cancelled) return;
        setSessions(rows);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const visible = useMemo(() => {
    if (!sessions) return [];
    const q = query.trim().toLowerCase();
    return sessions.filter((s) => {
      if (filter !== "all" && s.solution !== filter) return false;
      if (!q) return true;
      const haystack = [s.prompt, s.benchmark, s.agent, s.model, s.run_id]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [sessions, filter, query]);

  const handleDelete = async (s: SessionMeta) => {
    if (!confirm(`Delete this ${solutionLabel(s.solution)} run?`)) return;
    try {
      await deleteSession(s.solution, s.run_id);
      setSessions((prev) => prev?.filter((x) => x.run_id !== s.run_id) ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="mx-auto w-full max-w-5xl px-4 py-8">
      <header className="flex items-center gap-3 border-b pb-4">
        <ClockIcon className="size-5 text-muted-foreground" />
        <div className="flex-1">
          <h1 className="text-xl font-semibold">Run history</h1>
          <p className="text-sm text-muted-foreground">
            Every streamed run is captured automatically and can be replayed
            here.
          </p>
        </div>
      </header>

      <div className="mt-4 flex flex-col gap-3">
        <div className="relative">
          <SearchIcon className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search prompt, benchmark, model…"
            className="pl-8 h-9 max-w-md"
          />
        </div>
        <div className="flex flex-wrap gap-1">
          {SOLUTION_FILTERS.map((f) => (
            <Button
              key={f.id}
              type="button"
              variant={filter === f.id ? "secondary" : "ghost"}
              size="sm"
              className="h-7 px-2 text-xs"
              onClick={() => setFilter(f.id)}
            >
              {f.label}
            </Button>
          ))}
        </div>
      </div>

      {error && (
        <div className="mt-4 rounded border border-destructive/30 bg-destructive/5 p-3 text-sm text-destructive">
          {error}
        </div>
      )}

      <div className="mt-4 flex flex-col gap-2">
        {sessions == null && !error && (
          <>
            {Array.from({ length: 6 }).map((_, i) => (
              <div
                key={i}
                className="h-20 rounded-md border bg-muted/30 animate-pulse"
              />
            ))}
          </>
        )}
        {sessions != null && visible.length === 0 && !error && (
          <div className="rounded border border-dashed p-8 text-center text-sm text-muted-foreground">
            No runs match the current filter. Start a run from any solution
            page to populate history.
          </div>
        )}
        {visible.map((s, i) => (
          <div
            key={`${s.solution}/${s.run_id}`}
            style={{ animationDelay: `${Math.min(i, 12) * 25}ms`, animationFillMode: "both" }}
            className="animate-in fade-in slide-in-from-bottom-2 duration-300"
          >
            <HistoryCard session={s} onDelete={() => handleDelete(s)} />
          </div>
        ))}
      </div>
    </div>
  );
}

function HistoryCard({
  session,
  onDelete,
}: {
  session: SessionMeta;
  onDelete: () => void;
}) {
  const summary = summaryLine(session);
  const duration = formatDuration(session);
  return (
    <Link
      href={`/history/${session.solution}/${session.run_id}`}
      prefetch={false}
      className="group flex flex-col gap-1.5 rounded-md border bg-card p-4 transition-all duration-150 hover:border-foreground/30 hover:shadow-sm hover:-translate-y-px"
    >
      <div className="flex items-center gap-2 text-xs">
        <SolutionBadge solution={session.solution} />
        <StatusBadge status={session.status} />
        <span className="text-muted-foreground">
          {formatRelativeTime(session.started_at)}
          {duration ? ` · ${duration}` : ""}
        </span>
        {session.benchmark && (
          <span className="rounded bg-muted px-1.5 py-0.5 text-muted-foreground">
            {session.benchmark}
          </span>
        )}
        {session.model && (
          <span className="text-muted-foreground">{session.model}</span>
        )}
        <button
          type="button"
          aria-label="Delete run"
          onClick={(e) => {
            e.preventDefault();
            e.stopPropagation();
            onDelete();
          }}
          className="ml-auto rounded-md p-1 text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-destructive group-hover:opacity-100"
        >
          <Trash2Icon className="size-3.5" />
        </button>
      </div>
      <div className="line-clamp-2 text-sm font-medium">{previewLabel(session)}</div>
      {summary && (
        <div className="line-clamp-1 font-mono text-xs text-muted-foreground">{summary}</div>
      )}
    </Link>
  );
}

function SolutionBadge({ solution }: { solution: SolutionId }) {
  const tone: Record<SolutionId, string> = {
    "1-mcp": "bg-blue-500/10 text-blue-600 dark:text-blue-400",
    "2-grpo": "bg-violet-500/10 text-violet-600 dark:text-violet-400",
    "3-agentic": "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
    "4-evolve": "bg-amber-500/10 text-amber-600 dark:text-amber-400",
  };
  return (
    <span
      className={cn(
        "rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide",
        tone[solution],
      )}
    >
      {solutionLabel(solution)}
    </span>
  );
}

function StatusBadge({ status }: { status: SessionMeta["status"] }) {
  const tone: Record<SessionMeta["status"], string> = {
    running: "bg-blue-500/10 text-blue-600 dark:text-blue-400",
    completed: "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
    cancelled: "bg-muted text-muted-foreground",
    error: "bg-destructive/10 text-destructive",
  };
  return (
    <span
      className={cn(
        "rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide",
        tone[status],
      )}
    >
      {status}
    </span>
  );
}
