"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { MessageSquareIcon, SearchIcon, Trash2Icon } from "lucide-react";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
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

const WIDTH_STORAGE_KEY = "chehab.history-drawer.width";
const MIN_WIDTH = 320;
const MAX_WIDTH = 720;
const DEFAULT_WIDTH = 420;

function clampWidth(n: number, viewport?: number): number {
  const upper = Math.min(MAX_WIDTH, viewport != null ? viewport - 80 : MAX_WIDTH);
  return Math.max(MIN_WIDTH, Math.min(upper, n));
}

export function HistoryDrawer({ trigger }: { trigger?: React.ReactElement }) {
  const [open, setOpen] = useState(false);
  const [width, setWidth] = useState<number>(DEFAULT_WIDTH);
  const widthRef = useRef<number>(DEFAULT_WIDTH);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const raw = window.localStorage.getItem(WIDTH_STORAGE_KEY);
    const parsed = raw ? parseInt(raw, 10) : NaN;
    const initial = clampWidth(
      Number.isFinite(parsed) ? parsed : DEFAULT_WIDTH,
      window.innerWidth,
    );
    setWidth(initial);
    widthRef.current = initial;
  }, []);

  const startResize = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    if (typeof window === "undefined") return;
    const startX = e.clientX;
    const startWidth = widthRef.current;
    const onMove = (ev: MouseEvent) => {
      const dx = startX - ev.clientX; // dragging left widens the drawer
      const next = clampWidth(startWidth + dx, window.innerWidth);
      widthRef.current = next;
      setWidth(next);
    };
    const onUp = () => {
      document.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseup", onUp);
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      window.localStorage.setItem(WIDTH_STORAGE_KEY, String(Math.round(widthRef.current)));
    };
    document.body.style.cursor = "ew-resize";
    document.body.style.userSelect = "none";
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  }, []);

  const fallback = (
    <Button variant="ghost" size="sm" className="gap-1.5 text-[13px] font-medium">
      <MessageSquareIcon className="size-4" />
      History
    </Button>
  );
  return (
    <Sheet open={open} onOpenChange={setOpen}>
      <SheetTrigger render={trigger ?? fallback} />
      <SheetContent
        side="right"
        className="!max-w-none p-0"
        style={{ width }}
      >
        <ResizeHandle onMouseDown={startResize} />
        <SheetHeader className="border-b px-5 py-4">
          <SheetTitle className="text-lg font-semibold tracking-tight">History</SheetTitle>
        </SheetHeader>
        <HistoryDrawerBody open={open} onClose={() => setOpen(false)} />
      </SheetContent>
    </Sheet>
  );
}

function ResizeHandle({ onMouseDown }: { onMouseDown: (e: React.MouseEvent) => void }) {
  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize history drawer"
      onMouseDown={onMouseDown}
      className="group absolute inset-y-0 left-0 z-10 w-1.5 cursor-ew-resize select-none"
    >
      <span
        aria-hidden
        className="absolute left-0 top-0 h-full w-px bg-border transition-colors group-hover:bg-foreground/40"
      />
      <span
        aria-hidden
        className="absolute left-0 top-1/2 h-10 w-1 -translate-y-1/2 rounded-r-md bg-foreground/15 opacity-0 transition-opacity group-hover:opacity-100"
      />
    </div>
  );
}

function HistoryDrawerBody({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [sessions, setSessions] = useState<SessionMeta[] | null>(null);
  const [filter, setFilter] = useState<SolutionId | "all">("all");
  const [query, setQuery] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setError(null);
    setSessions(null);
    const ac = new AbortController();
    listSessions({ limit: 200, signal: ac.signal })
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
      ac.abort();
    };
  }, [open]);

  const visible = useMemo(() => {
    if (!sessions) return [];
    const q = query.trim().toLowerCase();
    return sessions.filter((s) => {
      if (filter !== "all" && s.solution !== filter) return false;
      if (!q) return true;
      const haystack = [
        s.prompt,
        s.benchmark,
        s.agent,
        s.model,
        s.provider,
        s.run_id,
        s.solution,
        s.status,
        solutionLabel(s.solution),
      ]
        .filter((x): x is string => typeof x === "string" && x.length > 0)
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
    <div className="flex min-h-0 flex-1 flex-col gap-4 p-5">
      <div className="relative">
        <SearchIcon className="absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
        <Input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search prompt, benchmark, model…"
          className="h-10 pl-9 text-sm"
        />
        {query && (
          <button
            type="button"
            aria-label="Clear search"
            onClick={() => setQuery("")}
            className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
          >
            <span className="block size-3 leading-none">×</span>
          </button>
        )}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {SOLUTION_FILTERS.map((f) => (
          <Button
            key={f.id}
            type="button"
            variant={filter === f.id ? "secondary" : "ghost"}
            size="sm"
            className="h-8 px-3 text-xs"
            onClick={() => setFilter(f.id)}
          >
            {f.label}
          </Button>
        ))}
      </div>
      <div className="-mx-1 flex-1 overflow-y-auto pr-1">
        {error && (
          <div className="rounded border border-destructive/30 bg-destructive/5 p-3 text-xs text-destructive">
            {error}
          </div>
        )}
        {sessions == null && !error && (
          <div className="space-y-2">
            {Array.from({ length: 4 }).map((_, i) => (
              <div
                key={i}
                className="h-16 rounded-md border bg-muted/30 animate-pulse"
              />
            ))}
          </div>
        )}
        {sessions != null && visible.length === 0 && !error && (
          <div className="rounded border border-dashed p-6 text-center text-xs text-muted-foreground">
            No runs match the current filter.
          </div>
        )}
        <ul className="flex flex-col gap-2">
          {visible.map((s, i) => (
            <li
              key={`${s.solution}/${s.run_id}`}
              style={{ animationDelay: `${Math.min(i, 10) * 20}ms`, animationFillMode: "both" }}
              className="animate-in fade-in slide-in-from-bottom-1 duration-200"
            >
              <HistoryRow session={s} onClick={onClose} onDelete={() => handleDelete(s)} />
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function HistoryRow({
  session,
  onClick,
  onDelete,
}: {
  session: SessionMeta;
  onClick: () => void;
  onDelete: () => void;
}) {
  const summary = summaryLine(session);
  const duration = formatDuration(session);
  return (
    <Link
      href={`/history/${session.solution}/${session.run_id}`}
      onClick={onClick}
      prefetch={false}
      className="group relative flex flex-col gap-2 rounded-lg border border-transparent px-3 py-3 transition-all duration-150 hover:border-border hover:bg-accent hover:translate-x-0.5"
    >
      <div className="flex items-center gap-2">
        <SolutionBadge solution={session.solution} />
        <StatusBadge status={session.status} />
        <span className="ml-auto truncate text-[11px] text-muted-foreground">
          {formatRelativeTime(session.started_at)}
          {duration ? ` · ${duration}` : ""}
        </span>
        <button
          type="button"
          aria-label="Delete run"
          onClick={(e) => {
            e.preventDefault();
            e.stopPropagation();
            onDelete();
          }}
          className="rounded-md p-1 text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-destructive group-hover:opacity-100"
        >
          <Trash2Icon className="size-3.5" />
        </button>
      </div>
      <div className="line-clamp-2 text-sm font-medium leading-snug">{previewLabel(session)}</div>
      {summary && (
        <div className="line-clamp-1 text-xs text-muted-foreground">{summary}</div>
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
