"use client";

import { useEffect, useMemo, useState } from "react";
import { notFound, useParams, useRouter } from "next/navigation";
import { ArrowRightIcon, RefreshCwIcon } from "lucide-react";
import { ChatPanel } from "@/components/shared/chat-panel";
import { SolutionHeader } from "@/components/shared/solution-header";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  RuleStepCard,
  type RuleStep,
} from "@/components/solutions/2-grpo/rule-step-card";
import {
  formatDuration,
  formatRelativeTime,
  getSession,
  isSolutionId,
  solutionLabel,
  streamSavedEvents,
} from "@/lib/history";
import type { HistoryEnvelope, SessionMeta, SolutionId } from "@/lib/history";
import { applyEvent, makeReducerState } from "@/lib/history-replay";
import type { ChatMessage } from "@/lib/types";

const SOLUTION_HEADER: Record<SolutionId, { num: number; title: string; tagline: string }> = {
  "1-mcp": { num: 1, title: "FHE-Assistant", tagline: "Tool-driven FHE optimization (replay)" },
  "2-grpo": { num: 2, title: "GRPO", tagline: "Rule-based RL model (replay)" },
  "3-agentic": { num: 3, title: "FHE-Agentic", tagline: "Claude with verification (replay)" },
  "4-evolve": { num: 4, title: "FHE-Evolve", tagline: "Evolutionary search (replay)" },
};

const RESUMABLE_PROVIDERS = new Set(["claude", "codex", "opencode"]);

export default function HistoryRunPage() {
  const params = useParams<{ solution: string; runId: string }>();
  const router = useRouter();
  const { solution, runId } = params;

  if (!solution || !isSolutionId(solution) || !runId) {
    notFound();
  }

  const sol = solution as SolutionId;
  const [meta, setMeta] = useState<SessionMeta | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    setMessages([]);
    setMeta(null);
    setLoading(true);
    const ac = new AbortController();

    // Buffer events as the network drains them, then replay into the
    // reducer one-at-a-time on a paced ticker. Each *visible* message
    // appearance gets the per-row slide-in animation that ChatPanel
    // applies — without pacing they all arrive in a single React render
    // and the animation collapses into a single flash.
    const queue: HistoryEnvelope[] = [];
    let networkDone = false;
    let tickerHandle: number | null = null;
    const state = makeReducerState();

    const pickDelay = () => {
      // Adaptive: never finish slower than ~1s for huge traces, never
      // faster than ~25ms per visible message so animation is perceptible.
      const remaining = queue.length;
      if (remaining > 80) return 6;
      if (remaining > 30) return 14;
      if (remaining > 10) return 28;
      return 45;
    };

    const tick = () => {
      if (cancelled) return;
      let changed = false;
      // Drain non-visible events (start/done/etc.) without burning frames.
      while (queue.length) {
        const ev = queue.shift()!;
        if (applyEvent(state, ev)) {
          changed = true;
          break;
        }
      }
      if (changed) {
        setMessages([...state.messages]);
      }
      if (queue.length === 0) {
        tickerHandle = null;
        if (networkDone && !cancelled) setLoading(false);
        return;
      }
      tickerHandle = window.setTimeout(tick, pickDelay());
    };

    const enqueue = (ev: HistoryEnvelope) => {
      queue.push(ev);
      if (tickerHandle == null && !cancelled) {
        // First arrival: schedule on next frame so the page mount animation
        // gets a head start before content starts flowing in.
        tickerHandle = window.setTimeout(tick, 80);
      }
    };

    (async () => {
      try {
        const m = await getSession(sol, runId, { signal: ac.signal });
        if (cancelled) return;
        setMeta(m);
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
        return;
      }

      await streamSavedEvents(sol, runId, {
        signal: ac.signal,
        onEvent: enqueue,
        onNetworkError: (err) => {
          if (!cancelled) setError(err instanceof Error ? err.message : String(err));
        },
      });

      networkDone = true;
      // If there were no visible events at all, still drop loading state.
      if (queue.length === 0 && tickerHandle == null && !cancelled) {
        setLoading(false);
      }
    })();

    return () => {
      cancelled = true;
      ac.abort();
      if (tickerHandle != null) window.clearTimeout(tickerHandle);
    };
  }, [sol, runId]);

  const headerMeta = SOLUTION_HEADER[sol];

  const reusePrompt = () => {
    if (!meta?.prompt) return;
    if (typeof window !== "undefined") {
      sessionStorage.setItem(
        `chehab.${sol}.restore`,
        JSON.stringify({ prompt: meta.prompt, benchmark: meta.benchmark, slot_count: meta.slot_count }),
      );
    }
    router.push(`/solutions/${sol}`);
  };

  const continueThread = async () => {
    if (!meta?.thread_id || !meta.provider) return;
    const params = new URLSearchParams({
      thread_id: meta.thread_id,
      provider: meta.provider,
      benchmark: meta.benchmark ?? "",
    });
    router.push(`/solutions/${sol}?${params.toString()}`);
  };

  const canContinue =
    !!meta?.thread_id && !!meta?.provider && RESUMABLE_PROVIDERS.has(meta.provider);

  const sub = useMemo(() => {
    if (!meta) return null;
    return {
      duration: formatDuration(meta),
      relative: formatRelativeTime(meta.started_at),
    };
  }, [meta]);

  return (
    <div className="flex flex-col animate-in fade-in duration-300">
      <SolutionHeader
        number={headerMeta.num}
        title={`${headerMeta.title} · Replay`}
        tagline={headerMeta.tagline}
        right={
          <div className="flex flex-wrap items-center gap-2">
            {meta?.prompt && (
              <Button size="sm" variant="outline" onClick={reusePrompt} className="gap-1.5">
                <RefreshCwIcon className="size-3.5" />
                Reuse prompt
              </Button>
            )}
            {canContinue && (
              <Button size="sm" onClick={continueThread} className="gap-1.5">
                <ArrowRightIcon className="size-3.5" />
                Continue thread
              </Button>
            )}
          </div>
        }
      />
      <div className="mx-auto flex w-full max-w-5xl flex-col">
        {meta && (
          <div className="flex flex-wrap items-center gap-2 border-b px-4 py-3 text-xs text-muted-foreground animate-in fade-in slide-in-from-top-2 duration-300">
            <span className="rounded bg-muted px-1.5 py-0.5 font-mono">{meta.run_id.slice(0, 8)}</span>
            <span>{solutionLabel(sol)}</span>
            <span>·</span>
            <span>{sub?.relative}</span>
            {sub?.duration && <span>· {sub.duration}</span>}
            {meta.benchmark && <span className="rounded bg-muted px-1.5 py-0.5">{meta.benchmark}</span>}
            {meta.model && <span>· {meta.model}</span>}
            <span className="ml-auto rounded px-1.5 py-0.5 uppercase tracking-wide">{meta.status}</span>
          </div>
        )}
        {error && (
          <div className="m-4 rounded border border-destructive/30 bg-destructive/5 p-3 text-sm text-destructive">
            {error}
          </div>
        )}
        <div className="h-[calc(100vh-14rem)]">
          {sol === "2-grpo" ? (
            <GrpoTrace messages={messages} loading={loading} />
          ) : (
            <ChatPanel
              messages={messages}
              emptyState={
                loading ? (
                  <div className="flex flex-col gap-2">
                    {Array.from({ length: 4 }).map((_, i) => (
                      <div key={i} className="h-12 rounded-md border bg-muted/30 animate-pulse" />
                    ))}
                  </div>
                ) : (
                  <div className="text-sm text-muted-foreground">
                    No events were captured for this run.
                  </div>
                )
              }
            />
          )}
        </div>
      </div>
    </div>
  );
}

/** GRPO-specific replay layout. Step events from the reducer carry the
 *  full RuleStep payload as metadata, so this component just walks the
 *  message list, picks out grpo_step rows, and renders them as the same
 *  ``RuleStepCard`` the live page uses. The grpo_result row gets a
 *  one-line summary banner pinned at the top of the trace. */
function GrpoTrace({
  messages,
  loading,
}: {
  messages: ChatMessage[];
  loading: boolean;
}) {
  const summary = messages.find((m) => m.metadata?.kind === "grpo_result");
  const steps = messages
    .filter((m) => m.metadata?.kind === "grpo_step")
    .map((m) => m.metadata!.step as RuleStep);

  if (loading && steps.length === 0) {
    return (
      <ScrollArea className="h-full">
        <div className="flex flex-col gap-2 p-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="h-24 rounded-md border bg-muted/30 animate-pulse" />
          ))}
        </div>
      </ScrollArea>
    );
  }
  if (steps.length === 0 && !summary) {
    return (
      <div className="p-4 text-sm text-muted-foreground">
        No events were captured for this run.
      </div>
    );
  }
  return (
    <ScrollArea className="h-full">
      <div className="flex flex-col gap-3 p-4">
        {summary && (
          <Card className="px-4 py-3 text-xs font-medium">{summary.content}</Card>
        )}
        {steps.map((s) => (
          <RuleStepCard key={s.step} step={s} />
        ))}
      </div>
    </ScrollArea>
  );
}
