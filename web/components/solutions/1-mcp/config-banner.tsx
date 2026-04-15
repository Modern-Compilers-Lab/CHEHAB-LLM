"use client";

import { useEffect, useState } from "react";
import { AlertTriangleIcon, CheckCircle2Icon, XCircleIcon } from "lucide-react";
import { agentApi, type AgentConfigStatus } from "@/lib/api";
import { cn } from "@/lib/utils";

export function ConfigBanner() {
  const [status, setStatus] = useState<AgentConfigStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    agentApi
      .status()
      .then(setStatus)
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  if (error) {
    return (
      <div className="flex items-center gap-2 border-b border-rose-500/30 bg-rose-500/5 px-4 py-1.5 text-xs">
        <XCircleIcon className="size-3.5 text-rose-500" />
        <span className="text-rose-500">Backend unreachable:</span>
        <span className="truncate text-muted-foreground">{error}</span>
      </div>
    );
  }

  if (!status) return null;

  const anyKey =
    status.anthropic_key_set ||
    status.openai_key_set ||
    status.google_key_set ||
    status.openrouter_key_set;
  const fullyOk = status.agent_installed && status.mcp_server_installed && status.pydantic_ai_available;

  if (fullyOk && anyKey) {
    return (
      <div className="flex items-center gap-2 border-b border-emerald-500/30 bg-emerald-500/5 px-4 py-1.5 text-xs">
        <CheckCircle2Icon className="size-3.5 text-emerald-500" />
        <span className="text-muted-foreground">All four agent functionalities ready.</span>
        <span className="ml-auto flex items-center gap-2 font-mono text-[10px] text-muted-foreground">
          <KeyTag label="Anthropic" on={status.anthropic_key_set} />
          <KeyTag label="OpenAI" on={status.openai_key_set} />
          <KeyTag label="Google" on={status.google_key_set} />
          <KeyTag label="OpenRouter" on={status.openrouter_key_set} />
          <span>· {status.benchmark_count} benchmarks</span>
        </span>
      </div>
    );
  }

  return (
    <div className="flex flex-wrap items-center gap-2 border-b border-amber-500/30 bg-amber-500/5 px-4 py-1.5 text-xs">
      <AlertTriangleIcon className="size-3.5 text-amber-500" />
      <span className="text-amber-500">Partial setup</span>
      <span className="text-muted-foreground">
        {!status.agent_installed && "chehab-agent not on PATH · "}
        {!status.mcp_server_installed && "chehab-mcp-server not on PATH · "}
        {!status.pydantic_ai_available && "pydantic-ai not installed · "}
        {!anyKey && "no LLM provider key (ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY / OPENROUTER_API_KEY)"}
      </span>
      <span className="ml-auto font-mono text-[10px] text-muted-foreground">
        {status.benchmark_count} benchmarks
      </span>
    </div>
  );
}

function KeyTag({ label, on }: { label: string; on: boolean }) {
  return (
    <span className={cn("rounded border px-1 py-0", on ? "border-emerald-500/40 text-emerald-500" : "border-muted text-muted-foreground")}>
      {label}
    </span>
  );
}
