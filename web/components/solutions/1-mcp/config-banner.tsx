"use client";

import { useEffect, useState } from "react";
import { agentApi, type AgentConfigStatus } from "@/lib/api";
import { cn } from "@/lib/utils";

/**
 * Quiet-by-default banner: renders nothing when everything is configured,
 * and a single thin line only when something is missing or unreachable.
 */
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
    return <Line tone="error" label="Backend unreachable" detail={error} />;
  }
  if (!status) return null;

  const providerCount = [
    status.anthropic_key_set,
    status.openai_key_set,
    status.google_key_set,
    status.openrouter_key_set,
  ].filter(Boolean).length;
  const fullyOk =
    status.agent_installed && status.mcp_server_installed && status.pydantic_ai_available;

  // Everything is configured: stay out of the way.
  if (fullyOk && providerCount > 0) return null;

  const missing: string[] = [];
  if (!status.agent_installed) missing.push("chehab-agent");
  if (!status.mcp_server_installed) missing.push("chehab-mcp-server");
  if (!status.pydantic_ai_available) missing.push("pydantic-ai");
  if (providerCount === 0) missing.push("an LLM API key");

  return (
    <Line tone="warn" label="Partial setup" detail={`missing: ${missing.join(", ")}`} />
  );
}

function Line({
  tone,
  label,
  detail,
}: {
  tone: "warn" | "error";
  label: string;
  detail?: string;
}) {
  const dot = tone === "warn" ? "bg-amber-500" : "bg-rose-500";
  const labelCls = tone === "warn" ? "text-amber-500" : "text-rose-500";
  return (
    <div className="border-b bg-background/50">
      <div className="mx-auto flex max-w-7xl items-center gap-2 px-4 py-1.5 text-xs">
        <span className={cn("size-1.5 shrink-0 rounded-full", dot)} />
        <span className={cn("font-medium", labelCls)}>{label}</span>
        {detail && <span className="truncate text-muted-foreground">{detail}</span>}
      </div>
    </div>
  );
}
