"use client";

import { useEffect, useState } from "react";
import { CpuIcon } from "lucide-react";
import { agentApi } from "@/lib/api";
import { cn } from "@/lib/utils";

export function ModelPill({ className }: { className?: string }) {
  const [model, setModel] = useState<string | null>(null);
  useEffect(() => {
    agentApi
      .status()
      .then((s) => setModel(s.default_model))
      .catch(() => {});
  }, []);
  if (!model) return null;
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border bg-background/80 px-2.5 py-1 font-mono text-[11px] text-muted-foreground backdrop-blur",
        className,
      )}
      title={`Default model: ${model}`}
    >
      <CpuIcon className="size-3" />
      <span className="max-w-[220px] truncate">{model}</span>
    </span>
  );
}
