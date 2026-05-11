"use client";

import { useEffect, useRef, useState } from "react";
import { Loader2Icon, SparklesIcon } from "lucide-react";
import { agentApi, type InterpretKind } from "@/lib/api";

interface InterpretationCardProps {
  kind: InterpretKind;
  userRequest: string;
  payload: Record<string, unknown>;
  model?: string;
}

type Phase = "loading" | "ok" | "error";

export function InterpretationCard({
  kind,
  userRequest,
  payload,
  model,
}: InterpretationCardProps) {
  const [phase, setPhase] = useState<Phase>("loading");
  const [text, setText] = useState<string>("");
  const [error, setError] = useState<string>("");
  const firedRef = useRef(false);

  useEffect(() => {
    if (firedRef.current) return;
    firedRef.current = true;
    let cancelled = false;
    (async () => {
      try {
        const res = await agentApi.interpret({
          kind,
          user_request: userRequest,
          payload,
          model,
        });
        if (cancelled) return;
        if (res.status === "ok" && res.interpretation) {
          setText(res.interpretation);
          setPhase("ok");
        } else {
          setError(res.error ?? "no interpretation");
          setPhase("error");
        }
      } catch (e) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
        setPhase("error");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [kind, userRequest, payload, model]);

  if (phase === "error") {
    return null;
  }

  return (
    <div className="mb-3 rounded-md border border-primary/30 bg-primary/5 p-2.5">
      <div className="mb-1 flex items-center gap-1.5">
        <SparklesIcon className="size-3.5 text-primary" />
        <span className="text-[10px] font-medium uppercase tracking-wider text-primary">
          AI summary
        </span>
        {phase === "loading" && (
          <Loader2Icon className="ml-auto size-3 animate-spin text-muted-foreground" />
        )}
      </div>
      {phase === "loading" ? (
        <div className="text-[11px] italic text-muted-foreground">
          Interpreting the result…
        </div>
      ) : (
        <div className="whitespace-pre-wrap text-xs leading-relaxed">{text}</div>
      )}
    </div>
  );
}
