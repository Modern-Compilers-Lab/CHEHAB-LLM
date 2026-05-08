"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { BrainIcon, ChevronDownIcon, CpuIcon, PencilIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  OPENROUTER_MODELS,
  findOpenRouterModel,
  type OpenRouterModel,
} from "@/lib/openrouter-models";
import { cn } from "@/lib/utils";

interface ModelSelectorProps {
  /** Current model id (full ``provider:model`` string). Empty/null means
   *  "use the server default". */
  value: string | null;
  onChange: (next: string | null) => void;
  /** Server default surfaced for the "Use server default" affordance. */
  serverDefault?: string | null;
  className?: string;
}

/**
 * Header dropdown that lets the user switch the FHE-Assistant model mid-
 * session. Backed by a curated OpenRouter catalog plus a free-text custom
 * input. ``null`` means "fall back to the server default" — the server pulls
 * ``CHEHAB_AGENT_MODEL`` or the hardcoded fallback in that case.
 */
export function ModelSelector({
  value,
  onChange,
  serverDefault,
  className,
}: ModelSelectorProps) {
  const [open, setOpen] = useState(false);
  const [customMode, setCustomMode] = useState(false);
  const [draft, setDraft] = useState("");
  const popupRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  const known = findOpenRouterModel(value);
  const isCustom = Boolean(value && !known);
  const display = value ?? serverDefault ?? "default";
  const displayLabel = known?.label ?? value ?? serverDefault ?? "Default";

  const grouped = useMemo(() => {
    const map = new Map<string, OpenRouterModel[]>();
    for (const m of OPENROUTER_MODELS) {
      const arr = map.get(m.vendor) ?? [];
      arr.push(m);
      map.set(m.vendor, arr);
    }
    return Array.from(map.entries());
  }, []);

  // Click-outside-to-close.
  useEffect(() => {
    if (!open) return;
    function onDocMouseDown(ev: MouseEvent) {
      const t = ev.target as Node;
      if (popupRef.current?.contains(t) || triggerRef.current?.contains(t)) return;
      setOpen(false);
      setCustomMode(false);
    }
    function onKey(ev: KeyboardEvent) {
      if (ev.key === "Escape") {
        setOpen(false);
        setCustomMode(false);
      }
    }
    document.addEventListener("mousedown", onDocMouseDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocMouseDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const pick = (id: string | null) => {
    onChange(id);
    setOpen(false);
    setCustomMode(false);
  };

  const submitCustom = () => {
    const trimmed = draft.trim();
    if (!trimmed) return;
    // Allow either a bare ``provider/model`` (assume openrouter) or a fully
    // qualified ``namespace:provider/model`` (e.g. anthropic:claude-...).
    const id = trimmed.includes(":") ? trimmed : `openrouter:${trimmed}`;
    pick(id);
    setDraft("");
  };

  return (
    <div className={cn("relative", className)}>
      <button
        ref={triggerRef}
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={cn(
          "inline-flex max-w-[300px] items-center gap-1.5 rounded-full border bg-background/80 px-2.5 py-1 font-mono text-[11px] text-muted-foreground backdrop-blur transition-colors",
          "hover:border-foreground/40 hover:text-foreground",
        )}
        title={`Model: ${display}`}
      >
        <CpuIcon className="size-3 shrink-0" />
        <span className="max-w-[200px] truncate">{displayLabel}</span>
        {known?.thinking && (
          <BrainIcon
            className="size-3 shrink-0 text-amber-500/80"
            aria-label="Thinking model"
          />
        )}
        <ChevronDownIcon
          className={cn(
            "size-3 shrink-0 text-muted-foreground/50 transition-transform",
            open && "-rotate-180",
          )}
        />
      </button>

      {open && (
        <div
          ref={popupRef}
          className="absolute right-0 top-full z-50 mt-1.5 w-[320px] origin-top-right animate-in fade-in slide-in-from-top-1 duration-150 rounded-lg border bg-popover p-1.5 shadow-lg"
        >
          <div className="mb-1.5 flex items-center gap-1 px-2 pt-1">
            <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground/70">
              Model
            </span>
            <span className="ml-auto font-mono text-[9px] text-muted-foreground/40">
              OpenRouter
            </span>
          </div>

          {/* Server default reset */}
          <button
            type="button"
            onClick={() => pick(null)}
            className={cn(
              "flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[11px] hover:bg-muted/60",
              !value && "bg-muted/50",
            )}
          >
            <CpuIcon className="size-3 text-muted-foreground/60" />
            <div className="flex min-w-0 flex-col">
              <span className="font-medium">Server default</span>
              {serverDefault && (
                <span className="truncate font-mono text-[9px] text-muted-foreground/60">
                  {serverDefault}
                </span>
              )}
            </div>
          </button>

          <div className="my-1 h-px bg-border/60" />

          <div className="max-h-[280px] overflow-y-auto">
            {grouped.map(([vendor, models]) => (
              <div key={vendor} className="py-0.5">
                <div className="px-2 py-1 text-[9px] font-medium uppercase tracking-wider text-muted-foreground/50">
                  {vendor}
                </div>
                {models.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => pick(m.id)}
                    className={cn(
                      "flex w-full items-start gap-2 rounded-md px-2 py-1.5 text-left text-[11px] hover:bg-muted/60",
                      value === m.id && "bg-muted/50",
                    )}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <span className="font-medium">{m.label}</span>
                        {m.thinking && (
                          <span className="inline-flex items-center gap-0.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-1 py-px text-[8px] font-medium uppercase tracking-wide text-amber-600 dark:text-amber-400">
                            <BrainIcon className="size-2" />
                            Thinking
                          </span>
                        )}
                      </div>
                      {m.notes && (
                        <span className="text-[10px] text-muted-foreground/70">
                          {m.notes}
                        </span>
                      )}
                      <span className="block truncate font-mono text-[9px] text-muted-foreground/40">
                        {m.id.replace(/^openrouter:/, "")}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            ))}
          </div>

          <div className="my-1 h-px bg-border/60" />

          {/* Custom free-text override */}
          {customMode ? (
            <div className="flex flex-col gap-1.5 p-1.5">
              <Input
                value={draft}
                autoFocus
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    submitCustom();
                  }
                }}
                placeholder="provider/model or namespace:provider/model"
                className="h-7 font-mono text-[11px]"
              />
              <div className="flex items-center gap-1.5">
                <Button
                  type="button"
                  variant="default"
                  size="sm"
                  onClick={submitCustom}
                  disabled={!draft.trim()}
                  className="h-6 flex-1 px-2 text-[10px]"
                >
                  Use model
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setCustomMode(false);
                    setDraft("");
                  }}
                  className="h-6 px-2 text-[10px]"
                >
                  Cancel
                </Button>
              </div>
              <span className="px-0.5 text-[9px] text-muted-foreground/60">
                Bare slugs assume <code className="font-mono">openrouter:</code>; prefix
                explicitly to use another provider (e.g. <code className="font-mono">anthropic:claude-...</code>).
              </span>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => {
                setCustomMode(true);
                setDraft(isCustom ? value!.replace(/^openrouter:/, "") : "");
              }}
              className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[11px] hover:bg-muted/60"
            >
              <PencilIcon className="size-3 text-muted-foreground/60" />
              <span>{isCustom ? `Custom: ${value}` : "Custom model…"}</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}
