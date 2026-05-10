"use client";

import { useEffect, useRef, useState } from "react";
import { CheckIcon, ChevronDownIcon, SettingsIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { cn } from "@/lib/utils";
import type {
  EvolveVersion,
  EvolveLiveOptions,
  EvolveConfig,
  EvolveConfigInfo,
} from "@/lib/api";
import type { ReplayMode } from "@/lib/types";

interface VersionConfigPickerProps {
  mode: ReplayMode;
  version: EvolveVersion;
  onVersionChange: (v: EvolveVersion) => void;
  liveOptions: Required<EvolveLiveOptions>;
  onLiveOptionChange: <K extends keyof EvolveLiveOptions>(
    key: K,
    value: NonNullable<EvolveLiveOptions[K]>,
  ) => void;
  /** v2 ablation config. Only meaningful when version === "v2" and mode === "theater". */
  config: EvolveConfig;
  onConfigChange: (c: EvolveConfig) => void;
  availableConfigs: EvolveConfigInfo[];
  /** Disable user changes while a run is in flight. */
  disabled?: boolean;
}

const CONFIG_DESCRIPTIONS: Record<EvolveConfig, string> = {
  c3: "Reflection only (demo baseline)",
  c4: "Reflection plus stagnation diagnosis",
  c5: "Reflection plus breakthrough guidance",
  c45: "Reflection, stagnation, and breakthrough",
  c6: "Reflection plus skill memory",
  c7: "Full (all features on)",
};

const TOGGLE_DEFINITIONS: Array<{
  key: keyof EvolveLiveOptions;
  label: string;
  description: string;
}> = [
  {
    key: "reflection",
    label: "Reflection",
    description: "Self-reflection step after each candidate (c3+).",
  },
  {
    key: "stagnation_diagnosis",
    label: "Stagnation diagnosis",
    description: "LLM diagnosis when an island stalls for N iterations (c4+).",
  },
  {
    key: "breakthrough_guidance",
    label: "Breakthrough guidance",
    description: "Targeted prompts after a breakthrough mutation (c5+).",
  },
  {
    key: "skill_memory",
    label: "Skill memory",
    description: "Captured-skills memory injected into prompts (c6+).",
  },
];

/**
 * Header control combining version selection and (in live + v2) the four
 * feature toggles that map to v2's c2–c6 ablation configs.
 *
 * v1 has no equivalent toggles — reflection is always on, the other three
 * fields don't exist in v1's config schema. We show a single info row in
 * that case rather than disabled controls.
 *
 * In theater mode toggles are hidden entirely: cached runs are pre-computed,
 * so the user only picks the version (which selects the cached tree to read
 * from).
 */
export function VersionConfigPicker({
  mode,
  version,
  onVersionChange,
  liveOptions,
  onLiveOptionChange,
  config,
  onConfigChange,
  availableConfigs,
  disabled,
}: VersionConfigPickerProps) {
  const [open, setOpen] = useState(false);
  const popoverWrapRef = useRef<HTMLDivElement | null>(null);
  const showToggles = mode === "live" && version === "v2";
  const showConfigPicker = mode === "theater" && version === "v2";
  const enabledCount = showToggles
    ? TOGGLE_DEFINITIONS.filter((t) => liveOptions[t.key]).length
    : 0;

  // Close the inline popover on outside click. We avoid base-ui's DropdownMenu
  // portal because its Positioner renders offscreen against this header
  // layout in the deployed build; a self-contained absolute panel sidesteps
  // that and behaves predictably across dev/prod bundles.
  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (!popoverWrapRef.current) return;
      if (!popoverWrapRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [open]);

  return (
    <div className="flex items-center gap-2">
      {/* Version pill toggle */}
      <div className="inline-flex rounded-md border bg-background p-0.5">
        {(["v1", "v2"] as const).map((v) => {
          const isActive = version === v;
          return (
            <Button
              key={v}
              type="button"
              size="sm"
              variant="ghost"
              className={cn(
                "h-7 rounded-sm px-2.5 text-xs font-mono uppercase tracking-wider",
                isActive
                  ? "bg-primary text-primary-foreground hover:bg-primary/90"
                  : "",
              )}
              onClick={() => onVersionChange(v)}
              disabled={disabled}
              title={
                v === "v1"
                  ? "fhe-evolve v1 (baseline ensemble; reflection always on)"
                  : "fhe-evolve v2 (skill memory + stagnation diagnosis available)"
              }
            >
              {v}
            </Button>
          );
        })}
      </div>

      {/* Theater-mode v2 ablation config picker. v1 has no equivalent so the
          picker only renders for (theater, v2). The list comes from the
          backend's /api/replay/4-evolve/configs endpoint, so disabled
          ablations are hidden automatically. */}
      {showConfigPicker && (
        <Select
          value={config}
          onValueChange={(v) => v && onConfigChange(v as EvolveConfig)}
          disabled={disabled || availableConfigs.length === 0}
        >
          <SelectTrigger className="h-7 w-44 text-[11px]">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {availableConfigs.map((c) => (
              <SelectItem key={c.label} value={c.label} className="text-xs">
                <span className="font-mono uppercase">{c.label}</span>
                <span className="ml-2 text-muted-foreground">
                  · {c.benchmark_count} runs
                </span>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}

      {/* Live-mode v1 info pill */}
      {mode === "live" && version === "v1" && (
        <span className="hidden items-center gap-1 rounded-full border bg-background/80 px-2 py-0.5 text-[10px] text-muted-foreground sm:inline-flex">
          reflection always on
        </span>
      )}

      {/* Live-mode v2 toggles popover */}
      {showToggles && (
        <div ref={popoverWrapRef} className="relative">
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 gap-1.5 text-xs"
            disabled={disabled}
            onClick={() => setOpen((o) => !o)}
          >
            <SettingsIcon className="size-3" />
            <span>{enabledCount} on</span>
            <ChevronDownIcon className="size-3 opacity-60" />
          </Button>
          {open && (
            <div
              role="menu"
              className="absolute right-0 top-full z-50 mt-2 w-80 rounded-md border bg-popover p-2 text-popover-foreground shadow-md ring-1 ring-foreground/10"
            >
              <div className="mb-1 px-2 pt-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                v2 features
              </div>
              <div className="flex flex-col gap-1">
                {TOGGLE_DEFINITIONS.map((t) => {
                  const active = liveOptions[t.key] ?? false;
                  return (
                    <button
                      key={t.key}
                      type="button"
                      onClick={() => onLiveOptionChange(t.key, !active)}
                      disabled={disabled}
                      className={cn(
                        "flex w-full items-start gap-3 rounded-md border-2 p-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-50",
                        active
                          ? "border-primary bg-primary/10 hover:bg-primary/15"
                          : "border-transparent hover:border-muted hover:bg-muted/50",
                      )}
                    >
                      <div
                        className={cn(
                          "mt-0.5 flex size-4 shrink-0 items-center justify-center rounded border-2 transition-colors",
                          active
                            ? "border-primary bg-primary text-primary-foreground"
                            : "border-muted-foreground/40 bg-transparent",
                        )}
                        aria-hidden
                      >
                        {active && <CheckIcon className="size-3" strokeWidth={3} />}
                      </div>
                      <div className="flex-1 leading-tight">
                        <div
                          className={cn(
                            "text-xs font-medium",
                            active ? "text-foreground" : "text-foreground/80",
                          )}
                        >
                          {t.label}
                        </div>
                        <div className="text-[10px] text-muted-foreground">
                          {t.description}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
