"use client";

import { ZapIcon, FilmIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import type { ReplayMode } from "@/lib/types";

interface ModeToggleProps {
  mode: ReplayMode;
  onChange: (mode: ReplayMode) => void;
  liveAvailable?: boolean;
  /** Show an activity dot on Live when you're looking at Theater */
  liveActivity?: boolean;
  /** Show an activity dot on Theater when you're looking at Live */
  theaterActivity?: boolean;
  className?: string;
}

export function ModeToggle({
  mode,
  onChange,
  liveAvailable = true,
  liveActivity = false,
  theaterActivity = false,
  className,
}: ModeToggleProps) {
  return (
    <div
      role="tablist"
      aria-label="Mode"
      className={cn(
        "relative flex h-8 items-center rounded-full border bg-muted/30 p-0.5",
        className,
      )}
    >
      {/* Sliding thumb — GPU-composited via transform */}
      <span
        aria-hidden="true"
        className={cn(
          "pointer-events-none absolute top-0.5 h-[calc(100%-4px)] w-[calc(50%-2px)]",
          "rounded-full bg-background shadow-sm",
          "transition-transform duration-[220ms] ease-[cubic-bezier(0.34,1.46,0.64,1)]",
          mode === "theater" && "translate-x-full",
        )}
      />

      {/* Live */}
      <button
        role="tab"
        type="button"
        aria-selected={mode === "live"}
        disabled={!liveAvailable}
        onClick={() => onChange("live")}
        className={cn(
          "relative z-10 flex flex-1 items-center justify-center gap-1.5 rounded-full px-3 py-1",
          "text-[11px] font-medium select-none outline-none",
          "transition-colors duration-150",
          "disabled:cursor-not-allowed disabled:opacity-40",
          mode === "live" ? "text-foreground" : "text-muted-foreground hover:text-foreground/75",
        )}
      >
        <ZapIcon
          className={cn(
            "size-3 shrink-0 transition-opacity duration-150",
            mode === "live" ? "opacity-100" : "opacity-60",
          )}
        />
        <span>Live</span>
        {liveActivity && mode !== "live" && (
          <span className="size-1.5 shrink-0 animate-pulse rounded-full bg-emerald-400" />
        )}
      </button>

      {/* Theater */}
      <button
        role="tab"
        type="button"
        aria-selected={mode === "theater"}
        onClick={() => onChange("theater")}
        className={cn(
          "relative z-10 flex flex-1 items-center justify-center gap-1.5 rounded-full px-3 py-1",
          "text-[11px] font-medium select-none outline-none",
          "transition-colors duration-150",
          mode === "theater" ? "text-foreground" : "text-muted-foreground hover:text-foreground/75",
        )}
      >
        <FilmIcon
          className={cn(
            "size-3 shrink-0 transition-opacity duration-150",
            mode === "theater" ? "opacity-100" : "opacity-60",
          )}
        />
        <span>Theater</span>
        {theaterActivity && mode !== "theater" && (
          <span className="size-1.5 shrink-0 animate-pulse rounded-full bg-amber-400" />
        )}
      </button>
    </div>
  );
}
