"use client";

import { PlayIcon, PauseIcon, SkipForwardIcon, RotateCcwIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import type { ReplayState } from "@/lib/types";
import { cn } from "@/lib/utils";

interface PlaybackControlsProps {
  state: ReplayState;
  progress: number; // 0..1
  speed: number;
  onPlayPause: () => void;
  onRestart: () => void;
  onSkipToEnd: () => void;
  onSpeedChange: (speed: number) => void;
  onSeek?: (ratio: number) => void;
  className?: string;
}

const SPEED_OPTIONS = [1, 10, 50, 200, 0]; // 0 = instant

function speedLabel(s: number) {
  if (s === 0) return "∞";
  return `${s}×`;
}

export function PlaybackControls({
  state,
  progress,
  speed,
  onPlayPause,
  onRestart,
  onSkipToEnd,
  onSpeedChange,
  onSeek,
  className,
}: PlaybackControlsProps) {
  const playing = state === "playing";
  return (
    <div className={cn("flex flex-wrap items-center gap-2 rounded-md border bg-card px-3 py-2", className)}>
      <Button size="icon" variant="ghost" onClick={onRestart} aria-label="Restart">
        <RotateCcwIcon />
      </Button>
      <Button
        size="icon"
        variant="default"
        onClick={onPlayPause}
        disabled={state === "loading"}
        aria-label={playing ? "Pause" : "Play"}
      >
        {playing ? <PauseIcon /> : <PlayIcon />}
      </Button>
      <Button size="icon" variant="ghost" onClick={onSkipToEnd} aria-label="Skip to end">
        <SkipForwardIcon />
      </Button>

      <div className="flex min-w-[120px] flex-1 items-center gap-2">
        <Slider
          value={[Math.round(progress * 1000)]}
          max={1000}
          step={1}
          onValueChange={(v) => {
            const n = Array.isArray(v) ? v[0] : v;
            onSeek?.((n ?? 0) / 1000);
          }}
          disabled={!onSeek || state === "loading"}
        />
        <span className="w-10 text-right font-mono text-xs text-muted-foreground tabular-nums">
          {Math.round(progress * 100)}%
        </span>
      </div>

      <div className="flex items-center gap-0.5 rounded-md border p-0.5">
        {SPEED_OPTIONS.map((s) => (
          <Button
            key={s}
            size="sm"
            variant={speed === s ? "secondary" : "ghost"}
            className="h-7 px-2 text-xs"
            onClick={() => onSpeedChange(s)}
          >
            {speedLabel(s)}
          </Button>
        ))}
      </div>
    </div>
  );
}
