"use client";

import { useCallback, useRef, useState } from "react";
import {
  PlayIcon,
  PauseIcon,
  SkipForwardIcon,
  RotateCcwIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  CheckCheckIcon,
  Loader2Icon,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { ReplayState } from "@/lib/types";
import { SPEED_OPTIONS } from "@/lib/hooks/use-replay";
import { cn } from "@/lib/utils";

export interface PlaybackControlsProps {
  state: ReplayState;
  progress: number; // 0..1
  speed: number;
  onPlayPause: () => void;
  onRestart: () => void;
  onSkipToEnd: () => void;
  onSpeedChange: (speed: number) => void;
  onSeek?: (ratio: number) => void;
  onStepForward?: () => void;
  onStepBack?: () => void;
  stepLabel?: string;
  className?: string;
}

function speedLabel(s: number) {
  return s === 0 ? "∞" : `${s}×`;
}

function TipBtn({
  tip,
  onClick,
  disabled,
  variant = "ghost",
  className,
  children,
}: {
  tip: string;
  onClick?: () => void;
  disabled?: boolean;
  variant?: "ghost" | "default" | "secondary";
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <Tooltip>
      <TooltipTrigger render={
        <Button
          size="icon"
          variant={variant}
          onClick={onClick}
          disabled={disabled}
          className={cn("size-7 shrink-0", className)}
          aria-label={tip}
        />
      }>
        {children}
      </TooltipTrigger>
      <TooltipContent>{tip}</TooltipContent>
    </Tooltip>
  );
}

// Animated crossfade between Play, Pause, Spinner, and Done icons.
function PlayPauseIcon({ state }: { state: ReplayState }) {
  const playing = state === "playing";
  const loading = state === "loading";
  const completed = state === "completed";

  return (
    <span className="relative flex size-4 items-center justify-center">
      <PlayIcon
        className={cn(
          "absolute size-4 transition-all duration-150 ease-out",
          playing || loading || completed
            ? "scale-75 opacity-0"
            : "scale-100 opacity-100",
        )}
      />
      <PauseIcon
        className={cn(
          "absolute size-4 transition-all duration-150 ease-out",
          playing ? "scale-100 opacity-100" : "scale-75 opacity-0",
        )}
      />
      <Loader2Icon
        className={cn(
          "absolute size-4 animate-spin transition-all duration-150 ease-out",
          loading ? "scale-100 opacity-100" : "scale-75 opacity-0",
        )}
      />
      <CheckCheckIcon
        className={cn(
          "absolute size-4 transition-all duration-150 ease-out",
          completed ? "scale-100 opacity-100" : "scale-75 opacity-0",
        )}
      />
    </span>
  );
}

function playPauseTip(state: ReplayState) {
  if (state === "loading") return "Loading…";
  if (state === "playing") return "Pause";
  if (state === "completed") return "Restart";
  return "Play";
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
  onStepForward,
  onStepBack,
  stepLabel,
  className,
}: PlaybackControlsProps) {
  const playing = state === "playing";
  const loading = state === "loading";
  const idle = state === "idle";

  // Track whether user is scrubbing so the displayed value is responsive.
  const [scrubbing, setScrubbing] = useState(false);
  const scrubValueRef = useRef(progress);
  if (!scrubbing) scrubValueRef.current = progress;

  const handleSliderChange = useCallback(
    (v: number | readonly number[]) => {
      const raw = Array.isArray(v) ? (v as readonly number[])[0] : (v as number);
      const ratio = (raw ?? 0) / 1000;
      scrubValueRef.current = ratio;
      onSeek?.(ratio);
    },
    [onSeek],
  );

  const displayProgress = scrubbing ? scrubValueRef.current : progress;

  return (
    <TooltipProvider delay={400}>
      <div
        className={cn(
          "flex flex-wrap items-center gap-1.5 rounded-xl border bg-card/80 px-2.5 py-1.5 backdrop-blur-sm",
          className,
        )}
      >
        {/* ── Transport controls ─────────────────────────────────────── */}
        <div className="flex items-center gap-0.5">
          <TipBtn tip="Restart" onClick={onRestart} disabled={idle}>
            <RotateCcwIcon className="size-3.5" />
          </TipBtn>

          <TipBtn
            tip="Step back"
            onClick={onStepBack}
            disabled={idle || loading || !onStepBack}
          >
            <ChevronLeftIcon className="size-3.5" />
          </TipBtn>

          <TipBtn
            tip={playPauseTip(state)}
            onClick={onPlayPause}
            disabled={loading}
            variant="default"
            className="size-7 rounded-full bg-primary text-primary-foreground shadow-sm transition-all duration-150 hover:scale-105 hover:shadow-md active:scale-95"
          >
            <PlayPauseIcon state={state} />
          </TipBtn>

          <TipBtn
            tip="Step forward"
            onClick={onStepForward}
            disabled={idle || loading || !onStepForward}
          >
            <ChevronRightIcon className="size-3.5" />
          </TipBtn>

          <TipBtn tip="Skip to end" onClick={onSkipToEnd} disabled={idle || loading}>
            <SkipForwardIcon className="size-3.5" />
          </TipBtn>
        </div>

        {/* ── Progress scrubber ───────────────────────────────────────── */}
        <div className="flex min-w-[96px] flex-1 items-center gap-2">
          <div className="group relative flex-1">
            <Slider
              value={[Math.round(displayProgress * 1000)]}
              max={1000}
              step={1}
              disabled={!onSeek || idle || loading}
              onValueChange={handleSliderChange}
              onValueCommitted={() => setScrubbing(false)}
              className="cursor-pointer"
            />
          </div>
          <span className="w-auto min-w-[3rem] text-right font-mono text-[10px] tabular-nums text-muted-foreground">
            {stepLabel ?? `${Math.round(displayProgress * 100)}%`}
          </span>
        </div>

        {/* ── Speed chips ─────────────────────────────────────────────── */}
        <div className="flex items-center gap-px rounded-lg border bg-muted/60 p-0.5">
          {SPEED_OPTIONS.map((s) => {
            const active = speed === s;
            return (
              <button
                key={s}
                onClick={() => onSpeedChange(s)}
                className={cn(
                  "h-6 min-w-[2rem] rounded-md px-1.5 font-mono text-[10px] font-medium tabular-nums",
                  "transition-all duration-150",
                  active
                    ? "bg-background text-foreground shadow-sm"
                    : "text-muted-foreground hover:text-foreground",
                )}
                aria-pressed={active}
                aria-label={`Speed ${speedLabel(s)}`}
              >
                {speedLabel(s)}
              </button>
            );
          })}
        </div>
      </div>
    </TooltipProvider>
  );
}
