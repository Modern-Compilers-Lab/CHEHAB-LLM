"use client";

import { ZapIcon, FilmIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger, TooltipProvider } from "@/components/ui/tooltip";
import type { ReplayMode } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ModeToggleProps {
  mode: ReplayMode;
  onChange: (mode: ReplayMode) => void;
  liveAvailable?: boolean;
  className?: string;
}

export function ModeToggle({ mode, onChange, liveAvailable = true, className }: ModeToggleProps) {
  return (
    <TooltipProvider delayDuration={200}>
      <div className={cn("flex items-center gap-0.5 rounded-md border p-0.5", className)}>
        <Tooltip>
          <TooltipTrigger
            render={
              <Button
                size="sm"
                variant={mode === "live" ? "secondary" : "ghost"}
                className="h-7 gap-1 px-2 text-xs"
                disabled={!liveAvailable}
                onClick={() => onChange("live")}
              >
                <ZapIcon className="size-3" /> Live
              </Button>
            }
          />
          <TooltipContent>Execute in real time</TooltipContent>
        </Tooltip>
        <Tooltip>
          <TooltipTrigger
            render={
              <Button
                size="sm"
                variant={mode === "theater" ? "secondary" : "ghost"}
                className="h-7 gap-1 px-2 text-xs"
                onClick={() => onChange("theater")}
              >
                <FilmIcon className="size-3" /> Theater
              </Button>
            }
          />
          <TooltipContent>Replay a cached run</TooltipContent>
        </Tooltip>
      </div>
    </TooltipProvider>
  );
}
