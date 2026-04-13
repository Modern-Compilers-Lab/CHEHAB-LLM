import { Badge } from "@/components/ui/badge";
import { CircleIcon, PlayIcon, CheckIcon, PauseIcon } from "lucide-react";
import type { ReplayState } from "@/lib/types";
import { cn } from "@/lib/utils";

interface StatusBadgeProps {
  state: ReplayState | "live";
  className?: string;
}

const CONFIG: Record<string, { label: string; color: string; Icon: typeof CircleIcon }> = {
  idle: { label: "Idle", color: "text-muted-foreground", Icon: CircleIcon },
  loading: { label: "Loading…", color: "text-amber-500", Icon: CircleIcon },
  playing: { label: "Replaying", color: "text-sky-500", Icon: PlayIcon },
  paused: { label: "Paused", color: "text-amber-500", Icon: PauseIcon },
  completed: { label: "Complete", color: "text-emerald-500", Icon: CheckIcon },
  live: { label: "Live", color: "text-emerald-500", Icon: CircleIcon },
};

export function StatusBadge({ state, className }: StatusBadgeProps) {
  const { label, color, Icon } = CONFIG[state] ?? CONFIG.idle;
  return (
    <Badge variant="outline" className={cn("gap-1.5 font-normal", className)}>
      <Icon className={cn("size-2.5", color, state === "playing" && "animate-pulse")} />
      {label}
    </Badge>
  );
}
