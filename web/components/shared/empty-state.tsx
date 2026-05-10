"use client";

import type { LucideIcon } from "lucide-react";
import { cn } from "@/lib/utils";

/**
 * Shared empty-state pane shown on every method page before the user has
 * selected anything. Mirrors the look of FHE-Assistant's "What can I help
 * you with?" so the visual cue is consistent across solutions.
 */
export interface EmptyStateProps {
  title: string;
  description?: string;
  Icon?: LucideIcon;
  className?: string;
  children?: React.ReactNode;
}

export function EmptyState({
  title,
  description,
  Icon,
  className,
  children,
}: EmptyStateProps) {
  return (
    <div
      className={cn(
        "flex h-full flex-col items-center justify-center gap-3 p-8 text-center",
        className,
      )}
    >
      {Icon && (
        <div className="mb-1 flex size-10 items-center justify-center rounded-2xl bg-muted/50">
          <Icon className="size-5 text-muted-foreground" />
        </div>
      )}
      <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
      {description && (
        <p className="max-w-md text-sm text-muted-foreground">{description}</p>
      )}
      {children && <div className="mt-1 flex flex-col items-center gap-2">{children}</div>}
    </div>
  );
}
