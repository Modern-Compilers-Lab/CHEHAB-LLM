"use client";

import { RotateCcwIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/**
 * Shared single-row grey toolbar that every method page renders below the
 * navbar. Three slots, in fixed order on the screen:
 *
 *   left   : model dropdown + parameter pill groups + mode pill
 *   center : mode-dependent status (backend pill, live indicator,
 *            playback controls). Floats between left and right; flex-1
 *            so it absorbs slack and the right slot stays pinned.
 *   right  : benchmark + config picker plus Reset. Pinned to the right
 *            edge so the user's eye finds it in the same place no matter
 *            what mode is active.
 */
interface MethodToolbarProps {
  left?: React.ReactNode;
  center?: React.ReactNode;
  right?: React.ReactNode;
  /** Optional secondary row rendered below the main toolbar. Used for the
   *  playback bar in theater mode so it never wraps onto a second main-row
   *  line; it gets its own strip with full toolbar width. */
  bottom?: React.ReactNode;
  className?: string;
}

export function MethodToolbar({ left, center, right, bottom, className }: MethodToolbarProps) {
  return (
    <div className={cn("border-b bg-muted/40", className)}>
      <div className="mx-auto flex min-h-12 max-w-7xl flex-wrap items-center gap-x-3 gap-y-2 px-4 py-2">
        {left && (
          <div className="flex min-w-0 flex-wrap items-center gap-2">{left}</div>
        )}
        {center !== undefined && (
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
            {center}
          </div>
        )}
        {right && (
          <div
            className={cn(
              "flex min-w-0 flex-wrap items-center gap-2",
              center === undefined && "ml-auto",
            )}
          >
            {right}
          </div>
        )}
      </div>
      {bottom && (
        <div className="mx-auto max-w-7xl border-t border-border/40 px-4 py-2">
          {bottom}
        </div>
      )}
    </div>
  );
}

/**
 * Uniform pill toggle group used everywhere we have a small enum choice
 * (version v1/v2, exec/no-exec, live/theater, cot/no-cot, etc.). Mirrors
 * the look of FHE-Evolve's [V1|V2] today and is the single place that
 * style is defined so all pages match.
 */
export interface PillOption<T extends string> {
  value: T;
  label: React.ReactNode;
  /** Disable + dim this option. Selecting a disabled option is a no-op. */
  disabled?: boolean;
  /** Optional title/tooltip text (native title attr). */
  title?: string;
}

interface PillGroupProps<T extends string> {
  value: T;
  onChange: (value: T) => void;
  options: ReadonlyArray<PillOption<T>>;
  /** Tiny label rendered before the group (e.g. "Mode:"). */
  label?: string;
  /** Disable the entire group. */
  disabled?: boolean;
  className?: string;
}

export function PillGroup<T extends string>({
  value,
  onChange,
  options,
  label,
  disabled,
  className,
}: PillGroupProps<T>) {
  return (
    <div className={cn("inline-flex items-center gap-1.5", className)}>
      {label && (
        <span className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
          {label}
        </span>
      )}
      <div className="inline-flex rounded-md border bg-background p-0.5">
        {options.map((opt) => {
          const isActive = opt.value === value;
          const isDisabled = disabled || opt.disabled;
          return (
            <button
              key={opt.value}
              type="button"
              disabled={isDisabled}
              onClick={() => !isDisabled && onChange(opt.value)}
              title={opt.title}
              className={cn(
                "h-7 rounded-sm px-2.5 text-xs font-medium tracking-tight transition-colors",
                "disabled:cursor-not-allowed disabled:opacity-50",
                isActive
                  ? "bg-primary text-primary-foreground hover:bg-primary/90"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground",
              )}
            >
              {opt.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

/**
 * Standardised reset button rendered on the right side of the toolbar.
 * Clears the page's session state (selected benchmark, messages, etc.)
 * so the user can pick a fresh combo without reloading.
 */
interface ResetButtonProps {
  onClick: () => void;
  /** Hidden + ignored when the page has nothing to reset. */
  visible?: boolean;
  title?: string;
}

export function ResetButton({ onClick, visible = true, title = "Clear and start fresh" }: ResetButtonProps) {
  if (!visible) return null;
  return (
    <Button
      type="button"
      variant="ghost"
      size="sm"
      className="h-7 gap-1.5 px-2 text-xs text-muted-foreground hover:text-foreground"
      onClick={onClick}
      title={title}
    >
      <RotateCcwIcon className="size-3.5" />
      Reset
    </Button>
  );
}
