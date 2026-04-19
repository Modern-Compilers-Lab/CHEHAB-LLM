"use client";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { GrpoVariant, GrpoVariantReadiness } from "@/lib/api";

interface VariantPickerProps {
  value: GrpoVariant;
  onChange: (v: GrpoVariant) => void;
  variants: GrpoVariantReadiness[];
  defaultVariant?: GrpoVariant;
  disabled?: boolean;
}

/**
 * Toggle between the two GRPO model variants loaded on the backend.
 * Disabled options render as greyed-out to make it obvious which
 * checkpoint is live — clicking one that isn't loaded shows a tooltip
 * explaining how to load it.
 */
export function VariantPicker({
  value,
  onChange,
  variants,
  defaultVariant,
  disabled,
}: VariantPickerProps) {
  const byVariant = new Map(variants.map((v) => [v.variant, v] as const));
  const options: Array<{ key: GrpoVariant; label: string }> = [
    { key: "cot", label: "CoT" },
    { key: "no_cot", label: "No-CoT" },
  ];

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center gap-2">
        <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
          Variant
        </span>
        <div className="inline-flex rounded-md border bg-background p-0.5">
          {options.map((opt) => {
            const info = byVariant.get(opt.key);
            const isLoaded = !!info?.loaded;
            const isActive = value === opt.key;
            const isDefault = defaultVariant === opt.key;
            return (
              <Button
                key={opt.key}
                type="button"
                size="sm"
                variant="ghost"
                className={cn(
                  "h-7 rounded-sm px-2.5 text-xs",
                  isActive ? "bg-primary text-primary-foreground hover:bg-primary/90" : "",
                  !isLoaded ? "opacity-50" : "",
                )}
                onClick={() => onChange(opt.key)}
                disabled={disabled}
                title={
                  isLoaded
                    ? `Model: ${info?.model_dir ?? "?"}`
                    : `Not loaded. Set GRPO_MODEL_DIR_${opt.key.toUpperCase()} in the SLURM config, or POST /v1/models/load.`
                }
              >
                {opt.label}
                {isDefault && (
                  <Badge
                    variant="secondary"
                    className="ml-1.5 h-4 px-1 text-[9px] font-medium uppercase"
                  >
                    default
                  </Badge>
                )}
                <span
                  className={cn(
                    "ml-1.5 inline-block h-1.5 w-1.5 rounded-full",
                    isLoaded ? "bg-emerald-500" : "bg-muted-foreground/40",
                  )}
                  aria-hidden
                />
              </Button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
