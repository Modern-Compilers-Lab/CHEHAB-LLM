"use client";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { GrpoVariant, GrpoVariantReadiness } from "@/lib/api";

interface VariantPickerProps {
  value: GrpoVariant;
  onChange: (v: GrpoVariant) => void;
  /** Only variants the backend reports — disabled ones are omitted. */
  variants: GrpoVariantReadiness[];
  defaultVariant?: GrpoVariant;
  disabled?: boolean;
}

const LABELS: Record<GrpoVariant, string> = {
  cot: "CoT",
  no_cot: "No-CoT",
  cot_v2: "CoT v2",
};

/**
 * Toggle between the GRPO variants the backend has enabled.
 *
 * The server hides disabled variants from ``/api/grpo/status`` so we iterate
 * the reported list rather than a hardcoded set — if the operator turns
 * off ``no_cot`` via ``GRPO_ENABLE_NO_COT=false``, the UI will only render
 * the CoT button and the picker becomes informational.
 */
export function VariantPicker({
  value,
  onChange,
  variants,
  defaultVariant,
  disabled,
}: VariantPickerProps) {
  // Empty state: no variants enabled. Surface the situation instead of a
  // silent empty toggle.
  if (variants.length === 0) {
    return (
      <div className="flex items-center gap-2">
        <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
          Variant
        </span>
        <Badge variant="secondary" className="text-[10px]">
          none enabled
        </Badge>
      </div>
    );
  }

  return (
    <div className="flex items-center gap-2">
      <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
        Variant
      </span>
      <div className="inline-flex rounded-md border bg-background p-0.5">
        {variants.map((v) => {
          const isLoaded = !!v.loaded;
          const isActive = value === v.variant;
          const isDefault = defaultVariant === v.variant;
          return (
            <Button
              key={v.variant}
              type="button"
              size="sm"
              variant="ghost"
              className={cn(
                "h-7 rounded-sm px-2.5 text-xs",
                isActive ? "bg-primary text-primary-foreground hover:bg-primary/90" : "",
                !isLoaded ? "opacity-60" : "",
              )}
              onClick={() => onChange(v.variant)}
              disabled={disabled}
              title={
                isLoaded
                  ? `Model: ${v.model_dir ?? "?"}`
                  : `Not loaded yet. POST /v1/models/load with variant=${v.variant} to load it, or set GRPO_MODEL_DIR_${v.variant.toUpperCase()} and restart.`
              }
            >
              {LABELS[v.variant]}
              {isDefault && (
                <Badge variant="secondary" className="ml-1.5 h-4 px-1 text-[9px] font-medium uppercase">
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
  );
}
