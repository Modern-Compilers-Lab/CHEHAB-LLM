"use client";

import { SendHorizonalIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

interface ExpressionInputProps {
  value: string;
  onChange: (v: string) => void;
  onSubmit: () => void;
  disabled?: boolean;
  placeholder?: string;
  className?: string;
}

export function ExpressionInput({
  value,
  onChange,
  onSubmit,
  disabled,
  placeholder = "Paste a VecLang expression, e.g. (Vec (+ (* o3 …)))",
  className,
}: ExpressionInputProps) {
  return (
    <div className={cn("flex items-end gap-2", className)}>
      <Textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        rows={3}
        className="font-mono text-xs resize-none"
        disabled={disabled}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
            e.preventDefault();
            onSubmit();
          }
        }}
      />
      <Button onClick={onSubmit} disabled={disabled || !value.trim()} className="gap-1">
        <SendHorizonalIcon className="size-4" />
        Run
      </Button>
    </div>
  );
}
