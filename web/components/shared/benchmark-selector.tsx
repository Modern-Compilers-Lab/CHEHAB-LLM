"use client";

import { useMemo, useState } from "react";
import { CheckIcon, ChevronsUpDownIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { cn } from "@/lib/utils";
import type { BenchmarkSummary } from "@/lib/api";

interface BenchmarkSelectorProps {
  benchmarks: BenchmarkSummary[];
  value: string | null;
  onChange: (name: string) => void;
  placeholder?: string;
  className?: string;
}

export function BenchmarkSelector({
  benchmarks,
  value,
  onChange,
  placeholder = "Select benchmark…",
  className,
}: BenchmarkSelectorProps) {
  const [open, setOpen] = useState(false);
  const selected = useMemo(
    () => benchmarks.find((b) => b.name === value) ?? null,
    [benchmarks, value],
  );

  return (
    <div className={cn("relative", className)}>
      <Button
        variant="outline"
        role="combobox"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="w-full justify-between"
      >
        <span className={cn(!selected && "text-muted-foreground")}>
          {selected ? selected.name : placeholder}
        </span>
        <ChevronsUpDownIcon className="size-4 opacity-50" data-icon="inline-end" />
      </Button>
      {open && (
        <div className="absolute z-50 mt-1 w-full rounded-md border bg-popover text-popover-foreground shadow-md">
          <Command>
            <CommandInput placeholder="Search benchmarks…" />
            <CommandList>
              <CommandEmpty>No benchmarks found.</CommandEmpty>
              <CommandGroup>
                {benchmarks.map((b) => (
                  <CommandItem
                    key={b.name}
                    value={b.name}
                    onSelect={() => {
                      onChange(b.name);
                      setOpen(false);
                    }}
                    className="flex items-center justify-between gap-2"
                  >
                    <span className="flex items-center gap-2">
                      <CheckIcon
                        className={cn("size-3.5", value === b.name ? "opacity-100" : "opacity-0")}
                      />
                      {b.name}
                    </span>
                    {b.combined_score != null && (
                      <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
                        {b.combined_score.toFixed(1)}
                      </span>
                    )}
                  </CommandItem>
                ))}
              </CommandGroup>
            </CommandList>
          </Command>
        </div>
      )}
    </div>
  );
}
