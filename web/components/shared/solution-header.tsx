"use client";

import Link from "next/link";
import { ArrowLeftIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface SolutionHeaderProps {
  number: number;
  title: string;
  tagline: string;
  /** Kept for API compatibility — no longer rendered. */
  tags?: string[];
  right?: React.ReactNode;
  className?: string;
}

export function SolutionHeader({ number, title, tagline, right, className }: SolutionHeaderProps) {
  return (
    <div className={cn("border-b", className)}>
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-4 gap-y-2 px-4 py-4">
        <Link href="/">
          <Button variant="ghost" size="sm" className="-ml-2 h-7 gap-1 text-muted-foreground hover:text-foreground">
            <ArrowLeftIcon className="size-3.5" />
            Back
          </Button>
        </Link>

        <div className="flex items-baseline gap-3">
          <span className="font-mono text-xs text-muted-foreground tabular-nums">
            {String(number).padStart(2, "0")}
          </span>
          <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
          <span className="hidden text-sm text-muted-foreground md:inline">{tagline}</span>
        </div>

        {right && <div className="ml-auto flex flex-wrap items-center gap-2">{right}</div>}
      </div>
    </div>
  );
}
