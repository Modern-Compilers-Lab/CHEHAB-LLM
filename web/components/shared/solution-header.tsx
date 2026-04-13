"use client";

import Link from "next/link";
import { ArrowLeftIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { cn } from "@/lib/utils";

interface SolutionHeaderProps {
  number: number;
  title: string;
  tagline: string;
  tags?: string[];
  right?: React.ReactNode;
  className?: string;
}

export function SolutionHeader({ number, title, tagline, tags = [], right, className }: SolutionHeaderProps) {
  return (
    <div className={cn("border-b bg-card/50", className)}>
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-3">
        <Link href="/">
          <Button variant="ghost" size="sm" className="gap-1 -ml-2">
            <ArrowLeftIcon className="size-3.5" />
            Back
          </Button>
        </Link>
        <Separator orientation="vertical" className="h-6" />
        <div className="flex items-baseline gap-2">
          <span className="font-mono text-sm text-muted-foreground">0{number}</span>
          <h1 className="text-lg font-semibold">{title}</h1>
        </div>
        <span className="hidden text-sm text-muted-foreground md:inline">{tagline}</span>
        {tags.length > 0 && (
          <div className="hidden gap-1 md:flex">
            {tags.map((t) => (
              <span
                key={t}
                className="rounded-full border bg-background px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider text-muted-foreground"
              >
                {t}
              </span>
            ))}
          </div>
        )}
        {right && <div className="ml-auto flex items-center gap-2">{right}</div>}
      </div>
    </div>
  );
}
