"use client";

import { useState } from "react";
import { BrainIcon, ChevronRightIcon } from "lucide-react";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";

interface ThinkBlockProps {
  content: string;
  defaultOpen?: boolean;
  title?: string;
  className?: string;
  typingDone?: boolean;
}

export function ThinkBlock({
  content,
  defaultOpen = true,
  title = "Reasoning",
  className,
  typingDone = true,
}: ThinkBlockProps) {
  const [open, setOpen] = useState(defaultOpen);
  const cleaned = content.replace(/<\/?think>/g, "").trim();

  return (
    <Collapsible open={open} onOpenChange={setOpen} className={cn("rounded-md border bg-muted/30", className)}>
      <CollapsibleTrigger className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-muted-foreground hover:bg-muted/50">
        <ChevronRightIcon className={cn("size-3 transition-transform", open && "rotate-90")} />
        <BrainIcon className="size-3.5 text-primary" />
        <span>{title}</span>
        {!typingDone && (
          <span className="ml-auto size-1.5 animate-pulse rounded-full bg-primary" />
        )}
      </CollapsibleTrigger>
      <CollapsibleContent className="border-t px-3 py-2 text-sm leading-relaxed text-muted-foreground">
        <div className="whitespace-pre-wrap">{cleaned}</div>
      </CollapsibleContent>
    </Collapsible>
  );
}
