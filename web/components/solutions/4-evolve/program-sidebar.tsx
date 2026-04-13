"use client";

import { useMemo, useState } from "react";
import { XIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ExpressionDisplay } from "@/components/shared/expression-display";
import { cn } from "@/lib/utils";
import { formatNumber } from "@/lib/format";

export interface ProgramNode {
  id: string;
  code?: string;
  island?: number;
  generation?: number;
  parent_id?: string | null;
  metrics?: Record<string, number | null | undefined>;
  prompts?: Array<{ name: string; content: string }> | null;
  artifacts_json?: string | null;
  metadata?: Record<string, unknown>;
}

interface ProgramSidebarProps {
  program: ProgramNode | null;
  nodes: ProgramNode[];
  isInArchive?: boolean;
  onSelect?: (id: string) => void;
  onClose?: () => void;
}

export function ProgramSidebar({ program, nodes, isInArchive, onSelect, onClose }: ProgramSidebarProps) {
  const [parent, children, clones] = useMemo(() => {
    if (!program) return [null, [], []];
    const parentNode = nodes.find((n) => n.id === program.parent_id) ?? null;
    const childNodes = nodes.filter((n) => n.parent_id === program.id);
    const cloneNodes = program.code
      ? nodes.filter((n) => n.id !== program.id && n.code === program.code)
      : [];
    return [parentNode, childNodes, cloneNodes];
  }, [program, nodes]);

  if (!program) {
    return (
      <Card className="flex h-full items-center justify-center p-8 text-sm text-muted-foreground">
        Click a node in the graph or a row in the list to see its details.
      </Card>
    );
  }

  return (
    <Card className="flex h-full flex-col overflow-hidden">
      <div className="flex items-start justify-between gap-2 border-b px-3 py-2">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs tabular-nums">{program.id.slice(0, 12)}</span>
            {isInArchive && (
              <span className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[9px] font-medium uppercase tracking-wider text-amber-500">
                Archive
              </span>
            )}
          </div>
          <div className="mt-1 text-[11px] text-muted-foreground">
            gen {program.generation ?? "?"} · island {program.island ?? "?"}
          </div>
        </div>
        {onClose && (
          <Button variant="ghost" size="icon" onClick={onClose} className="size-7">
            <XIcon className="size-3.5" />
          </Button>
        )}
      </div>

      <Tabs defaultValue="metrics" className="flex min-h-0 flex-1 flex-col">
        <TabsList className="mx-3 mt-2 grid w-auto grid-cols-4">
          <TabsTrigger value="metrics" className="text-xs">
            Metrics
          </TabsTrigger>
          <TabsTrigger value="code" className="text-xs">
            Code
          </TabsTrigger>
          <TabsTrigger value="prompts" className="text-xs">
            Prompts
          </TabsTrigger>
          <TabsTrigger value="links" className="text-xs">
            Links
          </TabsTrigger>
        </TabsList>

        <TabsContent value="metrics" className="min-h-0 flex-1 overflow-auto p-3">
          <div className="flex flex-col gap-1">
            {program.metrics &&
              Object.entries(program.metrics)
                .filter(([, v]) => typeof v === "number" || typeof v === "object" || v === null)
                .sort(([a], [b]) => a.localeCompare(b))
                .map(([key, value]) => {
                  if (typeof value !== "number") return null;
                  return (
                    <div key={key} className="flex items-center justify-between border-b py-1.5 text-xs">
                      <span className="font-mono text-muted-foreground">{key}</span>
                      <span className="font-mono tabular-nums">{formatNumber(value, 3)}</span>
                    </div>
                  );
                })}
            {program.metrics?.operation_counts && typeof program.metrics.operation_counts === "object" && (
              <div className="mt-3">
                <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                  Operation counts
                </div>
                <div className="flex flex-wrap gap-1">
                  {Object.entries(program.metrics.operation_counts as Record<string, number>).map(([op, n]) => (
                    <span
                      key={op}
                      className="rounded border bg-muted/30 px-2 py-0.5 font-mono text-[10px]"
                    >
                      {op} <span className="text-muted-foreground">{n}</span>
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </TabsContent>

        <TabsContent value="code" className="min-h-0 flex-1 overflow-auto p-3">
          {program.code ? (
            <ExpressionDisplay expression={program.code} wrap />
          ) : (
            <div className="text-xs text-muted-foreground">No code stored for this program.</div>
          )}
        </TabsContent>

        <TabsContent value="prompts" className="min-h-0 flex-1 overflow-auto p-3">
          {program.prompts && program.prompts.length > 0 ? (
            <PromptList prompts={program.prompts} />
          ) : (
            <div className="text-xs text-muted-foreground">No prompts stored for this program.</div>
          )}
        </TabsContent>

        <TabsContent value="links" className="min-h-0 flex-1 overflow-auto p-3">
          <div className="flex flex-col gap-3 text-xs">
            <LinkGroup title="Parent" items={parent ? [parent] : []} onSelect={onSelect} />
            <LinkGroup title={`Children (${children.length})`} items={children} onSelect={onSelect} />
            <LinkGroup title={`Clones (${clones.length})`} items={clones} onSelect={onSelect} />
          </div>
        </TabsContent>
      </Tabs>
    </Card>
  );
}

function PromptList({ prompts }: { prompts: Array<{ name: string; content: string }> }) {
  const [active, setActive] = useState(0);
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap gap-1">
        {prompts.map((p, i) => (
          <button
            key={i}
            onClick={() => setActive(i)}
            className={cn(
              "rounded border bg-background px-2 py-0.5 text-[10px] transition-colors",
              i === active ? "border-primary bg-primary/10 text-primary" : "text-muted-foreground",
            )}
          >
            {p.name}
          </button>
        ))}
      </div>
      <pre className="max-h-[50vh] overflow-auto whitespace-pre-wrap rounded border bg-muted/30 p-3 font-mono text-[11px] leading-relaxed">
        {prompts[active]?.content ?? ""}
      </pre>
    </div>
  );
}

function LinkGroup({
  title,
  items,
  onSelect,
}: {
  title: string;
  items: ProgramNode[];
  onSelect?: (id: string) => void;
}) {
  return (
    <div>
      <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">{title}</div>
      {items.length === 0 ? (
        <div className="text-[11px] text-muted-foreground">none</div>
      ) : (
        <div className="flex flex-col gap-0.5">
          {items.map((it) => (
            <button
              key={it.id}
              onClick={() => onSelect?.(it.id)}
              className="flex items-center justify-between rounded border bg-background px-2 py-1 text-left text-[11px] transition-colors hover:bg-accent"
            >
              <span className="font-mono">{it.id.slice(0, 8)}</span>
              <span className="font-mono text-muted-foreground tabular-nums">
                gen {it.generation ?? "?"} · i{it.island ?? "?"}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
