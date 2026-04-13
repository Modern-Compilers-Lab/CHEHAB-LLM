"use client";

import { DnaIcon, WrenchIcon, SparklesIcon, CogIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";

interface Tile {
  title: string;
  prompt: string;
  Icon: typeof SparklesIcon;
}

const TILES: Tile[] = [
  {
    title: "Generate a VecLang expression",
    prompt: "Generate a VecLang expression for a 3x3 matrix multiplication over encrypted vectors.",
    Icon: DnaIcon,
  },
  {
    title: "Find optimal config",
    prompt:
      "Given this VecLang expression, recommend the best optimizer configuration (egraph or RL) and parameters: (Vec (+ ...))",
    Icon: CogIcon,
  },
  {
    title: "Optimize a VecLang expression",
    prompt: "Optimize this VecLang expression to minimize multiplicative depth: (Vec (+ (* o1 c1) (* o2 c2)))",
    Icon: SparklesIcon,
  },
  {
    title: "Generate a DSL specification",
    prompt: "Generate a DSL specification for a homomorphic image blur filter.",
    Icon: WrenchIcon,
  },
];

export function CapabilityTiles({ onPick }: { onPick: (prompt: string) => void }) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-6 p-8 text-center">
      <div>
        <h2 className="mb-1 text-xl font-semibold">What can I help you optimize?</h2>
        <p className="text-sm text-muted-foreground">
          Pick a template below or type your own request. Queries are dispatched to the MCP server.
        </p>
      </div>
      <div className="grid w-full max-w-2xl grid-cols-1 gap-3 sm:grid-cols-2">
        {TILES.map((t) => (
          <Card
            key={t.title}
            onClick={() => onPick(t.prompt)}
            className={cn(
              "cursor-pointer p-4 text-left transition-all hover:border-foreground/30 hover:bg-accent/40",
            )}
          >
            <div className="mb-2 flex items-center gap-2">
              <t.Icon className="size-4 text-primary" />
              <span className="font-medium">{t.title}</span>
            </div>
            <div className="text-xs text-muted-foreground line-clamp-2">{t.prompt}</div>
          </Card>
        ))}
      </div>
    </div>
  );
}
