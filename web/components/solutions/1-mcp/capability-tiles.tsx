"use client";

import { DnaIcon, WrenchIcon, SparklesIcon, CogIcon, BookOpenIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { RecentRuns } from "@/components/shared/recent-runs";
import { cn } from "@/lib/utils";

export type FunctionalityId =
  | "generate-dsl"
  | "verify-veclang"
  | "optimize-config"
  | "optimize-llm"
  | "explain-chehab";

export interface Functionality {
  id: FunctionalityId;
  title: string;
  description: string;
  Icon: typeof SparklesIcon;
}

export const FUNCTIONALITIES: Functionality[] = [
  {
    id: "generate-dsl",
    title: "Generate Chehab DSL + verify",
    description: "Compile a named benchmark into the Chehab C++ DSL and confirm the build succeeds.",
    Icon: WrenchIcon,
  },
  {
    id: "verify-veclang",
    title: "Generate VecLang IR + verify",
    description: "Check that a VecLang S-expression parses, resolves head/arity, and is well-formed.",
    Icon: DnaIcon,
  },
  {
    id: "optimize-config",
    title: "Compiler-parameter optimization",
    description: "Agent Loop 1: sweep compiler flags (vectorize, optimization_method, window, cse, etc.) to find the best config.",
    Icon: CogIcon,
  },
  {
    id: "optimize-llm",
    title: "LLM-driven VecLang optimization",
    description: "Agent Loop 2: LLM proposes equivalent rewrites, verified by parse / random testing / SMT, then agentic selection.",
    Icon: SparklesIcon,
  },
  {
    id: "explain-chehab",
    title: "Explain Chehab",
    description:
      "Ask how the pipeline works: benchmarks, compiler flags, VecLang grammar, verification, how to run things. Read-only MCP access; answers only, no code generation.",
    Icon: BookOpenIcon,
  },
];

interface CapabilityTilesProps {
  onPick: (f: Functionality) => void;
}

export function CapabilityTiles({ onPick }: CapabilityTilesProps) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-6 p-8 text-center">
      <div>
        <h2 className="mb-1 text-xl font-semibold">What can I help you with?</h2>
        <p className="text-sm text-muted-foreground">
          Pick a capability. The MCP server and Chehab optimization agent handle the rest.
        </p>
      </div>
      <div className="grid w-full max-w-2xl grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {FUNCTIONALITIES.map((f, i) => (
          <Card
            key={f.id}
            onClick={() => onPick(f)}
            style={{ animationDelay: `${i * 40}ms`, animationFillMode: "both" }}
            className={cn(
              "cursor-pointer p-4 text-left shadow-sm transition-all duration-200",
              "animate-in fade-in slide-in-from-bottom-2 duration-300",
              "hover:-translate-y-0.5 hover:border-foreground/30 hover:bg-accent/40 hover:shadow-md",
            )}
          >
            <div className="mb-2 flex items-center gap-2">
              <f.Icon className="size-4 text-primary" />
              <span className="font-medium">{f.title}</span>
            </div>
            <div className="text-xs text-muted-foreground line-clamp-3">{f.description}</div>
          </Card>
        ))}
      </div>
      <RecentRuns solution="1-mcp" className="w-full max-w-2xl text-left" />
    </div>
  );
}
