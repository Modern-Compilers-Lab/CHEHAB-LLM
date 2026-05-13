"use client";

import { McpSessionProvider } from "@/app/solutions/1-mcp/context";
import { GrpoSessionProvider } from "@/app/solutions/2-grpo/context";
import { AgenticSessionProvider } from "@/app/solutions/3-agentic/context";
import { EvolveSessionProvider } from "@/app/solutions/4-evolve/context";

/** Wraps all four solution session providers at the root layout level so
 *  in-flight streams survive navigation to any page (including /compare,
 *  /history, etc.) without being aborted by a layout unmount. */
export function SessionProviders({ children }: { children: React.ReactNode }) {
  return (
    <McpSessionProvider>
      <GrpoSessionProvider>
        <AgenticSessionProvider>
          <EvolveSessionProvider>{children}</EvolveSessionProvider>
        </AgenticSessionProvider>
      </GrpoSessionProvider>
    </McpSessionProvider>
  );
}
