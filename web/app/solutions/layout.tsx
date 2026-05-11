"use client";

/**
 * Shared layout for all four solution routes. Nests every method's session
 * provider here so that React state (in-flight streams, replay buffers,
 * cached benchmarks, picked variant) survives navigation between method
 * pages. Without this, switching from GRPO to FHE-Evolve unmounts the
 * GrpoSessionProvider and aborts any live run — which is exactly the
 * "persistent runs across method switches" complaint.
 *
 * The providers themselves are cheap to mount (one network fetch each on
 * boot), so it's safe to keep all four alive for the lifetime of the app
 * session. The individual method layouts are now passthrough.
 */

import { McpSessionProvider } from "./1-mcp/context";
import { GrpoSessionProvider } from "./2-grpo/context";
import { AgenticSessionProvider } from "./3-agentic/context";
import { EvolveSessionProvider } from "./4-evolve/context";

export default function SolutionsLayout({ children }: { children: React.ReactNode }) {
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
