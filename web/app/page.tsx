import Link from "next/link";
import { ArrowRightIcon } from "lucide-react";

const SOLUTIONS = [
  {
    num: 1,
    href: "/solutions/1-mcp",
    name: "FHE-Assistant",
    desc: "An LLM calls Chehab's MCP tools directly: generate the Chehab DSL, verify a VecLang expression, tune compiler parameters, or rewrite the expression.",
  },
  {
    num: 2,
    href: "/solutions/2-grpo",
    name: "GRPO",
    desc: "A model fine-tuned with Group Relative Policy Optimization learns to pick the right rewriting rule at each step of the TRS loop.",
  },
  {
    num: 3,
    href: "/solutions/3-agentic",
    name: "FHE-Agentic",
    desc: "A Claude-Code agent drives optimization with structured tool calls, compiler feedback, random testing, and SMT equivalence proofs.",
  },
  {
    num: 4,
    href: "/solutions/4-evolve",
    name: "FHE-Evolve",
    desc: "LLM mutations navigate a MAP-Elites archive across islands, balancing exploration and exploitation under quality-diversity objectives.",
  },
];

export default function HomePage() {
  return (
    // Single-viewport layout: hero + 4 cards + compare button all fit in
    // 100vh minus the navbar (4 rem) and footer. No page scroll. Cards are
    // compact rounded panels with a single-line description so the grid
    // stays tight even on smaller laptop screens.
    <div className="flex h-[calc(100vh-7rem)] flex-col">
      <section className="relative overflow-hidden border-b">
        <div
          className="pointer-events-none absolute inset-0 opacity-60"
          style={{
            backgroundImage:
              "radial-gradient(ellipse 80% 50% at 50% -20%, hsl(var(--primary) / 0.15), transparent)",
          }}
        />
        <div className="relative mx-auto max-w-7xl px-4 py-6 sm:py-8">
          <h1 className="mb-1.5 max-w-3xl text-2xl font-semibold leading-[1.1] tracking-tight text-balance sm:text-4xl">
            Optimizing FHE code with{" "}
            <span className="bg-gradient-to-br from-foreground to-foreground/60 bg-clip-text text-transparent">
              Large Language Models
            </span>
          </h1>
          <p className="max-w-2xl text-sm leading-relaxed text-muted-foreground text-balance">
            Four LLM-based approaches to make encrypted computation smaller, faster, and cheaper.
          </p>
        </div>
      </section>

      <section className="flex flex-1 flex-col justify-center">
        <div className="mx-auto w-full max-w-5xl px-6 py-6">
          <div className="grid grid-cols-1 gap-5 md:grid-cols-2 md:gap-6">
            {SOLUTIONS.map((s) => (
              <Link
                key={s.href}
                href={s.href}
                className="group relative block rounded-xl border bg-card px-5 py-4 transition-all duration-200 hover:-translate-y-0.5 hover:border-foreground/40 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <div className="flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <span className="font-mono text-[9px] uppercase tracking-wider text-muted-foreground">
                      0{s.num}
                    </span>
                    <span className="ml-2 text-sm font-semibold tracking-tight">
                      {s.name}
                    </span>
                  </div>
                  <ArrowRightIcon className="size-3.5 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-1 group-hover:text-foreground" />
                </div>
                <p className="mt-1.5 line-clamp-2 text-[11px] leading-snug text-muted-foreground">
                  {s.desc}
                </p>
              </Link>
            ))}
          </div>

          <div className="mt-6 flex justify-center">
            <Link
              href="/compare"
              className="group relative inline-flex items-center gap-1.5 rounded-lg bg-foreground px-4 py-2 text-xs font-medium tracking-tight text-background transition-all duration-200 hover:-translate-y-0.5 hover:bg-foreground/90 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              Compare methods
              <ArrowRightIcon className="size-3.5 transition-transform group-hover:translate-x-1" />
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
