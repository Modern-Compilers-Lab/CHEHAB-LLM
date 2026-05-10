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
    <div>
      {/* Hero */}
      <section className="relative overflow-hidden border-b">
        <div
          className="pointer-events-none absolute inset-0 opacity-60"
          style={{
            backgroundImage:
              "radial-gradient(ellipse 80% 50% at 50% -20%, hsl(var(--primary) / 0.15), transparent)",
          }}
        />
        <div className="relative mx-auto max-w-7xl px-4 py-24">
          <h1 className="mb-5 max-w-3xl text-4xl font-semibold leading-[1.1] tracking-tight text-balance sm:text-6xl">
            Optimizing FHE code with{" "}
            <span className="bg-gradient-to-br from-foreground to-foreground/60 bg-clip-text text-transparent">
              Large Language Models
            </span>
          </h1>
          <p className="max-w-2xl text-lg leading-relaxed text-muted-foreground text-balance">
            Four LLM-based approaches to make encrypted computation smaller, faster, and cheaper.
          </p>
        </div>
      </section>

      {/* Four approaches */}
      <section>
        <div className="mx-auto max-w-7xl px-4 py-20">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {SOLUTIONS.map((s) => (
              <Link
                key={s.href}
                href={s.href}
                className="group relative block rounded-2xl border bg-card p-6 transition-all duration-200 hover:-translate-y-0.5 hover:border-foreground/40 hover:shadow-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                      0{s.num}
                    </div>
                    <div className="mt-0.5 text-lg font-semibold tracking-tight">
                      {s.name}
                    </div>
                  </div>
                  <ArrowRightIcon className="size-4 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-1 group-hover:text-foreground" />
                </div>
                <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
                  {s.desc}
                </p>
              </Link>
            ))}
          </div>

          <div className="mt-8 flex justify-center">
            <Link
              href="/compare"
              className="group relative inline-flex items-center gap-2 rounded-2xl bg-foreground px-6 py-4 text-base font-medium tracking-tight text-background transition-all duration-200 hover:-translate-y-0.5 hover:bg-foreground/90 hover:shadow-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              Compare methods
              <ArrowRightIcon className="size-4 transition-transform group-hover:translate-x-1" />
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
