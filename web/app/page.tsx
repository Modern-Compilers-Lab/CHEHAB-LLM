import Link from "next/link";
import {
  ArrowRightIcon,
  ScaleIcon,
  CogIcon,
  NetworkIcon,
  SparklesIcon,
  DnaIcon,
} from "lucide-react";
import { Button } from "@/components/ui/button";

const SOLUTIONS = [
  {
    num: 1,
    href: "/solutions/1-mcp",
    name: "FHE-Assistant",
    paradigm: "Agent",
    desc: "An LLM calls Chehab's MCP tools directly: ask it to generate the Chehab DSL, verify a VecLang expression, tune compiler parameters, or rewrite the expression naively.",
    Icon: CogIcon,
    accent: "text-sky-500",
    ring: "ring-sky-500/30",
  },
  {
    num: 2,
    href: "/solutions/2-grpo",
    name: "GRPO",
    paradigm: "Training",
    desc: "A model fine-tuned with Group Relative Policy Optimization learns to pick the right rewriting rule at each step of the TRS loop.",
    Icon: NetworkIcon,
    accent: "text-violet-500",
    ring: "ring-violet-500/30",
  },
  {
    num: 3,
    href: "/solutions/3-agentic",
    name: "FHE-Agentic",
    paradigm: "Agentic",
    desc: "A Claude-Code agent drives optimization with structured tool calls, compiler feedback, random testing, and SMT equivalence proofs.",
    Icon: SparklesIcon,
    accent: "text-amber-500",
    ring: "ring-amber-500/30",
  },
  {
    num: 4,
    href: "/solutions/4-evolve",
    name: "FHE-Evolve",
    paradigm: "Search",
    desc: "LLM mutations navigate a MAP-Elites archive across islands, balancing exploration and exploitation under quality-diversity objectives.",
    Icon: DnaIcon,
    accent: "text-emerald-500",
    ring: "ring-emerald-500/30",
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
            Fully Homomorphic Encryption lets you compute on encrypted data, but the programs are
            expensive. CHEHAB explores four LLM-based approaches to make them smaller, faster, and
            cheaper, each with a different trade-off between control, speed, and generality.
          </p>
        </div>
      </section>

      {/* Pipeline (connected) */}
      <section className="border-b">
        <div className="mx-auto max-w-7xl px-4 py-16">
          <div className="mb-10 flex items-baseline justify-between gap-4">
            <h2 className="text-xs font-medium uppercase tracking-[0.2em] text-muted-foreground">
              How it works
            </h2>
            <span className="hidden text-xs text-muted-foreground sm:inline">
              a single pipeline
            </span>
          </div>

          <Pipeline />
        </div>
      </section>

      {/* Four approaches */}
      <section>
        <div className="mx-auto max-w-7xl px-4 py-20">
          <div className="mb-10">
            <h2 className="text-xs font-medium uppercase tracking-[0.2em] text-muted-foreground">
              Four solutions
            </h2>
            <p className="mt-3 max-w-2xl text-2xl font-semibold tracking-tight">
              One pipeline, four paradigms for how an LLM drives the optimizer.
            </p>
            <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted-foreground">
              A tool-using{" "}
              <span className="text-foreground">agent</span>, A{" "}
              <span className="text-foreground">trained</span> policy, A fully{" "}
              <span className="text-foreground">agentic</span> controller, and An LLM-guided{" "}
              <span className="text-foreground">search algorithm</span>.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {SOLUTIONS.map((s) => (
              <Link
                key={s.href}
                href={s.href}
                className="group relative block rounded-2xl border bg-card p-6 transition-all duration-200 hover:-translate-y-0.5 hover:border-foreground/40 hover:shadow-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <div className="flex items-start gap-4">
                  <div
                    className={`flex size-12 shrink-0 items-center justify-center rounded-xl bg-muted/40 ring-1 ${s.ring} ${s.accent}`}
                  >
                    <s.Icon className="size-6" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-3">
                      <div>
                        <div className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                          0{s.num} · {s.paradigm}
                        </div>
                        <div className="mt-0.5 text-lg font-semibold tracking-tight">{s.name}</div>
                      </div>
                      <ArrowRightIcon className="size-4 text-muted-foreground transition-transform group-hover:translate-x-1 group-hover:text-foreground" />
                    </div>
                    <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                      {s.desc}
                    </p>
                  </div>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* Compare CTA at the end */}
      <section className="border-t bg-muted/20">
        <div className="mx-auto grid max-w-7xl grid-cols-1 gap-8 px-4 py-16 md:grid-cols-[1fr_auto] md:items-center">
          <div className="flex items-start gap-4">
            <div className="flex size-12 shrink-0 items-center justify-center rounded-xl border bg-background">
              <ScaleIcon className="size-6 text-primary" />
            </div>
            <div>
              <h3 className="text-xl font-semibold tracking-tight">
                Compare all methods on any benchmark
              </h3>
              <p className="mt-1.5 max-w-xl text-sm leading-relaxed text-muted-foreground">
                The four LLM approaches against the <span className="text-foreground">egraph</span>{" "}
                and <span className="text-foreground">RL</span> baselines.
              </p>
            </div>
          </div>
          <Link href="/compare">
            <Button size="lg" className="gap-2">
              Compare methods <ArrowRightIcon className="size-4" />
            </Button>
          </Link>
        </div>
      </section>
    </div>
  );
}

function Pipeline() {
  const steps = [
    {
      num: 1,
      title: "VecLang expression",
      desc: "The user provides a program written in the VecLang IR.",
    },
    {
      num: 2,
      title: "Choose an approach",
      desc: "MCP, GRPO, FHE-Agentic, or FHE-Evolve. Each takes a different route.",
    },
    {
      num: 3,
      title: "Optimized output",
      desc: "A semantically equivalent, faster FHE program.",
    },
  ];

  return (
    <div className="relative">
      {/* horizontal connecting line, visible on md+ */}
      <div
        aria-hidden="true"
        className="absolute left-0 right-0 top-[26px] hidden h-px bg-gradient-to-r from-transparent via-border to-transparent md:block"
      />
      <ol className="grid grid-cols-1 gap-6 md:grid-cols-3">
        {steps.map((s, i) => (
          <li key={s.num} className="relative flex flex-col items-center text-center">
            <div className="relative z-10 flex size-[52px] items-center justify-center rounded-full border bg-card shadow-sm">
              <span className="font-mono text-sm font-semibold tabular-nums">
                {String(s.num).padStart(2, "0")}
              </span>
            </div>
            <div className="mt-4 text-base font-medium tracking-tight">{s.title}</div>
            <div className="mt-1 max-w-xs text-sm leading-relaxed text-muted-foreground">
              {s.desc}
            </div>
            {/* chevron between steps (mobile only) */}
            {i < steps.length - 1 && (
              <div className="mt-4 text-muted-foreground md:hidden">
                <ArrowRightIcon className="rotate-90" />
              </div>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
