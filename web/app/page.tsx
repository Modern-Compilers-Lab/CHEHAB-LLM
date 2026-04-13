import Link from "next/link";
import {
  ZapIcon,
  CogIcon,
  NetworkIcon,
  DnaIcon,
  ArrowRightIcon,
  FilmIcon,
  ScaleIcon,
  SparklesIcon,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

const SOLUTIONS = [
  {
    num: 1,
    href: "/solutions/1-mcp",
    name: "MCP + LLM",
    desc: "Ask an LLM to optimize your FHE code via the Model Context Protocol.",
    tags: ["Real-time", "Interactive", "Non-TRS"],
    Icon: CogIcon,
    accent: "from-sky-500/20 to-sky-500/5 text-sky-500",
    mode: "live" as const,
  },
  {
    num: 2,
    href: "/solutions/2-grpo",
    name: "GRPO Model",
    desc: "A fine-tuned model picks rewriting rules step by step in a guided loop.",
    tags: ["Real-time", "TRS-based", "Live + Theater"],
    Icon: NetworkIcon,
    accent: "from-violet-500/20 to-violet-500/5 text-violet-500",
    mode: "live" as const,
  },
  {
    num: 3,
    href: "/solutions/3-agentic",
    name: "FHE-Agentic",
    desc: "Claude Code optimizes with compiler feedback and SMT verification.",
    tags: ["Theater", "Verification", "Non-TRS"],
    Icon: SparklesIcon,
    accent: "from-amber-500/20 to-amber-500/5 text-amber-500",
    mode: "replay" as const,
  },
  {
    num: 4,
    href: "/solutions/4-evolve",
    name: "FHE-Evolve",
    desc: "Evolutionary search with MAP-Elites and islands, guided by multiple LLMs.",
    tags: ["Theater", "MAP-Elites", "Non-TRS"],
    Icon: DnaIcon,
    accent: "from-emerald-500/20 to-emerald-500/5 text-emerald-500",
    mode: "replay" as const,
  },
];

export default function HomePage() {
  return (
    <div>
      <section className="relative overflow-hidden border-b">
        <div
          className="pointer-events-none absolute inset-0 opacity-60"
          style={{
            backgroundImage:
              "radial-gradient(ellipse 80% 50% at 50% -20%, hsl(var(--primary) / 0.15), transparent)",
          }}
        />
        <div className="relative mx-auto max-w-7xl px-4 py-24">
          <div className="mb-5 inline-flex items-center gap-2 rounded-full border bg-background/60 px-3 py-1 text-xs font-medium backdrop-blur">
            <span className="size-1.5 rounded-full bg-emerald-500" />
            <span className="text-muted-foreground">Final year project</span>
            <span className="opacity-30">·</span>
            <span className="text-muted-foreground">VecLang IR</span>
            <span className="opacity-30">·</span>
            <span className="text-muted-foreground">FHE compiler</span>
          </div>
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
          <div className="mt-9 flex flex-wrap gap-3">
            <Link href="/compare">
              <Button size="lg" className="gap-2">
                Compare all methods <ArrowRightIcon className="size-4" />
              </Button>
            </Link>
            <Link href="/solutions/4-evolve/dashboard">
              <Button size="lg" variant="outline" className="gap-2">
                Open dashboard
              </Button>
            </Link>
          </div>
        </div>
      </section>

      <section className="border-b">
        <div className="mx-auto max-w-7xl px-4 py-16">
          <div className="mb-8 flex items-baseline justify-between gap-4">
            <h2 className="text-xs font-medium uppercase tracking-[0.2em] text-muted-foreground">
              How it works
            </h2>
            <span className="hidden text-xs text-muted-foreground sm:inline">three steps</span>
          </div>
          <ol className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <PipelineStep num={1} title="VecLang expression" desc="The user provides a program written in the VecLang IR." />
            <PipelineStep
              num={2}
              title="Choose an approach"
              desc="MCP, GRPO, FHE-Agentic, or FHE-Evolve. Each takes a different route."
            />
            <PipelineStep num={3} title="Optimized output" desc="A semantically equivalent, faster FHE program." />
          </ol>
        </div>
      </section>

      <section>
        <div className="mx-auto max-w-7xl px-4 py-20">
          <div className="mb-10 flex items-baseline justify-between gap-4">
            <div>
              <h2 className="text-xs font-medium uppercase tracking-[0.2em] text-muted-foreground">
                Four approaches
              </h2>
              <p className="mt-3 text-2xl font-semibold tracking-tight">
                Each solution showcases its internals.
              </p>
              <p className="mt-1 text-sm text-muted-foreground">This is not a black box.</p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {SOLUTIONS.map((s) => (
              <Link
                key={s.href}
                href={s.href}
                className="group relative block focus-visible:outline-none"
              >
                <Card className="flex h-full flex-col overflow-hidden transition-all duration-200 group-hover:border-foreground/30 group-hover:shadow-lg group-focus-visible:ring-2 group-focus-visible:ring-ring">
                  <div
                    className={`pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r ${s.accent}`}
                  />
                  <CardHeader className="pb-4">
                    <div className="flex items-start justify-between gap-4">
                      <div className="flex items-start gap-3">
                        <div
                          className={`flex size-10 items-center justify-center rounded-lg bg-gradient-to-br ${s.accent}`}
                        >
                          <s.Icon className="size-5" />
                        </div>
                        <div>
                          <div className="mb-0.5 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                            Solution 0{s.num}
                          </div>
                          <CardTitle className="text-lg">{s.name}</CardTitle>
                        </div>
                      </div>
                      <Badge variant="outline" className="gap-1 text-[10px] font-normal">
                        {s.mode === "live" ? <ZapIcon className="size-3" /> : <FilmIcon className="size-3" />}
                        {s.mode === "live" ? "Live" : "Theater"}
                      </Badge>
                    </div>
                    <CardDescription className="mt-3 leading-relaxed">{s.desc}</CardDescription>
                  </CardHeader>
                  <CardContent className="mt-auto pb-4">
                    <div className="flex flex-wrap gap-1.5">
                      {s.tags.map((t) => (
                        <span
                          key={t}
                          className="rounded-full border bg-background px-2 py-0.5 text-[10px] text-muted-foreground"
                        >
                          {t}
                        </span>
                      ))}
                    </div>
                  </CardContent>
                  <CardFooter className="pt-0">
                    <div className="flex w-full items-center justify-between text-sm font-medium text-muted-foreground transition-colors group-hover:text-foreground">
                      <span>Try it</span>
                      <ArrowRightIcon className="size-4 transition-transform group-hover:translate-x-1" />
                    </div>
                  </CardFooter>
                </Card>
              </Link>
            ))}
          </div>
        </div>
      </section>

      <section className="border-t bg-muted/20">
        <div className="mx-auto grid max-w-7xl grid-cols-1 gap-8 px-4 py-16 md:grid-cols-[1fr_auto] md:items-center">
          <div className="flex items-start gap-4">
            <div className="flex size-12 shrink-0 items-center justify-center rounded-xl border bg-background">
              <ScaleIcon className="size-6 text-primary" />
            </div>
            <div>
              <h3 className="text-xl font-semibold tracking-tight">Compare all six methods side by side</h3>
              <p className="mt-1.5 max-w-xl text-sm leading-relaxed text-muted-foreground">
                The four LLM approaches against the <span className="text-foreground">egraph</span> and{" "}
                <span className="text-foreground">RL</span> baselines, on any benchmark.
              </p>
            </div>
          </div>
          <Link href="/compare">
            <Button size="lg" className="gap-2">
              Open comparison <ArrowRightIcon className="size-4" />
            </Button>
          </Link>
        </div>
      </section>
    </div>
  );
}

function PipelineStep({ num, title, desc }: { num: number; title: string; desc: string }) {
  return (
    <li className="group relative flex flex-col gap-2 rounded-xl border bg-card p-6 transition-colors hover:border-foreground/20">
      <div className="flex items-center gap-2">
        <span className="font-mono text-xs text-muted-foreground tabular-nums">
          {String(num).padStart(2, "0")}
        </span>
        <span className="h-px flex-1 bg-border" />
      </div>
      <div className="mt-1 text-base font-medium leading-tight">{title}</div>
      <div className="text-sm leading-relaxed text-muted-foreground">{desc}</div>
    </li>
  );
}
