"use client";

/**
 * Per-benchmark FHE-Evolve dashboard. Reuses the existing big-dashboard
 * machinery via the ``?single=1`` query param, which hides the
 * sidebar list of all benchmarks and focuses the page on a single
 * pre-selected run. Reached from the FHE-Evolve method page's
 * "Expand: open this run on the dashboard" button.
 *
 * The thin wrapper here just rewrites the URL into the form the existing
 * dashboard understands, then renders it. We avoid duplicating ~400 lines
 * of chart layout by sharing the canonical implementation.
 */
import { Suspense, useEffect } from "react";
import { useParams, useRouter, useSearchParams } from "next/navigation";

export default function PerBenchmarkDashboardPage() {
  return (
    <Suspense fallback={<div className="p-8 text-sm text-muted-foreground">Loading dashboard…</div>}>
      <Redirect />
    </Suspense>
  );
}

function Redirect() {
  const params = useParams<{ benchmark: string }>();
  const sp = useSearchParams();
  const router = useRouter();

  useEffect(() => {
    const bench = decodeURIComponent(params.benchmark ?? "");
    if (!bench) {
      router.replace("/solutions/4-evolve/dashboard");
      return;
    }
    const next = new URLSearchParams();
    next.set("bench", bench);
    next.set("single", "1");
    const v = sp.get("version");
    if (v) next.set("version", v);
    const c = sp.get("config");
    if (c) next.set("config", c);
    router.replace(`/solutions/4-evolve/dashboard?${next.toString()}`);
  }, [params.benchmark, sp, router]);

  return (
    <div className="p-8 text-sm text-muted-foreground">
      Loading dashboard for this benchmark…
    </div>
  );
}
