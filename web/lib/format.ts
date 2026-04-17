export function formatNumber(n: number | null | undefined, digits = 2): string {
  if (n == null || Number.isNaN(n)) return "·";
  if (Math.abs(n) >= 1000) return n.toFixed(0);
  return n.toFixed(digits);
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || Number.isNaN(seconds)) return "·";
  if (seconds < 1) return `${(seconds * 1000).toFixed(0)}ms`;
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds - m * 60);
  if (m < 60) return `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m - h * 60}m`;
}

export function formatDelta(
  before: number | null | undefined,
  after: number | null | undefined,
  { lowerIsBetter = true, digits = 2 }: { lowerIsBetter?: boolean; digits?: number } = {},
): { text: string; sign: "positive" | "negative" | "neutral" } {
  if (before == null || after == null || Number.isNaN(before) || Number.isNaN(after)) {
    return { text: "·", sign: "neutral" };
  }
  const delta = after - before;
  if (delta === 0) return { text: "±0", sign: "neutral" };
  const good = lowerIsBetter ? delta < 0 : delta > 0;
  const sign = delta > 0 ? "+" : "";
  return {
    text: `${sign}${delta.toFixed(digits)}`,
    sign: good ? "positive" : "negative",
  };
}
