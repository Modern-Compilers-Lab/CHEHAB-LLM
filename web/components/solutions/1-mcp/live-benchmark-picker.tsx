"use client";

import { useEffect, useMemo } from "react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { cn } from "@/lib/utils";

/**
 * Type → list of config slot_counts that are meaningful for the live
 * compile_benchmark MCP tool. The label callback turns the raw int into a
 * human-readable description matching what the .cpp expects (e.g. box_blur
 * uses slot_count as the kernel side, so 3 → "3×3 kernel").
 */
interface BenchConfigEntry {
  /** Value passed through as `slot_count` to the backend. */
  slotCount: number;
  /** Display label. */
  label: string;
}

interface BenchTypeMeta {
  label: string;
  configs: BenchConfigEntry[];
}

const SQUARE_KERNEL_CONFIGS: BenchConfigEntry[] = [3, 4, 5, 8].map((n) => ({
  slotCount: n,
  label: `${n}×${n} kernel`,
}));

const SQUARE_IMAGE_CONFIGS: BenchConfigEntry[] = [3, 4, 5, 8].map((n) => ({
  slotCount: n,
  label: `${n}×${n} image`,
}));

const VECTOR_CONFIGS = (unit: string): BenchConfigEntry[] =>
  [2, 3, 4, 5, 8, 16, 32].map((n) => ({ slotCount: n, label: `${n} ${unit}` }));

const ARITY_CONFIGS = (max: number): BenchConfigEntry[] =>
  Array.from({ length: max - 1 }, (_, i) => i + 2).map((n) => ({
    slotCount: n,
    label: `arity ${n}`,
  }));

const SCALAR_CONFIGS: BenchConfigEntry[] = [
  { slotCount: 1, label: "scalar (slot_count=1)" },
  { slotCount: 4, label: "packed · 4 slots" },
  { slotCount: 8, label: "packed · 8 slots" },
  { slotCount: 16, label: "packed · 16 slots" },
];

const REGISTRY: Record<string, BenchTypeMeta> = {
  box_blur: { label: "Box Blur", configs: SQUARE_KERNEL_CONFIGS },
  covariance_numerator: {
    label: "Covariance Numerator",
    configs: SCALAR_CONFIGS,
  },
  cryptonets: {
    label: "CryptoNets",
    configs: [{ slotCount: 1, label: "fixed (28×28 image)" }],
  },
  discrete_cosin_transform: {
    label: "Discrete Cosine Transform",
    configs: [
      { slotCount: 1, label: "1 element" },
      { slotCount: 4, label: "4 elements" },
      { slotCount: 8, label: "8 elements" },
    ],
  },
  dot_product: { label: "Dot Product", configs: VECTOR_CONFIGS("elements") },
  fc_poly_relu: {
    label: "FC + Polynomial ReLU",
    configs: SCALAR_CONFIGS,
  },
  gx_kernel: { label: "Sobel Gx Kernel", configs: SQUARE_KERNEL_CONFIGS },
  gy_kernel: { label: "Sobel Gy Kernel", configs: SQUARE_KERNEL_CONFIGS },
  hamming_dist: { label: "Hamming Distance", configs: VECTOR_CONFIGS("bits") },
  harris_response: {
    label: "Harris Response",
    configs: SCALAR_CONFIGS,
  },
  l2_distance: { label: "L² Distance", configs: VECTOR_CONFIGS("dimensions") },
  lin_reg: { label: "Linear Regression", configs: VECTOR_CONFIGS("features") },
  matrix_mul: {
    label: "Matrix Multiply",
    configs: [3, 4, 5, 8].map((n) => ({ slotCount: n, label: `${n}×${n}` })),
  },
  max: { label: "Maximum", configs: ARITY_CONFIGS(5) },
  poly_derivative: {
    label: "Poly Derivative",
    configs: [{ slotCount: 1, label: "1 term" }],
  },
  poly_reg: {
    label: "Polynomial Regression",
    configs: VECTOR_CONFIGS("terms"),
  },
  roberts_cross: {
    label: "Roberts Cross",
    configs: SQUARE_KERNEL_CONFIGS,
  },
  single_conv_layer: {
    label: "Single Conv Layer",
    configs: SCALAR_CONFIGS,
  },
  sobel: { label: "Sobel", configs: SQUARE_IMAGE_CONFIGS },
  sort: { label: "Sort", configs: ARITY_CONFIGS(5) },
  variance_numerator: {
    label: "Variance Numerator",
    configs: SCALAR_CONFIGS,
  },
};

// Live-listing names that should never be exposed as runnable benchmarks.
const EXCLUDED = new Set(["polynomials_coyote", "veclang_runtime"]);

function humanise(name: string): string {
  return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

interface LiveBenchmarkPickerProps {
  /** Live benchmark type names (from `/api/agent/list-benchmarks`). */
  available: string[];
  /** Currently selected benchmark type, or null. */
  type: string | null;
  /** Currently selected slot_count, or null. */
  slotCount: number | null;
  onChange: (type: string, slotCount: number) => void;
  className?: string;
}

export function LiveBenchmarkPicker({
  available,
  type,
  slotCount,
  onChange,
  className,
}: LiveBenchmarkPickerProps) {
  const typeList = useMemo(
    () =>
      available
        .filter((t) => !EXCLUDED.has(t))
        .sort((a, b) => (REGISTRY[a]?.label ?? a).localeCompare(REGISTRY[b]?.label ?? b)),
    [available],
  );

  const meta: BenchTypeMeta | undefined = type ? REGISTRY[type] : undefined;
  const configs: BenchConfigEntry[] = meta?.configs ?? [
    { slotCount: 1, label: "default (slot_count=1)" },
  ];

  // Keep the selected config valid: when the type changes (or initial mount),
  // snap to the first config so the user can submit immediately.
  useEffect(() => {
    if (!type) return;
    const valid = configs.some((c) => c.slotCount === slotCount);
    if (!valid && configs.length > 0) {
      onChange(type, configs[0].slotCount);
    }
    // We intentionally exclude `onChange` and `configs` (recomputed each render)
    // — only react when the type changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [type]);

  return (
    <div className={cn("flex items-center gap-2", className)}>
      <Select
        value={type}
        onValueChange={(v) => {
          if (!v) return;
          const first = REGISTRY[v]?.configs?.[0]?.slotCount ?? 1;
          onChange(v, first);
        }}
      >
        <SelectTrigger className="min-w-0 flex-1">
          <SelectValue placeholder="Benchmark type…">
            {type ? (REGISTRY[type]?.label ?? humanise(type)) : undefined}
          </SelectValue>
        </SelectTrigger>
        <SelectContent>
          {typeList.map((t) => (
            <SelectItem key={t} value={t}>
              {REGISTRY[t]?.label ?? humanise(t)}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>

      <Select
        key={type ?? "no-type"}
        value={slotCount != null ? String(slotCount) : null}
        onValueChange={(v) => {
          if (!v || !type) return;
          const n = parseInt(v, 10);
          if (!Number.isNaN(n)) onChange(type, n);
        }}
        disabled={!type || configs.length <= 1}
      >
        <SelectTrigger className="w-52">
          <SelectValue placeholder="Config…">
            {slotCount != null
              ? configs.find((c) => c.slotCount === slotCount)?.label
              : undefined}
          </SelectValue>
        </SelectTrigger>
        <SelectContent>
          {configs.map((c) => (
            <SelectItem key={c.slotCount} value={String(c.slotCount)}>
              {c.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}
