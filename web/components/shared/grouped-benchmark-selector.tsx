"use client";

import { useMemo, useState, useEffect } from "react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { cn } from "@/lib/utils";
import type { BenchmarkSummary } from "@/lib/api";

// Static registry of all known configs per type.
// The config picker always shows these — independent of which results exist.
const BENCHMARK_CONFIGS: Record<string, string[]> = {
  box_blur:                 ["3", "4", "5", "8", "16", "32"],
  cryptonets:               ["default"],  // single fixed benchmark, no slot_count
  discrete_cosin_transform: ["1"],
  dot_product:              ["2", "3", "4", "5", "8", "16", "32"],
  gx_kernel:                ["3", "4", "5", "8", "16", "32"],
  gy_kernel:                ["3", "4", "5", "8", "16", "32"],
  hamming_dist:             ["3", "4", "5", "8", "16", "32"],
  l2_distance:              ["3", "4", "5", "8", "16", "32"],
  lin_reg:                  ["3", "4", "5", "8", "16", "32"],
  matrix_mul:               ["3", "4", "5", "8", "16", "32"],
  max:                      ["3", "4", "5"],
  poly_derivative:          ["1"],
  poly_reg:                 ["3", "4", "5", "8", "16", "32"],
  roberts_cross:            ["3", "4", "5", "8", "16", "32"],
  sobel:                    ["3", "4", "5", "8", "16", "32"],
  sort:                     ["3", "4"],
  tree_poly:                ["50-50-5", "50-50-10", "100-50-5", "100-50-10", "100-100-5", "100-100-10"],
};

// Types that appear in results but should never show in the selector.
// veclang_runtime: not a benchmark — it's the C++ runtime helper library.
// polynomials_coyote: the folder for tree_poly; actual results use tree_*_poly names.
const EXCLUDED_TYPES = new Set(["veclang_runtime", "polynomials_coyote"]);

const TYPE_LABELS: Record<string, string> = {
  box_blur:                 "Box Blur",
  cryptonets:               "CryptoNets",
  discrete_cosin_transform: "Discrete Cosine Transform",
  dot_product:              "Dot Product",
  gx_kernel:                "Sobel Gx Kernel",
  gy_kernel:                "Sobel Gy Kernel",
  hamming_dist:             "Hamming Distance",
  l2_distance:              "L² Distance",
  lin_reg:                  "Linear Regression",
  matrix_mul:               "Matrix Multiply",
  max:                      "Maximum",
  poly_derivative:          "Poly Derivative",
  poly_reg:                 "Polynomial Regression",
  roberts_cross:            "Roberts Cross",
  sobel:                    "Sobel",
  sort:                     "Sort",
  tree_poly:                "Tree Polynomial",
};

const CONFIG_LABEL: Record<string, (key: string) => string> = {
  box_blur:                 (k) => `${k}×${k} kernel`,
  cryptonets:               () => "fixed (28×28 image)",
  discrete_cosin_transform: (k) => `${k} element`,
  dot_product:              (k) => `${k} elements`,
  gx_kernel:                (k) => `${k} channels`,
  gy_kernel:                (k) => `${k} channels`,
  hamming_dist:             (k) => `${k} bits`,
  l2_distance:              (k) => `${k} dimensions`,
  lin_reg:                  (k) => `${k} features`,
  matrix_mul:               (k) => `${k}×${k}`,
  max:                      (k) => `arity ${k}`,
  poly_derivative:          (k) => `${k} term`,
  poly_reg:                 (k) => `${k} terms`,
  roberts_cross:            (k) => `${k} channels`,
  sobel:                    (k) => `${k}×${k} image`,
  sort:                     (k) => `arity ${k}`,
  tree_poly: (k) => {
    const parts = k.split("-");
    if (parts.length === 3) return `${parts[0]} nodes · ${parts[1]} depth · ${parts[2]} vars`;
    return k;
  },
};

type ParsedEntry = { type: string; configKey: string; fullName: string };

function parseBenchmark(name: string): ParsedEntry {
  const treeMatch = name.match(/^tree_([^_]+)_poly$/);
  if (treeMatch) return { type: "tree_poly", configKey: treeMatch[1], fullName: name };
  const numMatch = name.match(/^(.+?)_(\d+)$/);
  if (numMatch) return { type: numMatch[1], configKey: numMatch[2], fullName: name };
  return { type: name, configKey: "", fullName: name };
}

interface ConfigEntry {
  configKey: string;
  fullName: string;
  /** Score from cached result, if any. */
  score: number | null;
}

interface GroupedBenchmarkSelectorProps {
  benchmarks: BenchmarkSummary[];
  value: string | null;
  onChange: (name: string) => void;
  className?: string;
}

export function GroupedBenchmarkSelector({
  benchmarks,
  value,
  onChange,
  className,
}: GroupedBenchmarkSelectorProps) {
  // name → score from cached results (used to show a badge next to configs)
  const scoreMap = useMemo(() => {
    const map = new Map<string, number | null>();
    for (const b of benchmarks) map.set(b.name, b.combined_score ?? null);
    return map;
  }, [benchmarks]);

  // Types that exist only in results (not in the static registry), minus excluded ones
  const extraTypes = useMemo(() => {
    const seen = new Set<string>();
    for (const b of benchmarks) {
      const { type } = parseBenchmark(b.name);
      if (!(type in BENCHMARK_CONFIGS) && !EXCLUDED_TYPES.has(type)) seen.add(type);
    }
    return Array.from(seen).sort();
  }, [benchmarks]);

  const typeList = useMemo(
    () =>
      [...Object.keys(BENCHMARK_CONFIGS), ...extraTypes].sort((a, b) =>
        (TYPE_LABELS[a] ?? a).localeCompare(TYPE_LABELS[b] ?? b),
      ),
    [extraTypes],
  );

  const selectedParsed = useMemo(
    () => (value ? parseBenchmark(value) : null),
    [value],
  );

  const [selectedType, setSelectedType] = useState<string>(selectedParsed?.type ?? "");

  useEffect(() => {
    if (selectedParsed?.type && selectedParsed.type !== selectedType) {
      setSelectedType(selectedParsed.type);
    }
  }, [selectedParsed?.type]); // eslint-disable-line react-hooks/exhaustive-deps

  const configEntries = useMemo((): ConfigEntry[] => {
    if (!selectedType) return [];

    const registeredKeys = BENCHMARK_CONFIGS[selectedType];
    if (registeredKeys) {
      return registeredKeys.map((k) => {
        const fullName =
          k === "default" ? selectedType :
          selectedType === "tree_poly" ? `tree_${k}_poly` :
          `${selectedType}_${k}`;
        return { configKey: k, fullName, score: scoreMap.get(fullName) ?? null };
      });
    }

    // Fall back to results for types not in the registry
    return benchmarks
      .map((b) => parseBenchmark(b.name))
      .filter((p) => p.type === selectedType)
      .map((p) => ({ configKey: p.configKey, fullName: p.fullName, score: scoreMap.get(p.fullName) ?? null }));
  }, [selectedType, scoreMap, benchmarks]);

  const selectedConfig =
    selectedParsed?.type === selectedType && value ? value : null;

  const handleTypeChange = (type: string | null) => {
    if (!type) return;
    setSelectedType(type);
  };

  const handleConfigChange = (name: string | null) => {
    if (name) onChange(name);
  };

  const typeLabel = (t: string) =>
    TYPE_LABELS[t] ?? t.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

  const cfgLabel = (type: string, key: string) =>
    key ? (CONFIG_LABEL[type]?.(key) ?? key) : type;

  const triggerTypeLabel = selectedType ? typeLabel(selectedType) : undefined;
  const triggerConfigLabel =
    selectedConfig && selectedParsed
      ? cfgLabel(selectedParsed.type, selectedParsed.configKey)
      : undefined;

  return (
    <div className={cn("flex items-center gap-2", className)}>
      <Select value={selectedType || null} onValueChange={handleTypeChange}>
        <SelectTrigger className="min-w-0 flex-1">
          <SelectValue placeholder="Benchmark type…">
            {triggerTypeLabel}
          </SelectValue>
        </SelectTrigger>
        <SelectContent>
          {typeList.map((t) => (
            <SelectItem key={t} value={t}>
              {typeLabel(t)}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>

      <Select
        key={selectedType}
        value={selectedConfig}
        onValueChange={handleConfigChange}
        disabled={!selectedType || configEntries.length === 0}
      >
        <SelectTrigger className="w-48">
          <SelectValue placeholder="Config…">
            {triggerConfigLabel}
          </SelectValue>
        </SelectTrigger>
        <SelectContent>
          {configEntries.map((c) => (
            <SelectItem key={c.fullName} value={c.fullName}>
              {cfgLabel(selectedType, c.configKey)}
              {c.score != null && (
                <span className="ml-auto font-mono text-[10px] text-muted-foreground tabular-nums">
                  {c.score.toFixed(1)}
                </span>
              )}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}
