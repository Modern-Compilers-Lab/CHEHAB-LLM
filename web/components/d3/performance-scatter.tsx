"use client";

import * as d3 from "d3";
import { useD3 } from "@/lib/hooks/use-d3";
import { cn } from "@/lib/utils";

const ISLAND_COLORS = d3.schemeCategory10;

export interface ScatterNode {
  id: string;
  island?: number;
  generation?: number;
  metrics?: Record<string, number | null | undefined>;
}

interface PerformanceScatterProps {
  nodes: ScatterNode[];
  metric: string;
  width?: number;
  height?: number;
  highlightedIds?: Set<string>;
  selectedId?: string | null;
  onSelect?: (id: string) => void;
  className?: string;
}

export function PerformanceScatter({
  nodes,
  metric,
  width = 720,
  height = 440,
  highlightedIds,
  selectedId,
  onSelect,
  className,
}: PerformanceScatterProps) {
  const ref = useD3<SVGSVGElement>(
    (svgEl) => {
      const svg = d3.select(svgEl);
      svg.selectAll("*").remove();
      svg.attr("viewBox", `0 0 ${width} ${height}`);

      const margin = { top: 20, right: 20, bottom: 40, left: 56 };
      const w = width - margin.left - margin.right;
      const h = height - margin.top - margin.bottom;
      const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

      const points = nodes.map((n) => ({
        id: n.id,
        island: n.island ?? 0,
        gen: n.generation ?? 0,
        val: typeof n.metrics?.[metric] === "number" ? (n.metrics[metric] as number) : null,
      }));

      const numeric = points.filter((p) => p.val != null) as Array<{ id: string; island: number; gen: number; val: number }>;
      const nan = points.filter((p) => p.val == null);

      const genExtent = d3.extent(points, (p) => p.gen) as [number, number];
      const valExtent =
        numeric.length > 0 ? (d3.extent(numeric, (p) => p.val) as [number, number]) : [0, 1];
      if (valExtent[0] === valExtent[1]) valExtent[1] = valExtent[0] + 1;

      const y = d3.scaleLinear().domain([genExtent[0] ?? 0, genExtent[1] ?? 1]).nice().range([h, 0]);
      const nanBoxWidth = nan.length > 0 ? 48 : 0;
      const x = d3.scaleLinear().domain(valExtent).nice().range([nanBoxWidth + 12, w]);

      // Axes
      g.append("g")
        .attr("transform", `translate(0,${h})`)
        .attr("color", "hsl(var(--muted-foreground))")
        .call(d3.axisBottom(x).ticks(6));

      g.append("g")
        .attr("color", "hsl(var(--muted-foreground))")
        .call(d3.axisLeft(y).ticks(Math.min(genExtent[1] - genExtent[0] + 1, 10)));

      // Grid
      g.append("g")
        .attr("color", "hsl(var(--border))")
        .attr("stroke-opacity", 0.3)
        .call(d3.axisLeft(y).ticks(5).tickSize(-w).tickFormat(() => ""))
        .call((s) => s.select(".domain").remove());

      g.append("text")
        .attr("x", w / 2 + nanBoxWidth / 2)
        .attr("y", h + 32)
        .attr("text-anchor", "middle")
        .attr("fill", "currentColor")
        .attr("opacity", 0.6)
        .attr("font-size", 11)
        .text(metric);
      g.append("text")
        .attr("x", -h / 2)
        .attr("y", -40)
        .attr("transform", "rotate(-90)")
        .attr("text-anchor", "middle")
        .attr("fill", "currentColor")
        .attr("opacity", 0.6)
        .attr("font-size", 11)
        .text("generation");

      // NaN box
      if (nan.length > 0) {
        g.append("rect")
          .attr("x", 0)
          .attr("y", 0)
          .attr("width", nanBoxWidth)
          .attr("height", h)
          .attr("fill", "hsl(var(--muted))")
          .attr("fill-opacity", 0.3)
          .attr("stroke", "hsl(var(--border))")
          .attr("stroke-dasharray", "3,3");
        g.append("text")
          .attr("x", nanBoxWidth / 2)
          .attr("y", 14)
          .attr("text-anchor", "middle")
          .attr("fill", "currentColor")
          .attr("opacity", 0.5)
          .attr("font-size", 10)
          .text("n/a");
      }

      // NaN points (fixed x inside the box, random jitter)
      g.append("g")
        .selectAll("circle")
        .data(nan)
        .join("circle")
        .attr("cx", (_, i) => (nanBoxWidth / 2) + (i % 3 - 1) * 8)
        .attr("cy", (d) => y(d.gen))
        .attr("r", 4)
        .attr("fill", (d) => ISLAND_COLORS[(d.island ?? 0) % ISLAND_COLORS.length])
        .attr("opacity", 0.6)
        .style("cursor", "pointer")
        .on("click", (_, d) => onSelect?.(d.id));

      // Data points
      g.append("g")
        .selectAll("circle")
        .data(numeric)
        .join("circle")
        .attr("cx", (d) => x(d.val))
        .attr("cy", (d) => y(d.gen))
        .attr("r", (d) => (d.id === selectedId ? 7 : highlightedIds?.has(d.id) ? 6 : 4))
        .attr("fill", (d) => ISLAND_COLORS[(d.island ?? 0) % ISLAND_COLORS.length])
        .attr("stroke", (d) =>
          d.id === selectedId
            ? "hsl(var(--foreground))"
            : highlightedIds?.has(d.id)
              ? "hsl(var(--primary))"
              : "hsl(var(--background))",
        )
        .attr("stroke-width", (d) => (d.id === selectedId ? 2.5 : highlightedIds?.has(d.id) ? 2 : 1))
        .attr("opacity", (d) => (highlightedIds && !highlightedIds.has(d.id) && !selectedId ? 0.4 : 0.9))
        .style("cursor", "pointer")
        .on("click", (_, d) => onSelect?.(d.id))
        .append("title")
        .text((d) => `${d.id.slice(0, 8)}\ngen ${d.gen} · island ${d.island}\n${metric}: ${d.val.toFixed(3)}`);
    },
    [nodes, metric, width, height, selectedId, highlightedIds ? Array.from(highlightedIds).join(",") : ""],
  );

  return <svg ref={ref} className={cn("h-full w-full text-foreground", className)} preserveAspectRatio="xMidYMid meet" />;
}
