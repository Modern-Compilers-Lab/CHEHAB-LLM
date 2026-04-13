"use client";

import * as d3 from "d3";
import { useD3 } from "@/lib/hooks/use-d3";
import { cn } from "@/lib/utils";

interface MapElitesGridProps {
  nodes: Array<{
    id: string;
    island?: number;
    complexity?: number;
    diversity?: number;
    metrics?: Record<string, number | null | undefined>;
  }>;
  width?: number;
  height?: number;
  xKey?: string;
  yKey?: string;
  metric?: string;
  className?: string;
}

export function MapElitesGrid({
  nodes,
  width = 520,
  height = 380,
  xKey = "raw_mul_depth",
  yKey = "raw_total_ops",
  metric = "combined_score",
  className,
}: MapElitesGridProps) {
  const ref = useD3<SVGSVGElement>(
    (svgEl) => {
      const svg = d3.select(svgEl);
      svg.selectAll("*").remove();
      svg.attr("viewBox", `0 0 ${width} ${height}`);

      const items = nodes
        .map((n) => ({
          id: n.id,
          island: n.island ?? 0,
          x: Number(n.metrics?.[xKey]),
          y: Number(n.metrics?.[yKey]),
          score: Number(n.metrics?.[metric]),
        }))
        .filter((n) => Number.isFinite(n.x) && Number.isFinite(n.y));

      if (items.length === 0) {
        svg
          .append("text")
          .attr("x", width / 2)
          .attr("y", height / 2)
          .attr("text-anchor", "middle")
          .attr("fill", "currentColor")
          .attr("opacity", 0.4)
          .text("No archive data");
        return;
      }

      const margin = { top: 16, right: 16, bottom: 36, left: 48 };
      const w = width - margin.left - margin.right;
      const h = height - margin.top - margin.bottom;
      const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

      const x = d3.scaleLinear().domain(d3.extent(items, (d) => d.x) as [number, number]).nice().range([0, w]);
      const y = d3.scaleLinear().domain(d3.extent(items, (d) => d.y) as [number, number]).nice().range([h, 0]);
      const color = d3
        .scaleSequential(d3.interpolateViridis)
        .domain(d3.extent(items, (d) => d.score) as [number, number]);

      g.append("g")
        .attr("transform", `translate(0,${h})`)
        .attr("color", "hsl(var(--muted-foreground))")
        .call(d3.axisBottom(x).ticks(6));
      g.append("g")
        .attr("color", "hsl(var(--muted-foreground))")
        .call(d3.axisLeft(y).ticks(6));

      g.append("text")
        .attr("x", w / 2)
        .attr("y", h + 28)
        .attr("text-anchor", "middle")
        .attr("fill", "currentColor")
        .attr("opacity", 0.6)
        .attr("font-size", 11)
        .text(xKey);
      g.append("text")
        .attr("x", -h / 2)
        .attr("y", -34)
        .attr("transform", "rotate(-90)")
        .attr("text-anchor", "middle")
        .attr("fill", "currentColor")
        .attr("opacity", 0.6)
        .attr("font-size", 11)
        .text(yKey);

      g.append("g")
        .selectAll("circle")
        .data(items)
        .join("circle")
        .attr("cx", (d) => x(d.x))
        .attr("cy", (d) => y(d.y))
        .attr("r", 5)
        .attr("fill", (d) => (Number.isFinite(d.score) ? color(d.score) : "hsl(var(--muted))"))
        .attr("stroke", "hsl(var(--background))")
        .attr("stroke-width", 1)
        .append("title")
        .text(
          (d) =>
            `${d.id.slice(0, 8)}\nisland ${d.island}\n${xKey}: ${d.x}\n${yKey}: ${d.y}\n${metric}: ${Number.isFinite(d.score) ? d.score.toFixed(2) : "·"}`,
        );
    },
    [nodes, width, height, xKey, yKey, metric],
  );

  return <svg ref={ref} className={cn("h-full w-full text-foreground", className)} preserveAspectRatio="xMidYMid meet" />;
}
