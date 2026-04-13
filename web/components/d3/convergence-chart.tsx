"use client";

import * as d3 from "d3";
import { useD3 } from "@/lib/hooks/use-d3";
import { cn } from "@/lib/utils";

interface Point {
  iteration: number;
  best_score: number;
}

interface ConvergenceChartProps {
  data: Point[];
  width?: number;
  height?: number;
  bestAt?: number;
  className?: string;
}

export function ConvergenceChart({ data, width = 640, height = 280, bestAt, className }: ConvergenceChartProps) {
  const ref = useD3<SVGSVGElement>(
    (svgEl) => {
      const svg = d3.select(svgEl);
      svg.selectAll("*").remove();
      svg.attr("viewBox", `0 0 ${width} ${height}`);

      if (data.length < 2) return;

      const margin = { top: 16, right: 16, bottom: 28, left: 40 };
      const w = width - margin.left - margin.right;
      const h = height - margin.top - margin.bottom;

      const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

      const x = d3
        .scaleLinear()
        .domain(d3.extent(data, (d) => d.iteration) as [number, number])
        .range([0, w]);

      const y = d3
        .scaleLinear()
        .domain([0, Math.max(100, d3.max(data, (d) => d.best_score) ?? 100)])
        .nice()
        .range([h, 0]);

      g.append("g")
        .attr("transform", `translate(0,${h})`)
        .attr("color", "hsl(var(--muted-foreground))")
        .call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));

      g.append("g")
        .attr("color", "hsl(var(--muted-foreground))")
        .call(d3.axisLeft(y).ticks(5).tickSizeOuter(0));

      g.append("g")
        .attr("color", "hsl(var(--border))")
        .attr("stroke-opacity", 0.3)
        .call(
          d3
            .axisLeft(y)
            .ticks(5)
            .tickSize(-w)
            .tickFormat(() => ""),
        )
        .call((s) => s.select(".domain").remove());

      const line = d3
        .line<Point>()
        .x((d) => x(d.iteration))
        .y((d) => y(d.best_score))
        .curve(d3.curveStepAfter);

      g.append("path")
        .datum(data)
        .attr("fill", "none")
        .attr("stroke", "hsl(var(--primary))")
        .attr("stroke-width", 2)
        .attr("d", line);

      g.append("g")
        .selectAll("circle")
        .data(data)
        .join("circle")
        .attr("cx", (d) => x(d.iteration))
        .attr("cy", (d) => y(d.best_score))
        .attr("r", 2.5)
        .attr("fill", "hsl(var(--primary))");

      if (bestAt != null) {
        g.append("line")
          .attr("x1", x(bestAt))
          .attr("x2", x(bestAt))
          .attr("y1", 0)
          .attr("y2", h)
          .attr("stroke", "hsl(var(--ring))")
          .attr("stroke-dasharray", "3,3")
          .attr("stroke-opacity", 0.5);
      }
    },
    [data, width, height, bestAt],
  );

  return <svg ref={ref} className={cn("h-full w-full", className)} preserveAspectRatio="xMidYMid meet" />;
}
