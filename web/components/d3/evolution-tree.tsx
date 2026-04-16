"use client";

import * as d3 from "d3";
import { useD3 } from "@/lib/hooks/use-d3";
import { cn } from "@/lib/utils";

export interface EvolutionNode {
  id: string;
  island?: number;
  parent_id?: string | null;
  generation?: number;
  metrics?: Record<string, number | null | undefined>;
}

export interface EvolutionEdge {
  source: string;
  target: string;
}

interface EvolutionTreeProps {
  nodes: EvolutionNode[];
  edges: EvolutionEdge[];
  width?: number;
  height?: number;
  metric?: string;
  selectedId?: string | null;
  onSelect?: (id: string) => void;
  className?: string;
}

const ISLAND_COLORS = d3.schemeCategory10;

type SimNode = EvolutionNode & d3.SimulationNodeDatum;
type SimLink = d3.SimulationLinkDatum<SimNode>;

export function EvolutionTree({
  nodes,
  edges,
  width = 800,
  height = 560,
  metric = "combined_score",
  selectedId,
  onSelect,
  className,
}: EvolutionTreeProps) {
  const ref = useD3<SVGSVGElement>(
    (svgEl) => {
      const svg = d3.select(svgEl);
      svg.selectAll("*").remove();
      svg.attr("viewBox", `0 0 ${width} ${height}`);

      const root = svg.append("g");

      // Metric-based radius scale
      const metricValues = nodes
        .map((n) => (n.metrics && typeof n.metrics[metric] === "number" ? (n.metrics[metric] as number) : null))
        .filter((v): v is number => v != null && !Number.isNaN(v));
      const domain: [number, number] =
        metricValues.length > 0
          ? [Math.min(...metricValues), Math.max(...metricValues)]
          : [0, 1];
      const rScale = d3
        .scaleLinear()
        .domain(domain)
        .range([6, 18])
        .clamp(true);

      const simNodes: SimNode[] = nodes.map((n) => ({ ...n }));
      const byId = new Map(simNodes.map((n) => [n.id, n]));
      const simLinks: SimLink[] = edges
        .map((e) => {
          const s = byId.get(e.source);
          const t = byId.get(e.target);
          if (!s || !t) return null;
          return { source: s, target: t };
        })
        .filter(Boolean) as SimLink[];

      const simulation = d3
        .forceSimulation(simNodes)
        .force("link", d3.forceLink<SimNode, SimLink>(simLinks).id((d) => d.id).distance(70))
        .force("charge", d3.forceManyBody().strength(-180))
        .force("center", d3.forceCenter(width / 2, height / 2))
        .force("collide", d3.forceCollide<SimNode>().radius((d) => rScale(d.metrics?.[metric] as number ?? 0) + 4))
        .alphaDecay(0.04)
        .velocityDecay(0.55);
      // Stop the simulation once it cools so nodes settle instead of jittering forever.
      simulation.on("end", () => simulation.stop());

      const linkSel = root
        .append("g")
        .attr("stroke", "currentColor")
        .attr("stroke-opacity", 0.2)
        .selectAll<SVGLineElement, SimLink>("line")
        .data(simLinks)
        .join("line")
        .attr("stroke-width", 1);

      const nodeSel = root
        .append("g")
        .selectAll<SVGCircleElement, SimNode>("circle")
        .data(simNodes)
        .join("circle")
        .attr("r", (d) => rScale((d.metrics?.[metric] as number) ?? 0))
        .attr("fill", (d) => ISLAND_COLORS[(d.island ?? 0) % ISLAND_COLORS.length])
        .attr("stroke", (d) => (d.id === selectedId ? "hsl(var(--foreground))" : "hsl(var(--background))"))
        .attr("stroke-width", (d) => (d.id === selectedId ? 2.5 : 1))
        .style("cursor", "pointer")
        .on("click", (_, d) => onSelect?.(d.id))
        .call(drag(simulation));

      nodeSel.append("title").text((d) => {
        const score = d.metrics?.[metric];
        return `${d.id.slice(0, 8)}\ngen ${d.generation ?? "?"} · island ${d.island ?? "?"}${
          typeof score === "number" ? `\n${metric}: ${score.toFixed(2)}` : ""
        }`;
      });

      simulation.on("tick", () => {
        linkSel
          .attr("x1", (d) => (d.source as SimNode).x ?? 0)
          .attr("y1", (d) => (d.source as SimNode).y ?? 0)
          .attr("x2", (d) => (d.target as SimNode).x ?? 0)
          .attr("y2", (d) => (d.target as SimNode).y ?? 0);
        nodeSel.attr("cx", (d) => d.x ?? 0).attr("cy", (d) => d.y ?? 0);
      });

      const zoom = d3
        .zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.2, 8])
        .on("zoom", (event) => root.attr("transform", event.transform.toString()));
      svg.call(zoom);

      return () => {
        simulation.stop();
      };
    },
    [JSON.stringify({ n: nodes.length, e: edges.length, metric, selectedId, width, height })],
  );

  return (
    <svg
      ref={ref}
      className={cn("h-full w-full text-foreground", className)}
      preserveAspectRatio="xMidYMid meet"
    />
  );
}

function drag(simulation: d3.Simulation<SimNode, SimLink>) {
  return d3
    .drag<SVGCircleElement, SimNode>()
    .on("start", (event, d) => {
      if (!event.active) simulation.alphaTarget(0.3).restart();
      d.fx = d.x;
      d.fy = d.y;
    })
    .on("drag", (event, d) => {
      d.fx = event.x;
      d.fy = event.y;
    })
    .on("end", (event, d) => {
      if (!event.active) simulation.alphaTarget(0);
      d.fx = null;
      d.fy = null;
    });
}
