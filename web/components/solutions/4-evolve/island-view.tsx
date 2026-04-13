"use client";

import * as d3 from "d3";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ShipIcon } from "lucide-react";

interface IslandViewProps {
  islandSizes?: number[];
  activity?: Record<string, number>;
}

const ISLAND_COLORS = d3.schemeCategory10;

export function IslandView({ islandSizes = [], activity }: IslandViewProps) {
  const maxSize = Math.max(1, ...islandSizes);
  return (
    <Card className="h-full">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-medium">
          <ShipIcon className="size-4 text-primary" />
          Islands
        </CardTitle>
      </CardHeader>
      <CardContent className="pt-0">
        <div className="grid grid-cols-4 gap-2 md:grid-cols-8">
          {islandSizes.map((size, i) => {
            const act = activity?.[`island_${i}`] ?? 0;
            const pct = (size / maxSize) * 100;
            return (
              <div key={i} className="flex flex-col items-center gap-1">
                <div className="relative flex h-16 w-full items-end overflow-hidden rounded border bg-muted/30">
                  <div
                    className="w-full transition-all"
                    style={{
                      height: `${pct}%`,
                      backgroundColor: ISLAND_COLORS[i % ISLAND_COLORS.length],
                      opacity: 0.6,
                    }}
                  />
                </div>
                <div className="text-[10px] font-mono text-muted-foreground">
                  i{i}
                </div>
                <div className="font-mono text-xs tabular-nums">{size}</div>
                {activity && (
                  <div className="text-[9px] text-muted-foreground">
                    {act} acts
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}
