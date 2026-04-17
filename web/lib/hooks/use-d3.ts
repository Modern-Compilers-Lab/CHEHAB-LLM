"use client";

import { useEffect, useRef } from "react";

export function useD3<T extends SVGElement | HTMLDivElement = SVGSVGElement>(
  render: (el: T) => void | (() => void),
  deps: React.DependencyList,
) {
  const ref = useRef<T>(null);
  useEffect(() => {
    if (!ref.current) return;
    const cleanup = render(ref.current);
    return typeof cleanup === "function" ? cleanup : undefined;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return ref;
}
