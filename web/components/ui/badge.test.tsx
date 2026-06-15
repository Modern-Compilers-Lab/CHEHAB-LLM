import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { Badge } from "@/components/ui/badge";

describe("Badge", () => {
  it("renders its children", () => {
    render(<Badge>egraph</Badge>);
    expect(screen.getByText("egraph")).toBeInTheDocument();
  });

  it("applies variant-specific classes", () => {
    render(<Badge variant="destructive">failed</Badge>);
    const el = screen.getByText("failed");
    // destructive variant carries a destructive-tinted class
    expect(el.className).toMatch(/destructive/);
  });
});
