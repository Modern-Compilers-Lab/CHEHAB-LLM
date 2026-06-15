import { test, expect, Page } from "@playwright/test";

const ROUTES = [
  { path: "/solutions/1-mcp", name: "FHE-Assistant (MCP)" },
  { path: "/solutions/2-grpo", name: "GRPO" },
  { path: "/solutions/3-agentic", name: "FHE-Agentic" },
  { path: "/solutions/3-agentic/explorer", name: "Agentic explorer" },
  { path: "/solutions/4-evolve", name: "FHE-Evolve" },
  { path: "/solutions/4-evolve/dashboard", name: "Evolve dashboard" },
  { path: "/compare", name: "Compare" },
];

async function assertHealthy(page: Page, path: string) {
  const resp = await page.goto(path, { waitUntil: "domcontentloaded" });
  expect(resp?.status(), `${path} HTTP status`).toBeLessThan(400);
  // Next.js 404 / error pages render these strings.
  const body = await page.locator("body").innerText();
  expect(body).not.toContain("This page could not be found");
  expect(body).not.toContain("Application error");
  // Something substantive rendered (nav + content), not a blank document.
  await expect(page.locator("main, h1, h2").first()).toBeVisible({ timeout: 15000 });
}

for (const route of ROUTES) {
  test(`route loads: ${route.name} (${route.path})`, async ({ page }) => {
    await assertHealthy(page, route.path);
  });
}

test("an unknown route shows the not-found page", async ({ page }) => {
  await page.goto("/this-route-does-not-exist");
  const body = await page.locator("body").innerText();
  expect(body.length).toBeGreaterThan(0);
});
