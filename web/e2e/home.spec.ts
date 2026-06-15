import { test, expect } from "@playwright/test";

test.describe("home page", () => {
  test("loads with the CHEHAB title and hero heading", async ({ page }) => {
    const resp = await page.goto("/");
    expect(resp?.status()).toBeLessThan(400);
    await expect(page).toHaveTitle(/CHEHAB/);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  });

  test("links to all four solutions and the compare view", async ({ page }) => {
    await page.goto("/");
    for (const href of [
      "/solutions/1-mcp",
      "/solutions/2-grpo",
      "/solutions/3-agentic",
      "/solutions/4-evolve",
      "/compare",
    ]) {
      await expect(page.locator(`a[href="${href}"]`).first()).toBeVisible();
    }
  });
});
