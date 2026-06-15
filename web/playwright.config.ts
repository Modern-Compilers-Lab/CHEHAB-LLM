import { defineConfig, devices } from "@playwright/test";

/**
 * E2E tests run against the *running* Docker stack (frontend on :3000).
 * Bring it up first:  docker compose up -d
 * Override the target with PLAYWRIGHT_BASE_URL.
 */
const BASE_URL = process.env.PLAYWRIGHT_BASE_URL ?? "http://localhost:3000";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: process.env.CI ? 2 : undefined,
  reporter: [
    ["list"],
    ["json", { outputFile: "playwright-report.json" }],
    ["html", { open: "never", outputFolder: "playwright-html" }],
  ],
  use: {
    baseURL: BASE_URL,
    trace: "on-first-retry",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
  ],
});
