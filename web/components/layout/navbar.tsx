"use client";

import { usePathname, useRouter } from "next/navigation";
import { MessageSquareIcon } from "lucide-react";
import { HistoryDrawer } from "@/components/history/history-drawer";
import { cn } from "@/lib/utils";

const solutions = [
  { href: "/solutions/1-mcp", name: "FHE-Assistant" },
  { href: "/solutions/2-grpo", name: "GRPO" },
  { href: "/solutions/3-agentic", name: "FHE-Agentic" },
  { href: "/solutions/4-evolve", name: "FHE-Evolve" },
];

export function Navbar() {
  const pathname = usePathname();
  const router = useRouter();
  const isActive = (href: string) =>
    pathname === href || pathname.startsWith(href + "/");

  // Client-side navigation. The session providers now live in
  // app/solutions/layout.tsx — a level above the per-method routes — so
  // state and in-flight streams survive cross-method transitions. The
  // earlier hard-nav workaround was needed when providers were
  // per-route; with hoisted providers ``router.push`` is correct.
  const navigate = (href: string) => {
    router.push(href);
  };

  const linkCls = (active: boolean) =>
    cn(
      "rounded-md px-3 py-1.5 text-[15px] font-medium tracking-tight transition-colors",
      active
        ? "bg-accent text-foreground"
        : "text-muted-foreground hover:bg-accent/50 hover:text-foreground",
    );

  return (
    <header className="sticky top-0 z-40 w-full border-b bg-background/80 backdrop-blur supports-[backdrop-filter]:bg-background/60">
      <div className="mx-auto flex h-16 max-w-7xl items-center gap-2 px-4">
        <a
          href="/"
          onClick={(e) => {
            e.preventDefault();
            navigate("/");
          }}
          className="mr-4 cursor-pointer text-base font-semibold tracking-[0.18em] uppercase transition-colors hover:text-foreground/80"
        >
          CHEHAB
        </a>

        <nav className="flex items-center gap-0.5">
          {solutions.map((s) => (
            <button
              key={s.href}
              type="button"
              onClick={() => navigate(s.href)}
              className={linkCls(isActive(s.href))}
            >
              {s.name}
            </button>
          ))}
          {isActive("/solutions/4-evolve") && (
            <button
              type="button"
              onClick={() => navigate("/solutions/4-evolve/dashboard")}
              className={cn(
                linkCls(pathname.startsWith("/solutions/4-evolve/dashboard")),
                "text-[13px]",
              )}
            >
              FHE-Evolve Dashboard
            </button>
          )}
          <button
            type="button"
            onClick={() => navigate("/compare")}
            className={linkCls(pathname === "/compare")}
          >
            Compare
          </button>
        </nav>

        <div className="ml-auto flex items-center gap-1">
          <HistoryDrawer
            trigger={
              <button
                type="button"
                className={cn(linkCls(false), "inline-flex items-center gap-1.5")}
              >
                <MessageSquareIcon className="size-4" />
                History
              </button>
            }
          />
        </div>
      </div>
    </header>
  );
}
