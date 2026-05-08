"use client";

import { useEffect, useRef, useState } from "react";
import { usePathname } from "next/navigation";
import { ChevronDownIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { HistoryDrawer } from "@/components/history/history-drawer";
import { ThemeToggle } from "./theme-toggle";
import { cn } from "@/lib/utils";

const solutions = [
  { href: "/solutions/1-mcp", name: "FHE-Assistant", desc: "Tool-driven optimization", num: 1 },
  { href: "/solutions/2-grpo", name: "GRPO", desc: "Rule-based RL model", num: 2 },
  { href: "/solutions/3-agentic", name: "FHE-Agentic", desc: "Claude with verification", num: 3 },
  { href: "/solutions/4-evolve", name: "FHE-Evolve", desc: "Evolutionary search", num: 4 },
];

export function Navbar() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  const wrapperRef = useRef<HTMLDivElement>(null);
  const isActive = (href: string) => pathname === href || pathname.startsWith(href + "/");

  // Hard navigation. Pages with active streaming fetches (notably
  // /solutions/3-agentic during replay) can swallow Next's client-side
  // ``router.push`` — the call returns but the URL never changes. A direct
  // ``location.assign`` always navigates, at the cost of a full reload (fine
  // for the navbar; the user is leaving the page anyway).
  const navigate = (href: string) => {
    setOpen(false);
    if (typeof window !== "undefined") {
      window.location.assign(href);
    }
  };

  useEffect(() => {
    if (!open) return;
    const handler = (e: MouseEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [open]);

  // Close dropdown on route change
  useEffect(() => {
    setOpen(false);
  }, [pathname]);

  return (
    <header className="sticky top-0 z-40 w-full border-b bg-background/80 backdrop-blur supports-[backdrop-filter]:bg-background/60">
      <div className="mx-auto flex h-14 max-w-7xl items-center gap-8 px-4">
        <a
          href="/"
          onClick={(e) => {
            e.preventDefault();
            navigate("/");
          }}
          className="cursor-pointer text-sm font-semibold tracking-[0.15em] uppercase transition-colors hover:text-foreground/80"
        >
          CHEHAB
        </a>

        <nav className="flex items-center gap-1">
          <Button
            variant={pathname === "/" ? "secondary" : "ghost"}
            size="sm"
            onClick={() => navigate("/")}
          >
            Home
          </Button>

          <div ref={wrapperRef} className="relative">
            <Button
              variant={pathname.startsWith("/solutions") ? "secondary" : "ghost"}
              size="sm"
              className="gap-1"
              onClick={() => setOpen((o) => !o)}
              aria-expanded={open}
              aria-haspopup="menu"
            >
              Solutions
              <ChevronDownIcon className={cn("size-3.5 transition-transform", open && "rotate-180")} />
            </Button>

            {open && (
              <div
                role="menu"
                className="absolute left-0 top-full z-50 mt-1.5 w-64 overflow-hidden rounded-lg border bg-popover text-popover-foreground shadow-lg"
              >
                <ul className="p-1">
                  {solutions.map((s) => (
                    <li key={s.href}>
                      <a
                        href={s.href}
                        role="menuitem"
                        onClick={(e) => {
                          e.preventDefault();
                          navigate(s.href);
                        }}
                        className={cn(
                          "flex cursor-pointer items-start gap-3 rounded-md px-2 py-2 text-sm transition-colors hover:bg-accent hover:text-accent-foreground",
                          isActive(s.href) && "bg-accent text-accent-foreground",
                        )}
                      >
                        <span className="mt-0.5 font-mono text-[10px] text-muted-foreground tabular-nums">
                          0{s.num}
                        </span>
                        <span className="flex flex-col gap-0.5">
                          <span className="font-medium leading-tight">{s.name}</span>
                          <span className="text-xs text-muted-foreground">{s.desc}</span>
                        </span>
                      </a>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <HistoryDrawer />

          <Button
            variant={pathname === "/compare" ? "secondary" : "ghost"}
            size="sm"
            onClick={() => navigate("/compare")}
          >
            Compare
          </Button>
        </nav>

        <div className="ml-auto flex items-center gap-2">
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
  