"use client";

import { memo, useState, type ComponentPropsWithoutRef, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { CheckIcon, CopyIcon } from "lucide-react";
import { cn } from "@/lib/utils";

interface MarkdownProps {
  children: string;
  className?: string;
  /** Render in a more compact text size — used inside small chrome panels. */
  compact?: boolean;
}

const COMPONENTS: Components = {
  h1: ({ className, ...props }) => (
    <h1
      className={cn(
        "mt-3 mb-2 scroll-m-20 text-base font-semibold tracking-tight first:mt-0",
        className,
      )}
      {...props}
    />
  ),
  h2: ({ className, ...props }) => (
    <h2
      className={cn(
        "mt-3 mb-2 scroll-m-20 text-[15px] font-semibold tracking-tight first:mt-0",
        className,
      )}
      {...props}
    />
  ),
  h3: ({ className, ...props }) => (
    <h3
      className={cn(
        "mt-2.5 mb-1.5 scroll-m-20 text-[13px] font-semibold tracking-tight first:mt-0",
        className,
      )}
      {...props}
    />
  ),
  h4: ({ className, ...props }) => (
    <h4
      className={cn(
        "mt-2 mb-1.5 scroll-m-20 text-[12px] font-semibold tracking-tight first:mt-0",
        className,
      )}
      {...props}
    />
  ),
  p: ({ className, ...props }) => (
    <p className={cn("my-2 leading-relaxed first:mt-0 last:mb-0", className)} {...props} />
  ),
  a: ({ className, ...props }) => (
    <a
      className={cn(
        "font-medium text-primary underline decoration-primary/40 underline-offset-2 hover:decoration-primary",
        className,
      )}
      target="_blank"
      rel="noreferrer"
      {...props}
    />
  ),
  ul: ({ className, ...props }) => (
    <ul
      className={cn("my-2 ml-5 list-disc space-y-1 marker:text-muted-foreground/50", className)}
      {...props}
    />
  ),
  ol: ({ className, ...props }) => (
    <ol
      className={cn("my-2 ml-5 list-decimal space-y-1 marker:text-muted-foreground/50", className)}
      {...props}
    />
  ),
  li: ({ className, ...props }) => (
    <li className={cn("leading-relaxed [&>p]:my-1", className)} {...props} />
  ),
  blockquote: ({ className, ...props }) => (
    <blockquote
      className={cn(
        "my-3 border-l-2 border-primary/30 pl-3 italic text-muted-foreground",
        className,
      )}
      {...props}
    />
  ),
  hr: ({ className, ...props }) => (
    <hr className={cn("my-3 border-border/60", className)} {...props} />
  ),
  strong: ({ className, ...props }) => (
    <strong className={cn("font-semibold text-foreground", className)} {...props} />
  ),
  em: ({ className, ...props }) => <em className={cn("italic", className)} {...props} />,
  table: ({ className, ...props }) => (
    <div className="my-3 overflow-x-auto rounded-md border">
      <table className={cn("w-full text-[11px]", className)} {...props} />
    </div>
  ),
  thead: ({ className, ...props }) => (
    <thead className={cn("bg-muted/40", className)} {...props} />
  ),
  th: ({ className, ...props }) => (
    <th
      className={cn(
        "border-b px-2 py-1.5 text-left font-semibold tracking-tight",
        className,
      )}
      {...props}
    />
  ),
  td: ({ className, ...props }) => (
    <td className={cn("border-b border-border/40 px-2 py-1.5 align-top", className)} {...props} />
  ),
  // Inline + fenced code split here. `react-markdown` v10 no longer passes
  // `inline`, so we detect it by absence of `language-*` className and
  // single-line content.
  code: CodeRenderer,
  pre: PreRenderer,
};

function CodeRenderer({
  className,
  children,
  ...props
}: ComponentPropsWithoutRef<"code">) {
  const isFenced = typeof className === "string" && className.includes("language-");
  if (isFenced) {
    // Fenced code: let `pre` handle the wrapper; just emit the inner <code>.
    return (
      <code className={cn("hljs block whitespace-pre", className)} {...props}>
        {children}
      </code>
    );
  }
  return (
    <code
      className={cn(
        "rounded bg-muted/60 px-1 py-0.5 font-mono text-[0.85em] text-foreground/90",
        className,
      )}
      {...props}
    >
      {children}
    </code>
  );
}

function PreRenderer({
  className,
  children,
  ...props
}: ComponentPropsWithoutRef<"pre">) {
  // Children is the <code> element from CodeRenderer; pull its text for copy.
  const codeText = extractText(children);
  const lang = extractLang(children);
  return (
    <div className="group relative my-3 overflow-hidden rounded-md border bg-muted/30">
      <div className="flex items-center justify-between border-b border-border/40 bg-muted/40 px-2 py-1 text-[9px] font-medium uppercase tracking-wider text-muted-foreground/70">
        <span>{lang ?? "code"}</span>
        <CopyButton text={codeText} />
      </div>
      <pre
        className={cn(
          "max-h-[28rem] overflow-auto p-2.5 font-mono text-[11px] leading-relaxed",
          className,
        )}
        {...props}
      >
        {children}
      </pre>
    </div>
  );
}

function extractText(node: ReactNode): string {
  if (node == null) return "";
  if (typeof node === "string") return node;
  if (typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractText).join("");
  if (typeof node === "object" && "props" in node) {
    const props = (node as { props?: { children?: ReactNode } }).props;
    return extractText(props?.children);
  }
  return "";
}

function extractLang(node: ReactNode): string | null {
  if (node && typeof node === "object" && "props" in node) {
    const props = (node as { props?: { className?: string } }).props;
    const cls = props?.className;
    if (typeof cls === "string") {
      const m = cls.match(/language-([\w+-]+)/);
      if (m) return m[1];
    }
  }
  return null;
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  if (!text) return null;
  return (
    <button
      type="button"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1200);
        } catch {
          /* clipboard blocked — silent */
        }
      }}
      className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[9px] uppercase tracking-wider text-muted-foreground/70 opacity-0 transition-opacity hover:bg-muted hover:text-foreground group-hover:opacity-100"
      aria-label="Copy code"
    >
      {copied ? <CheckIcon className="size-2.5" /> : <CopyIcon className="size-2.5" />}
      {copied ? "Copied" : "Copy"}
    </button>
  );
}

function MarkdownInner({ children, className, compact }: MarkdownProps) {
  return (
    <div
      className={cn(
        "markdown-body break-words text-foreground",
        compact ? "text-[12px]" : "text-[13px]",
        className,
      )}
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[[rehypeHighlight, { detect: true, ignoreMissing: true }]]}
        components={COMPONENTS}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}

export const Markdown = memo(MarkdownInner);
