import { McpSessionProvider } from "./context";

export default function McpLayout({ children }: { children: React.ReactNode }) {
  return <McpSessionProvider>{children}</McpSessionProvider>;
}
