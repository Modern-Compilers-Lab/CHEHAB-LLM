import { AgenticSessionProvider } from "./context";

export default function AgenticLayout({ children }: { children: React.ReactNode }) {
  return <AgenticSessionProvider>{children}</AgenticSessionProvider>;
}
