import { EvolveSessionProvider } from "./context";

export default function EvolveLayout({ children }: { children: React.ReactNode }) {
  return <EvolveSessionProvider>{children}</EvolveSessionProvider>;
}
