import { GrpoSessionProvider } from "./context";

export default function GrpoLayout({ children }: { children: React.ReactNode }) {
  return <GrpoSessionProvider>{children}</GrpoSessionProvider>;
}
