// Provider is hoisted to /app/solutions/layout.tsx so state survives
// cross-method navigation (in-flight GRPO runs aren't aborted when the
// user opens FHE-Evolve etc.).
export default function GrpoLayout({ children }: { children: React.ReactNode }) {
  return <>{children}</>;
}
