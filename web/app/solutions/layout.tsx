// Session providers are hoisted to /app/layout.tsx (root) so state survives
// navigation to any page including /compare and /history. This layout is now
// a passthrough.
export default function SolutionsLayout({ children }: { children: React.ReactNode }) {
  return <>{children}</>;
}
