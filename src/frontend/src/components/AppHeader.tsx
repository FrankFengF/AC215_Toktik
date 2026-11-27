// The top bar: logo at the left, "New script" and "History" at the right (spec 5.3).
import { cn } from "@/lib/utils";

type View = "brief" | "script" | "history";

interface Props {
  view: View;
  onNew: () => void;
  onHistory: () => void;
}

export default function AppHeader({ view, onNew, onHistory }: Props) {
  const link = (label: string, active: boolean, onClick: () => void) => (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      className={cn("text-sm", active ? "font-semibold text-ink" : "text-ink-2 hover:text-ink")}
    >
      {label}
    </button>
  );
  return (
    <header className="relative z-10 flex items-center justify-between px-8 py-4">
      <span className="flex items-center gap-2 text-[17px] font-bold tracking-[-0.01em]">
        <span aria-hidden="true" className="size-5 rounded-[7px_8px_8px_3px] bg-brand" />
        scriptcue
      </span>
      <nav className="flex gap-6">
        {link("New script", view !== "history", onNew)}
        {link("History", view === "history", onHistory)}
      </nav>
    </header>
  );
}
