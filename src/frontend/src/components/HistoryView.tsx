// Screen 3: past scripts saved in this browser (docs/ms4/frontend_redesign.md 5.7).
// Clicking a row reopens its result without calling the API.
import EmptyState from "@/components/EmptyState";
import { Button } from "@/components/ui/button";
import type { HistoryEntry } from "@/history";
import { score100 } from "@/lib/score";

interface Props {
  entries: HistoryEntry[];
  onOpen: (entry: HistoryEntry) => void;
  onClear: () => void;
  onNew: () => void;
}

const fmtDate = (iso: string) =>
  new Date(iso).toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });

export default function HistoryView({ entries, onOpen, onClear, onNew }: Props) {
  return (
    <main className="relative z-10 flex flex-1 justify-center px-8 pt-10 pb-16 max-sm:px-4">
      <div className="w-full max-w-[780px]">
        <div className="mb-6 flex items-end justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold tracking-[-0.015em]">History</h1>
            <p className="mt-1 text-sm text-muted-foreground">Saved in this browser only. Last 20 scripts.</p>
          </div>
          {entries.length > 0 && (
            <Button
              variant="outline"
              onClick={onClear}
              className="h-auto rounded-lg bg-white px-3.5 py-2 text-sm"
            >
              Clear history
            </Button>
          )}
        </div>

        {entries.length === 0 ? (
          <EmptyState message="No scripts yet." actionLabel="New script" onAction={onNew} />
        ) : (
          <ul className="overflow-hidden rounded-[14px] border border-line bg-white">
            {entries.map((e) => (
              <li key={e.id} className="border-b border-line last:border-b-0">
                <Row entry={e} onOpen={onOpen} />
              </li>
            ))}
          </ul>
        )}
      </div>
    </main>
  );
}

function Row({ entry, onOpen }: { entry: HistoryEntry; onOpen: (e: HistoryEntry) => void }) {
  const b = entry.brief;
  const best = entry.response.variants[0]; // variants come back best first
  const tone = b.tone === "custom" ? b.tone_custom : b.tone;
  // "30-second, playful, for college students, ranked by shares"
  const options = [
    `${b.length_s}-second`,
    tone,
    b.target_audience && `for ${b.target_audience}`,
    `ranked by ${b.optimize_for}`,
  ]
    .filter(Boolean)
    .join(", ");
  return (
    <button
      type="button"
      onClick={() => onOpen(entry)}
      className="grid w-full grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)_auto] items-center gap-6 px-5 py-4 text-left hover:bg-side max-[900px]:grid-cols-1 max-[900px]:gap-1.5"
    >
      <span className="min-w-0">
        <span className="flex items-center gap-2 font-semibold [overflow-wrap:anywhere]">
          {b.product}
          {entry.sample && (
            <span className="rounded-md border border-line px-1.5 py-px text-[11px] font-normal text-muted-foreground">
              sample
            </span>
          )}
        </span>
        <span className="mt-0.5 block text-[13px] text-muted-foreground [overflow-wrap:anywhere]">
          {options}
        </span>
      </span>
      <span className="min-w-0 text-[15px] text-ink-2 [overflow-wrap:anywhere]">
        “{best.script.hook.text}”
      </span>
      <span className="text-right text-[13px] text-faint max-[900px]:text-left">
        {best.score ? (
          <span className="block text-[15px] font-semibold text-ink tabular-nums">
            {score100(best.score.score)}
          </span>
        ) : (
          <span className="block">unscored</span>
        )}
        {fmtDate(entry.created_at)}
      </span>
    </button>
  );
}
