// The versions the API returned (best first), each with its score as a whole number.
import { score100 } from "@/lib/score";
import { cn } from "@/lib/utils";
import type { Variant } from "@/types";

interface Props {
  variants: Variant[];
  selectedId: string;
  onSelect: (id: string) => void;
}

export default function VersionList({ variants, selectedId, onSelect }: Props) {
  return (
    <ul aria-label="Versions" className="flex flex-col gap-0.5">
      {variants.map((v) => {
        const on = v.id === selectedId;
        return (
          <li key={v.id}>
            <button
              type="button"
              aria-pressed={on}
              onClick={() => onSelect(v.id)}
              className={cn(
                "flex w-full items-center justify-between rounded-lg px-[11px] py-2.5 text-left text-[15px]",
                on
                  ? "bg-white font-semibold text-ink shadow-[0_0_0_1px_#e4e4e8]"
                  : "text-ink-2 hover:bg-[#f2f2f4]",
              )}
            >
              <span>Version {v.id}</span>
              {v.score ? (
                <span className={cn("tabular-nums", on ? "text-brand" : "text-muted-foreground")}>
                  {score100(v.score.score)}
                </span>
              ) : (
                <span className="text-[13px] font-normal text-muted-foreground">unscored</span>
              )}
            </button>
          </li>
        );
      })}
    </ul>
  );
}
