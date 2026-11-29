// Screen 2: generating, then the script (docs/ms4/frontend_redesign.md 5.5, 5.6, 5.8).
// Left: the brief and the versions. Right: the grain card (moving while generating, then frozen into
// the hook's cover), the rest of the script, and the scores. An error replaces the card.
import { toast } from "sonner";
import BriefSummary from "@/components/BriefSummary";
import ErrorState from "@/components/ErrorState";
import GrainCard from "@/components/GrainCard";
import ScoreFooter from "@/components/ScoreFooter";
import ScriptRows from "@/components/ScriptRows";
import VersionList from "@/components/VersionList";
import { Button } from "@/components/ui/button";
import { fmtLatency, scriptToText } from "@/format";
import { cn } from "@/lib/utils";
import type { Brief, GenerateResponse } from "@/types";

export type Result =
  | { status: "loading"; startedAt: number } // startedAt: ms, for the timer
  | { status: "error"; message: string }
  | { status: "done"; response: GenerateResponse; animate: boolean }; // animate: false when opened from History

interface Props {
  brief: Brief;
  result: Result;
  selectedId: string;
  onSelect: (id: string) => void;
  onRegenerate: () => void;
  onEditBrief: () => void;
}

export default function ScriptView({
  brief,
  result,
  selectedId,
  onSelect,
  onRegenerate,
  onEditBrief,
}: Props) {
  const response = result.status === "done" ? result.response : null;
  const variant = response
    ? (response.variants.find((v) => v.id === selectedId) ?? response.variants[0])
    : null;
  const animate = result.status !== "done" || result.animate;

  async function copy() {
    if (!variant) return;
    try {
      await navigator.clipboard.writeText(scriptToText(variant.script));
      toast("Copied");
    } catch {
      // some browsers (or embedded views) deny clipboard access; say so instead of failing silently
      toast("Couldn't copy: the browser blocked the clipboard. Select the text and copy it instead.");
    }
  }

  return (
    <div className="relative z-10 grid flex-1 grid-cols-[270px_minmax(0,1fr)] border-t border-line max-[900px]:grid-cols-1">
      <aside className="border-r border-line bg-side px-6 py-7 max-[900px]:border-r-0 max-[900px]:border-b">
        <h2 className="mb-2.5 text-[13px] font-semibold text-muted-foreground">Brief</h2>
        <BriefSummary brief={brief} />
        <button type="button" onClick={onEditBrief} className="mb-7 text-sm text-brand hover:underline">
          Edit brief
        </button>
        {response && (
          <>
            <h2 className="mb-2.5 text-[13px] font-semibold text-muted-foreground">Versions</h2>
            <VersionList variants={response.variants} selectedId={variant?.id ?? ""} onSelect={onSelect} />
            <p className="mt-6 text-[13px] leading-relaxed text-faint">{metaLine(response)}</p>
          </>
        )}
      </aside>

      <main className="px-[52px] pt-[30px] pb-14 max-sm:px-4">
        {/* at most 780 px for line length, centred in whatever width the sidebar leaves */}
        <div className="mx-auto max-w-[780px]">
          <div className="mb-[18px] flex min-h-10 flex-wrap items-center justify-between gap-3">
            {variant && (
              <>
                <h1 className="text-2xl font-semibold tracking-[-0.015em]">Version {variant.id}</h1>
                <div className="flex gap-2">
                  <Button
                    variant="outline"
                    onClick={onRegenerate}
                    className="h-auto rounded-lg bg-white px-3.5 py-2 text-sm"
                  >
                    Regenerate
                  </Button>
                  <Button onClick={copy} className="h-auto rounded-lg px-3.5 py-2 text-sm">
                    Copy script
                  </Button>
                </div>
              </>
            )}
          </div>

          {result.status === "error" ? (
            <ErrorState message={result.message} onRetry={onRegenerate} onEditBrief={onEditBrief} />
          ) : (
            <GrainCard
              phase={result.status === "loading" ? "loading" : "done"}
              startedAt={result.status === "loading" ? result.startedAt : null}
              hook={variant?.script.hook ?? null}
              score={variant?.score?.score ?? null}
              animate={animate}
            />
          )}

          {/* screen readers: the loading chip announced the wait; this announces the result */}
          {response && (
            <p role="status" className="sr-only">
              Script ready. {response.variants.length}{" "}
              {response.variants.length === 1 ? "version" : "versions"}, best first.
            </p>
          )}

          {variant && response && (
            <div
              className={cn(
                animate &&
                  "animate-in fade-in fill-mode-both delay-300 duration-500 motion-reduce:animate-none",
              )}
            >
              {response.model === "mock" && (
                <p className="mt-4 rounded-[10px] border border-dashed border-line px-4 py-3 text-[13px] text-muted-foreground">
                  <b className="font-semibold text-ink">Sample output.</b> These scripts are filled from
                  templates, not written by a model (the API runs with MODEL_MODE=mock).{" "}
                  {variant.score
                    ? "The scores are real: the engagement model ranks them."
                    : "No scorer model is loaded, so they are unscored."}
                </p>
              )}
              <ScriptRows script={variant.script} />
              <ScoreFooter variant={variant} goal={brief.optimize_for} />
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

// "Written by qwen3.5:2b-q4_K_M and ranked by scorer v1-vertex, in 84.0 s."
function metaLine(r: GenerateResponse): string {
  const ranked = r.scorer ? `and ranked by scorer ${r.scorer}` : "and not ranked (no scorer)";
  return `Written by ${r.model} ${ranked}, in ${fmtLatency(r.latency_ms)}.`;
}
