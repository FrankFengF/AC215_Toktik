// The grain card on the script page (docs/ms4/frontend_redesign.md 5.5, 5.6).
// Loading: a moving grain swirl, the only motion on the screen, with "Writing three versions…" and a timer.
// Done: the grain freezes (speed 0), a white veil fades in over the left, and the card shrinks to
// become the cover of the script: the hook in large type and the engagement score.
import { MeshGradient } from "@paper-design/shaders-react";
import { useLayoutEffect, useRef } from "react";
import ShaderBoundary from "@/components/ShaderBoundary";
import { fmtSpan } from "@/format";
import { useElapsed } from "@/hooks/useElapsed";
import { useReducedMotion } from "@/hooks/useReducedMotion";
import { hasWebGL2 } from "@/lib/env";
import { score100 } from "@/lib/score";
import { cn } from "@/lib/utils";
import type { TimedText } from "@/types";

// a stronger pink swirl than the brief screen's band (approved prototype)
const COLORS = ["#fff6f9", "#eea0b8", "#b92352", "#f8dbe4"];
const LOADING_HEIGHT = 360;

interface Props {
  phase: "loading" | "done";
  startedAt: number | null; // when the request started (ms), for the timer
  hook: TimedText | null;
  score: number | null; // 0..1, null = unscored
  animate: boolean; // false when opened from History: show the cover straight away
}

export default function GrainCard({ phase, startedAt, hook, score, animate }: Props) {
  const reduce = useReducedMotion();
  const elapsed = useElapsed(phase === "loading" ? startedAt : null);
  const cardRef = useRef<HTMLDivElement>(null);
  const coverRef = useRef<HTMLDivElement>(null);

  // Height: 360 px while loading; when done, exactly the cover's height (CSS animates the change when
  // `animate`). Set on the DOM before paint, and kept in step if the hook re-wraps (window resize).
  useLayoutEffect(() => {
    const card = cardRef.current!;
    const cover = coverRef.current;
    if (phase === "loading" || !cover) {
      card.style.height = `${LOADING_HEIGHT}px`;
      return;
    }
    const fit = () => (card.style.height = `${cover.offsetHeight}px`);
    fit();
    if (typeof ResizeObserver === "undefined") return; // jsdom (tests)
    const ro = new ResizeObserver(fit);
    ro.observe(cover);
    return () => ro.disconnect();
  }, [phase, hook?.text]);

  const fallback = (
    <div className="size-full bg-[radial-gradient(70%_120%_at_85%_30%,#e48aa8_0%,transparent_65%),radial-gradient(60%_90%_at_30%_70%,#f8dbe4_0%,transparent_70%)] bg-[#fff6f9]" />
  );

  return (
    <div
      ref={cardRef}
      data-animate={String(animate)}
      className={cn(
        "relative overflow-hidden rounded-[18px] shadow-[0_0_0_1px_#f0e3e8]",
        animate &&
          "transition-[height] duration-[750ms] ease-[cubic-bezier(.2,.8,.2,1)] motion-reduce:transition-none",
      )}
    >
      <div className="absolute inset-0">
        {hasWebGL2() ? (
          <ShaderBoundary fallback={fallback}>
            <MeshGradient
              className="size-full"
              colors={COLORS}
              distortion={1}
              swirl={0.8}
              grainMixer={0.35}
              grainOverlay={0.5}
              speed={phase === "loading" && !reduce ? 1.1 : 0} // frozen once the script is in
              maxPixelCount={1920 * 1080}
            />
          </ShaderBoundary>
        ) : (
          fallback
        )}
      </div>

      {/* white veil over the left two-thirds, so the hook sits on near-white */}
      <div
        className={cn(
          "absolute inset-0 bg-[linear-gradient(90deg,rgba(255,255,255,.94)_0%,rgba(255,255,255,.86)_48%,rgba(255,255,255,.15)_82%,rgba(255,255,255,0)_100%)]",
          animate && "transition-opacity duration-700 motion-reduce:transition-none",
          phase === "done" ? "opacity-100" : "opacity-0",
        )}
      />

      {phase === "loading" && (
        <div
          role="status"
          className="absolute bottom-4 left-[18px] z-[2] flex items-center gap-3 rounded-[10px] bg-white/85 px-3.5 py-2 text-[15px] text-ink-2 backdrop-blur-md"
        >
          <span>Writing three versions and keeping the best…</span>
          {/* the clock is for eyes only: inside a live region it would be read out every second */}
          <time aria-hidden="true" className="text-muted-foreground tabular-nums">
            {elapsed || "0:00"}
          </time>
        </div>
      )}

      {phase === "done" && (
        <>
          <div
            ref={coverRef}
            className={cn(
              "relative z-[2] max-w-[68%] px-[30px] pt-[26px] pb-[28px] max-sm:max-w-full max-sm:pt-[86px]",
              animate &&
                "animate-in fade-in fill-mode-both delay-300 duration-500 motion-reduce:animate-none",
            )}
          >
            <div className="text-sm font-medium text-brand">
              Hook {hook && <span className="ml-2 text-faint">{fmtSpan(hook)}</span>}
            </div>
            <p className="mt-1.5 text-[27px] leading-[1.3] font-semibold tracking-[-0.016em] [overflow-wrap:anywhere] max-sm:text-[22px]">
              {hook?.text}
            </p>
          </div>
          <div
            className={cn(
              "absolute top-[18px] right-[18px] z-[2] rounded-xl bg-white/90 px-3.5 py-2.5 text-right backdrop-blur-md",
              animate &&
                "animate-in fade-in fill-mode-both delay-500 duration-500 motion-reduce:animate-none",
            )}
          >
            {score === null ? (
              <span className="text-[15px] text-muted-foreground">unscored</span>
            ) : (
              <>
                <strong className="block text-[26px] leading-[1.1] font-semibold tracking-[-0.02em] text-brand tabular-nums">
                  {score100(score)}
                </strong>
                <span className="text-xs text-muted-foreground">engagement score</span>
              </>
            )}
          </div>
        </>
      )}
    </div>
  );
}
