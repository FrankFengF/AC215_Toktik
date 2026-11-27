// The grain gradient band at the top of the brief screen (docs/ms4/frontend_redesign.md 5.2):
// Paper Shaders' MeshGradient, fading into white. Only on the brief screen; elsewhere it fades out
// and stops. Still under prefers-reduced-motion; a CSS stand-in without WebGL2.
import { MeshGradient } from "@paper-design/shaders-react";
import ShaderBoundary from "@/components/ShaderBoundary";
import { useReducedMotion } from "@/hooks/useReducedMotion";
import { hasWebGL2 } from "@/lib/env";
import { cn } from "@/lib/utils";

// soft pink spots on white, from the approved prototype (docs/ms4/redesign_prototype.html)
const COLORS = ["#ffffff", "#f5c4d4", "#fff4f7", "#e48aa8", "#f2e2f2"];

export default function GrainBackground({ visible }: { visible: boolean }) {
  const reduce = useReducedMotion();
  const fallback = (
    <div
      data-testid="grain-fallback"
      className="size-full bg-[radial-gradient(60%_90%_at_72%_0%,#f5c4d4_0%,transparent_70%),radial-gradient(45%_70%_at_18%_8%,#f2e2f2_0%,transparent_72%)]"
    />
  );

  return (
    <div
      aria-hidden="true"
      className={cn(
        "pointer-events-none fixed inset-x-0 top-0 z-0 h-[46vh] transition-opacity duration-500 motion-reduce:transition-none",
        visible ? "opacity-100" : "opacity-0",
      )}
    >
      {hasWebGL2() ? (
        <ShaderBoundary fallback={fallback}>
          <MeshGradient
            className="size-full"
            colors={COLORS}
            distortion={0.85}
            swirl={0.2}
            grainMixer={0.3} // grain on the edges of the color spots
            grainOverlay={0.28} // the fine shimmering grain over everything
            speed={visible && !reduce ? 0.25 : 0} // 0 = still
            maxPixelCount={1920 * 1080} // decorative: cap the GPU work on big screens
          />
        </ShaderBoundary>
      ) : (
        fallback
      )}
      {/* fade to white so the sentence sits on a clean background */}
      <div className="absolute inset-0 bg-[linear-gradient(to_bottom,rgba(255,255,255,0)_0%,rgba(255,255,255,.35)_45%,#fff_92%)]" />
    </div>
  );
}
