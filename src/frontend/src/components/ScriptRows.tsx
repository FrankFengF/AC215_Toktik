// The script under the hook's cover: one row per scene and one for the call to action,
// with the timecode in a left gutter (docs/ms4/frontend_redesign.md 5.6).
import type { ReactNode } from "react";
import { fmtSpan } from "@/format";
import type { Script } from "@/types";

export default function ScriptRows({ script }: { script: Script }) {
  return (
    <div className="mt-2">
      {script.scenes.map((s) => (
        <Row key={s.id} time={fmtSpan(s)} say={s.voiceover}>
          {s.shot && (
            <>
              <b className="font-medium text-[#5e5e66]">Shot</b> {s.shot}
            </>
          )}
          {s.shot && s.on_screen_text && <span className="inline-block w-3" />}
          {s.on_screen_text && (
            <>
              <b className="font-medium text-[#5e5e66]">On screen</b> {s.on_screen_text}
            </>
          )}
        </Row>
      ))}
      <Row time={fmtSpan(script.cta)} say={script.cta.text}>
        {script.hashtags.join(" ")}
      </Row>
    </div>
  );
}

function Row({ time, say, children }: { time: string; say: string; children?: ReactNode }) {
  return (
    <div className="grid grid-cols-[82px_minmax(0,1fr)] gap-x-5 border-b border-[#f0f0f2] py-4 max-sm:grid-cols-[64px_minmax(0,1fr)] max-sm:gap-x-3">
      <div className="pt-[3px] text-sm text-faint">{time}</div>
      <div>
        <p className="text-[17px] leading-normal [overflow-wrap:anywhere]">{say}</p>
        {children && <p className="mt-1 text-sm text-[#85858d] [overflow-wrap:anywhere]">{children}</p>}
      </div>
    </div>
  );
}
