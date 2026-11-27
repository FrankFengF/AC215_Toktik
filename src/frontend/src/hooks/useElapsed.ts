// "0:42": time since `startedAt` (ms), ticking 4 times a second; "" when nothing is running.
import { useEffect, useState } from "react";
import { fmtTime } from "@/format";

export function useElapsed(startedAt: number | null): string {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (startedAt === null) return;
    const id = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(id);
  }, [startedAt]);
  if (startedAt === null) return "";
  return fmtTime(Math.floor(Math.max(0, now - startedAt) / 1000)); // whole seconds, never negative
}
