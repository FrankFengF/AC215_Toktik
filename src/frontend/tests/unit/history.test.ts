// history.ts: past scripts in localStorage stay compatible (key scriptcue.history.v1, max 20).
import { addToHistory, loadHistory } from "@/history";
import { EMPTY_BRIEF } from "@/lib/brief";
import { SAMPLE_HISTORY } from "@/sampleHistory";
import { scoredResponse } from "../fixtures/responses";

beforeEach(() => localStorage.clear());

test("first load seeds the 5 samples; an entry without candidates still loads", () => {
  expect(loadHistory()).toHaveLength(5);
  const old = { ...SAMPLE_HISTORY[0], id: "old-1", sample: false };
  delete (old.response as { candidates?: number }).candidates;
  localStorage.setItem("scriptcue.history.v1", JSON.stringify([old]));
  expect(loadHistory()).toHaveLength(1);
  expect(loadHistory()[0].response.variants[0].id).toBe("A");
});

test("adding keeps at most 20 entries, newest first", () => {
  for (let i = 0; i < 25; i++) addToHistory({ ...EMPTY_BRIEF, product: `p${i}` }, scoredResponse);
  const h = loadHistory();
  expect(h).toHaveLength(20);
  expect(h[0].brief.product).toBe("p24");
  expect(h[19].brief.product).toBe("p5");
});
