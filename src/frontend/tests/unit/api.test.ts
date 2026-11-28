// api.ts: the messages the error state shows (spec 5.8).
import { errorMessage, generate } from "@/api";
import { EMPTY_BRIEF } from "@/lib/brief";

const res = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });

afterEach(() => vi.unstubAllGlobals());

test("422 validation lists field and reason", async () => {
  expect(
    await errorMessage(res(422, { detail: [{ loc: ["body", "product"], msg: "Field required" }] })),
  ).toBe("product: Field required");
});

test("string detail is shown as is (content filter, 429, 502)", async () => {
  expect(
    await errorMessage(
      res(429, { detail: "too many scripts requested from this address; try again in 12 s" }),
    ),
  ).toBe("too many scripts requested from this address; try again in 12 s");
});

test("the planned M4.3 shape is read too", async () => {
  expect(
    await errorMessage(res(502, { error: { code: "model_unreachable", message: "model server down" } })),
  ).toBe("model server down");
});

test("anything else falls back to the status", async () => {
  expect(await errorMessage(new Response("oops", { status: 500 }))).toBe("API error 500");
});

test("network failure names the API URL", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  await expect(generate(EMPTY_BRIEF)).rejects.toThrow(
    "Can't reach the API at http://localhost:9000. Is it running? (make app)",
  );
});
