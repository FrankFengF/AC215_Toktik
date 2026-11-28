// The one place the frontend talks to api_service.
import type { Brief, GenerateResponse } from "./types";

// Baked in at build time (Docker build arg VITE_API_URL); local default = the API on :9000.
export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:9000";

export const networkMessage = (url: string) => `Can't reach the API at ${url}. Is it running? (make app)`;

export async function generate(brief: Brief): Promise<GenerateResponse> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/v1/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(brief),
    });
  } catch {
    throw new Error(networkMessage(API_URL));
  }
  if (!res.ok) {
    throw new Error(await errorMessage(res));
  }
  return res.json();
}

// The sentence the error state shows (docs/ms4/frontend_redesign.md 5.8).
// FastAPI today: 422 validation -> {detail: [{loc, msg}, ...]}; everything else -> {detail: "..."}.
// Plan M4.3 may move to {error: {code, message}}; that shape is read too.
export async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (Array.isArray(body.detail)) {
      return body.detail.map((d: { loc: string[]; msg: string }) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
    }
    if (typeof body.detail === "string") return body.detail;
    if (typeof body.error?.message === "string") return body.error.message;
  } catch {
    // not JSON -- fall through
  }
  return `API error ${res.status}`;
}
