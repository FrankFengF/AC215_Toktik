# Frontend Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the ScriptCue frontend in the look approved in the spec (pink-pill brief sentence, grain gradient, grain loading card that freezes into the hook's cover, versions sidebar) on Tailwind + shadcn/ui, with component tests, without changing the API.

**Architecture:** Same React 19 + Vite app in `src/frontend/`, same API contract (`types.ts`), same `localStorage` history. Styling moves from `styles.css` to Tailwind v4 theme tokens; menus, buttons, tooltips and the toast come from shadcn/ui (source copied into `src/components/ui/`); the two grain effects use Paper Shaders' `MeshGradient`. Pure logic lives in `src/lib/` so it can be unit-tested; components are small and tested with Testing Library, with the shader mocked.

**Tech Stack:** React 19.3, TypeScript 6.0.3, Vite 8, Tailwind CSS 4.3.5, shadcn/ui (CLI 4.23.1, Radix), `@paper-design/shaders-react` 0.0.82, `sonner` 2.0.8, `@fontsource/schibsted-grotesk` 5.3.0, Vitest 5.0.5 + Testing Library + jsdom, ESLint 9 + typescript-eslint 8.74 + Prettier 3.10.

**Spec:** [frontend_redesign.md](frontend_redesign.md); visual reference [redesign_prototype.html](redesign_prototype.html) (open in Chrome; copy colors, sizes and copy from it when the spec is silent).

All paths below are relative to `src/frontend/` unless they start with `docs/` or the repo root.

## Global Constraints

- No change to the API, `src/shared/schemas.py` or `types.ts` field names; requests stay `POST /v1/generate` with a `Brief`.
- History stays compatible: key `scriptcue.history.v1`, same entry shape, 5 seeded samples, max 20 entries; `history.ts` and `sampleHistory.ts` keep working unchanged.
- Colors: ink `#1D1D1F`, ink-2 `#44444B`, muted `#6B6B73`, faint `#9A9AA2`, line `#ECECEF`, accent `#B92352`, pill `#FBEEF2`, pill-hover `#F7E0E8`, pill-placeholder `#C58AA0`, pill-dash `#E3A6BB`, focus ring `rgba(185,35,82,.14)`, sidebar `#FAFAFB`.
- One typeface: Schibsted Grotesk 400/500/600/700. Tabular figures only for scores.
- Copy rules: sentence case; no all-caps labels; no monospace; no `→` on buttons; no text joined with middle dots; no emoji; no exclamation marks; English only.
- No native `<select>` anywhere.
- The only gradients are the shader's (and its static fallback).
- Text limits: product and audience 200 characters, custom tone 80; the counter appears from 20 characters before the limit.
- Loading state lasts at least 1500 ms.
- `prefers-reduced-motion`: every shader at `speed 0`; the timer still counts.
- No WebGL2 or a shader error: render the static CSS fallback, never crash.
- AGENTS.md: every new file is readable by every teammate (comments on the non-obvious lines), English only, tests for new features, README updated.
- Commits: `[M4.2] <message>`, English, no AI or co-author attribution lines (Nate's rule). Do not push.

## Review Focus

- A response with fewer than three variants (`candidates` 1 or 2) shows only those versions; nothing assumes three. Test in Task 7.
- An unscored response (`score: null`, `scorer: null`) says "unscored" in the list and on the card, explains why in the footer, and never shows `NaN` or an empty weights line. Test in Task 7.
- An old History entry (no `candidates`, `model: "mock"`) opens straight into the final state, without animation, with the sample notice. Test in Task 7.
- Generating again while an older request is still in flight never lets the late answer replace the newer one. Test in Task 7.
- A 200-character product, audience or hook wraps inside the sentence, the sidebar and the cover; nothing scrolls sideways at 1440 px or 375 px. Limit test in Task 3; layout check in Task 9.

## File map

| File | Responsibility |
|---|---|
| `package.json`, `vite.config.ts`, `tsconfig.json`, `components.json`, `eslint.config.js`, `.prettierrc.json`, `index.html` | Toolchain (Task 1) |
| `src/index.css` | Tailwind import, theme tokens, font import, base styles |
| `src/lib/utils.ts` | shadcn `cn()` |
| `src/lib/options.ts` | Menu options with hints, limits, timing constants |
| `src/lib/brief.ts` | `EMPTY_BRIEF`, `cleanBrief`, `canGenerate` |
| `src/lib/score.ts` | `score100`, `weightsLine`, `bestScore` |
| `src/lib/text.ts` | `normalizeText`, `fitInsert` |
| `src/lib/async.ts` | `atLeast` |
| `src/lib/env.ts` | `hasWebGL2` |
| `src/hooks/useReducedMotion.ts`, `src/hooks/useElapsed.ts` | Motion preference, elapsed timer |
| `src/api.ts` | `generate`, `errorMessage` (updated) |
| `src/components/ui/*` | shadcn: button, select, textarea, tooltip, sonner |
| `src/components/InlineField.tsx` | Wrapping editable span |
| `src/components/ChoicePill.tsx`, `src/components/ToneField.tsx` | Pill + menu; tone with custom text |
| `src/components/BriefForm.tsx` | Brief screen (rewritten) |
| `src/components/AppHeader.tsx` | Logo + nav |
| `src/components/GrainBackground.tsx`, `src/components/GrainCard.tsx` | Shader effects with fallbacks |
| `src/components/ScriptView.tsx` (rewritten), `BriefSummary.tsx`, `VersionList.tsx`, `ScriptRows.tsx`, `ScoreFooter.tsx`, `ErrorState.tsx` | Generating / script page |
| `src/components/HistoryView.tsx` (rewritten), `EmptyState.tsx` | History |
| `src/App.tsx` | Screens, request lifecycle |
| `public/logo.png`, `public/favicon.png` | Cut-out logo |
| `tests/setup.ts`, `tests/unit/*.test.ts(x)` | Vitest setup (shader mock) and tests |
| Deleted: `src/styles.css` | |

---

### Task 1: Toolchain, tokens and test harness

**Files:**
- Modify: `package.json`, `package-lock.json`, `vite.config.ts`, `tsconfig.json`, `index.html`, `src/main.tsx`
- Create: `src/index.css`, `components.json`, `src/lib/utils.ts`, `src/components/ui/{button,select,textarea,tooltip,sonner}.tsx`, `eslint.config.js`, `.prettierrc.json`, `.prettierignore`, `tests/setup.ts`, `tests/unit/smoke.test.tsx`

**Interfaces:**
- Produces: import alias `@/` → `src/`; Tailwind classes for every token (`text-ink`, `text-ink-2`, `text-muted`, `text-faint`, `border-line`, `bg-pill`, `bg-pill-hover`, `text-accent`, `bg-side`, …); `npm test`, `npm run lint`, `npm run format`, `npm run format:check`; a global shader mock (`tests/setup.ts`) where `MeshGradient` renders `<div data-testid="mesh" data-speed={String(props.speed)} />`.

- [ ] **Step 1: Install and pin**

```bash
cd src/frontend
npm install typescript@6.0.3 tailwindcss@4.3.5 @tailwindcss/vite@4.3.5 @paper-design/shaders-react@0.0.82 sonner@2.0.8 @fontsource/schibsted-grotesk@5.3.0
npm install -D vitest@5.0.5 jsdom@31.0.1 @testing-library/react@16.3.3 @testing-library/user-event@14.6.13 @testing-library/jest-dom@6.10.0 eslint@9.39.5 typescript-eslint@8.74.0 eslint-plugin-react-hooks@7.1.1 eslint-plugin-react-refresh@0.5.8 @eslint/js@9 globals prettier@3.10.1 @types/node
```

TypeScript goes from 7.0.2 to 6.0.3 because TypeScript 7 has no JavaScript API and typescript-eslint supports `typescript >=4.8.4 <6.1.0` (record this in Task 10's decisions row).

- [ ] **Step 2: Configure Vite, TypeScript and Tailwind**

`vite.config.ts`: plugins `[react(), tailwindcss()]`; `resolve.alias: { "@": path.resolve(__dirname, "src") }`; `test: { environment: "jsdom", setupFiles: ["./tests/setup.ts"], include: ["tests/**/*.test.{ts,tsx}"] }` (import `defineConfig` from `vitest/config`). `tsconfig.json`: add `"baseUrl": "."`, `"paths": { "@/*": ["src/*"] }`, `"types": ["vite/client", "vitest/globals", "@testing-library/jest-dom"]`, include `tests`. `src/index.css`: `@import "tailwindcss";`, `@import "@fontsource/schibsted-grotesk/400.css"` (and 500/600/700), `@theme` with the Global Constraints colors as `--color-*` and `--font-sans: "Schibsted Grotesk", system-ui, sans-serif`, plus `body { @apply bg-white text-ink antialiased; }` and a `:focus-visible` ring in accent. `index.html`: drop the Google Fonts links, add `<link rel="icon" href="/favicon.png">`. `src/main.tsx`: import `./index.css` instead of `./styles.css` (keep `styles.css` until Task 9 so old screens still render).

- [ ] **Step 3: Initialise shadcn and add components**

```bash
npx shadcn@4.23.1 init        # style: new-york, base color: neutral, CSS file: src/index.css, alias @/
npx shadcn@4.23.1 add button select textarea tooltip sonner
```

Keep shadcn's generated CSS variables only where its components need them, mapped to our tokens (e.g. `--primary` → ink, `--ring` → accent).

- [ ] **Step 4: ESLint and Prettier**

`eslint.config.js`: flat config with `@eslint/js` recommended, `typescript-eslint` recommended (no type-aware rules), `react-hooks` recommended, `react-refresh` `only-export-components` as warn; ignore `dist`, `src/components/ui`. `.prettierrc.json`: `{ "printWidth": 110, "semi": true, "singleQuote": false, "trailingComma": "all" }`. `.prettierignore`: `dist`, `package-lock.json`. Scripts: `"test": "vitest run"`, `"test:watch": "vitest"`, `"lint": "eslint ."`, `"format": "prettier --write ."`, `"format:check": "prettier --check ."`.

- [ ] **Step 5: Write the shader mock and a smoke test**

`tests/setup.ts`: `import "@testing-library/jest-dom/vitest";` and `vi.mock("@paper-design/shaders-react", …)` as in Interfaces; also stub `window.matchMedia` (returns `{ matches: false, addEventListener() {}, removeEventListener() {} }`).

```tsx
// tests/unit/smoke.test.tsx
test("the app renders the brief screen", () => {
  render(<App />);
  expect(screen.getByRole("button", { name: /generate script/i })).toBeInTheDocument();
});
```

- [ ] **Step 6: Verify**

Run: `npm test && npm run build && npm run lint`
Expected: 1 test passes; build succeeds; lint has no errors (warnings allowed).

- [ ] **Step 7: Commit**

```bash
git add src/frontend
git commit -m "[M4.2] frontend toolchain: Tailwind, shadcn/ui, Paper Shaders, Vitest, ESLint, Prettier"
```

---

### Task 2: Core helpers and API error messages

**Files:**
- Create: `src/lib/options.ts`, `src/lib/brief.ts`, `src/lib/score.ts`, `src/lib/text.ts`, `src/lib/async.ts`
- Modify: `src/api.ts`
- Test: `tests/unit/lib.test.ts`, `tests/unit/api.test.ts`

**Interfaces:**
- Produces:
  - `options.ts`: `interface Option<V> { value: V; label: string; hint: string }`; `LENGTH_OPTIONS: Option<LengthS>[]` (labels `15-second`, `30-second`, `60-second`), `TONE_OPTIONS: Option<Exclude<Tone, "custom">>[]`, `GOAL_OPTIONS: Option<Metric>[]` — hints exactly as spec 5.4's table; `CUSTOM_TONE = { label: "Describe your own…", hint: "Type the tone in your words" }`; `TEXT_LIMIT = 200`, `TONE_LIMIT = 80`, `COUNTER_FROM = 20`, `MIN_LOADING_MS = 1500`.
  - `brief.ts`: `EMPTY_BRIEF: Brief` (product `""`, tone `"playful"`, length 30, `optimize_for: "shares"`); `cleanBrief(b: Brief): Brief`; `canGenerate(b: Brief): boolean`.
  - `score.ts`: `score100(x: number): number`; `weightsLine(w: Record<string, number>): string`; `bestScore(r: GenerateResponse): number | null`.
  - `text.ts`: `normalizeText(s: string): string`; `fitInsert(current: string, selected: number, insert: string, max: number): string`.
  - `async.ts`: `atLeast<T>(p: Promise<T>, ms: number): Promise<T>`.
  - `api.ts`: `API_URL`, `generate(brief: Brief): Promise<GenerateResponse>` (unchanged), `export async function errorMessage(res: Response): Promise<string>`, `networkMessage(url: string): string`.

- [ ] **Step 1: Write the failing tests**

```ts
// tests/unit/lib.test.ts
test("cleanBrief trims text and drops tone_custom unless the tone is custom", () => {
  const b = cleanBrief({ ...EMPTY_BRIEF, product: "  Brewly  ", target_audience: " students ", tone: "bold", tone_custom: "dry" });
  expect(b).toMatchObject({ product: "Brewly", target_audience: "students", tone: "bold", tone_custom: null });
  expect(cleanBrief({ ...EMPTY_BRIEF, tone: "custom", tone_custom: " dry " }).tone_custom).toBe("dry");
});
test("canGenerate needs a product, and text for a custom tone", () => {
  expect(canGenerate(EMPTY_BRIEF)).toBe(false);
  expect(canGenerate({ ...EMPTY_BRIEF, product: "x" })).toBe(true);
  expect(canGenerate({ ...EMPTY_BRIEF, product: "x", tone: "custom", tone_custom: " " })).toBe(false);
});
test("score100 rounds to a whole number", () => { expect(score100(0.714)).toBe(71); expect(score100(0.995)).toBe(100); });
test("weightsLine lists weights as whole percents, largest first", () => {
  expect(weightsLine({ likes: 0.1, comments: 0.1, shares: 0.8 })).toBe("80 % shares, 10 % comments, 10 % likes");
  expect(weightsLine({})).toBe("");
});
test("bestScore is the first variant's score, or null when unscored", () => { /* scored → 0.71, unscored → null */ });
test("normalizeText collapses whitespace and line breaks", () => { expect(normalizeText("  a \n\n b\t c ")).toBe("a b c"); });
test("fitInsert keeps the part that fits and turns line breaks into spaces", () => {
  expect(fitInsert("x".repeat(195), 0, "abcdefgh", 200)).toBe("abcde");
  expect(fitInsert("x".repeat(195), 5, "abcdefgh", 200)).toBe("abcdefgh");   // replacing a 5-char selection
  expect(fitInsert("", 0, "a\nb", 200)).toBe("a b");
  expect(fitInsert("x".repeat(200), 0, "a", 200)).toBe("");
});
test("atLeast waits for the slower of the promise and the delay", async () => {
  vi.useFakeTimers(); let done = false;
  atLeast(Promise.resolve(1), 1500).then(() => (done = true));
  await vi.advanceTimersByTimeAsync(1499); expect(done).toBe(false);
  await vi.advanceTimersByTimeAsync(1); expect(done).toBe(true);
  vi.useRealTimers();
});
```

```ts
// tests/unit/api.test.ts  (build Response objects with new Response(JSON.stringify(body), { status }))
test("422 validation lists field and reason", async () =>
  expect(await errorMessage(res(422, { detail: [{ loc: ["body", "product"], msg: "Field required" }] }))).toBe("product: Field required"));
test("string detail is shown as is (content filter, 429, 502)", async () =>
  expect(await errorMessage(res(429, { detail: "too many scripts requested from this address; try again in 12 s" }))).toMatch(/12 s/));
test("the planned M4.3 shape is read too", async () =>
  expect(await errorMessage(res(502, { error: { code: "model_unreachable", message: "model server down" } }))).toBe("model server down"));
test("anything else falls back to the status", async () => expect(await errorMessage(new Response("oops", { status: 500 }))).toBe("API error 500"));
test("network failure names the API URL", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  await expect(generate(EMPTY_BRIEF)).rejects.toThrow("Can't reach the API at http://localhost:9000. Is it running? (make app)");
});
```

- [ ] **Step 2: Run to verify they fail**

Run: `npm test -- tests/unit/lib.test.ts tests/unit/api.test.ts`
Expected: FAIL, modules or exports not found.

- [ ] **Step 3: Implement the helpers and update `api.ts`**

`weightsLine` sorts by weight descending, ties in the order shares, comments, likes. `atLeast` is `Promise.all([p, delay(ms)])` for success and also delays a rejection until `ms` has passed.

- [ ] **Step 4: Run to verify they pass**

Run: `npm test`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/frontend/src/lib src/frontend/src/api.ts src/frontend/tests/unit
git commit -m "[M4.2] frontend helpers: brief cleanup, scores, text limits, minimum loading time, API errors"
```

---

### Task 3: InlineField

**Files:**
- Create: `src/components/InlineField.tsx`
- Test: `tests/unit/InlineField.test.tsx`

**Interfaces:**
- Consumes: `normalizeText`, `fitInsert`, `COUNTER_FROM`.
- Produces: `InlineField(props: { value: string; onChange: (text: string) => void; label: string; placeholder: string; max: number; onCounter?: (label: string | null) => void; autoFocus?: boolean; onBlur?: (text: string) => void; className?: string })`. Renders `<span role="textbox" aria-label={label} contentEditable="plaintext-only" data-placeholder={placeholder}>`; `aria-invalid` is not used.

- [ ] **Step 1: Write the failing tests**

```tsx
test("typing reports text up", async () => { /* type "Brewly" → onChange last called with "Brewly" */ });
test("Enter ends editing instead of adding a line", async () => {
  /* focus, type "abc{Enter}" → textContent "abc", document.activeElement is not the field */
});
test("pasting multi-line text inserts one line, cut to the limit", async () => {
  /* max 10, value "", paste "first line\nsecond line" → onChange("first line") */
});
test("the counter shows only near the limit", async () => {
  /* max 200, value of 179 chars, type 1 → onCounter("180 / 200"); with 150 chars → onCounter(null) */
});
test("blur collapses whitespace", async () => { /* value "a  b " → blur → onChange("a b") and onBlur("a b") */ });
test("a value changed from outside replaces the text", () => { /* rerender with value "New" → textContent "New" */ });
```

- [ ] **Step 2: Run to verify they fail**

Run: `npm test -- tests/unit/InlineField.test.tsx` — Expected: FAIL, module not found.

- [ ] **Step 3: Implement**

Uncontrolled span (ref): set `textContent` from `value` only when it differs from what the span shows, so typing never re-renders the caret away. Handle `beforeinput` (insert types except paste: if `data` is longer than `fitInsert(...)` allows, `preventDefault()` and insert the fitted part), `paste` (`preventDefault()`, insert `fitInsert(text, clipboard text)`), and `keydown` Enter (`preventDefault()`, `blur()`). Insert text at the caret with the Selection/Range API (`deleteContents`, `insertNode`, collapse after), not `document.execCommand` (deprecated, absent in jsdom). Classes: `bg-pill hover:bg-pill-hover rounded-[10px] px-[.4em] py-[.12em] font-semibold [box-decoration-break:clone] [-webkit-box-decoration-break:clone] [overflow-wrap:anywhere] focus:bg-white focus:outline-none` plus the accent outline and ring on focus; when empty, white with a dashed `pill-dash` outline and the placeholder via `empty:before:content-[attr(data-placeholder)]` in `pill-placeholder`.

- [ ] **Step 4: Run to verify they pass** — Run: `npm test` — Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/frontend/src/components/InlineField.tsx src/frontend/tests/unit/InlineField.test.tsx
git commit -m "[M4.2] InlineField: editable text that wraps with the sentence"
```

---

### Task 4: ChoicePill and ToneField

**Files:**
- Create: `src/components/ChoicePill.tsx`, `src/components/ToneField.tsx`
- Test: `tests/unit/ChoicePill.test.tsx`

**Interfaces:**
- Consumes: shadcn `Select` (`@/components/ui/select`), `Option`, `TONE_OPTIONS`, `CUSTOM_TONE`, `TONE_LIMIT`, `InlineField`.
- Produces:
  - `ChoicePill<V extends string | number>(props: { label: string; value: V; options: Option<V>[]; onChange: (v: V) => void; onCustom?: () => void })`. The trigger is the pink pill (value text + small accent chevron, `aria-label={`${label}: ${optionLabel}`}`); content uses `position="popper"`, `align="start"`, `sideOffset={8}`; each item shows label and hint, the selected one a raspberry check. With `onCustom`, a separator and a `CUSTOM_TONE` item follow; choosing it calls `onCustom()` instead of `onChange`.
  - `ToneField(props: { tone: Tone; toneCustom: string | null; onChange: (tone: Tone, toneCustom: string | null) => void })`: a `ChoicePill` for the four tones; after "Describe your own…" it shows an `InlineField` (label "Tone, in your words", placeholder "describe the tone", `max` `TONE_LIMIT`, `autoFocus`) and reports `("custom", text)`; blurring it empty restores the previous tone.

- [ ] **Step 1: Write the failing tests**

```tsx
test("picking an option calls onChange with its value", async () => { /* open "Length: 30-second", click "60-second" → onChange(60) */ });
test("each option shows its hint and the selected one is marked", async () => { /* "One idea, fast" visible; 30-second has aria-selected="true" */ });
test("keyboard: Enter opens, arrows move, Enter picks, Escape closes", async () => {
  /* focus the Length pill, {Enter} → listbox visible; {ArrowDown}{Enter} → onChange(60);
     reopen, {Escape} → listbox gone and focus back on the pill */
});
test("ToneField: describing your own tone sends tone 'custom' with the text", async () => {
  /* choose "Describe your own…", type "deadpan" → onChange("custom", "deadpan") */
});
test("ToneField: leaving the custom text empty restores the previous tone", async () => {
  /* tone "bold": choose "Describe your own…", blur without typing → last onChange("bold", null),
     and the pill shows "bold" again */
});
```

(Radix Select in jsdom needs `Element.prototype.hasPointerCapture`, `scrollIntoView` and `releasePointerCapture` stubs; add them to `tests/setup.ts`.)

- [ ] **Step 2: Run to verify they fail** — Expected: FAIL, modules not found.
- [ ] **Step 3: Implement** both components, restyling shadcn's `SelectContent` / `SelectItem` with our tokens (white card, 12 px radius, soft shadow, `bg-pill` for the highlighted item). Radix Select values are strings: pass `String(option.value)` and map the chosen string back to the option's typed value; the custom item uses the value `"__custom__"`.
- [ ] **Step 4: Run to verify they pass** — Run: `npm test` — Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add src/frontend/src/components/ChoicePill.tsx src/frontend/src/components/ToneField.tsx src/frontend/tests
git commit -m "[M4.2] ChoicePill and ToneField: pink pills with our own menus"
```

---

### Task 5: Brief screen and grain background

**Files:**
- Create: `src/lib/env.ts`, `src/hooks/useReducedMotion.ts`, `src/components/GrainBackground.tsx`, `src/components/AppHeader.tsx`
- Rewrite: `src/components/BriefForm.tsx`
- Modify: `src/App.tsx` (render the new header, background and form; the script and history screens stay old until Tasks 7–8)
- Test: `tests/unit/BriefForm.test.tsx`, `tests/unit/GrainBackground.test.tsx`

**Interfaces:**
- Consumes: `ChoicePill`, `ToneField`, `InlineField`, `LENGTH_OPTIONS`, `GOAL_OPTIONS`, `TEXT_LIMIT`, `canGenerate`, shadcn `Textarea` and `Button`.
- Produces:
  - `hasWebGL2(): boolean` (cached; `false` when `canvas.getContext("webgl2")` is null or throws).
  - `useReducedMotion(): boolean`.
  - `GrainBackground(props: { visible: boolean })`: fixed band, 46 vh, `MeshGradient` with spec 5.2's colors and parameters, `speed` 0.25 (0 when reduced motion or not visible), CSS overlay fading to white; `opacity-0` with a 0.5 s transition when not visible. Without WebGL2, or if the shader throws (error boundary), a static fallback `<div data-testid="grain-fallback">` with soft pink radial gradients. Its `maxPixelCount` is capped at `1920 * 1080`.
  - `AppHeader(props: { view: "brief" | "script" | "history"; historyCount: number; onNew: () => void; onHistory: () => void })`: logo image `/logo.png` (alt "ScriptCue", 22 px tall; until Task 9 a text wordmark is fine), "New script" and "History".
  - `BriefForm(props: { brief: Brief; onChange: (b: Brief) => void; onSubmit: (b: Brief) => void })`: spec 5.4 exactly, sentence "A [length] [tone] video about [product] for [audience], ranked by [goal].", help line "Click a pink word to change it." with the counter after it, the textarea "Anything it must say? Optional", Generate (disabled unless `canGenerate`) and "Takes about a minute. You get three versions, best first."

- [ ] **Step 1: Write the failing tests**

```tsx
test("the sentence becomes the right Brief", async () => {
  /* set product "Brewly", audience "students", length 60, tone bold, goal comments, details "x" → submit
     onSubmit called with { product: "Brewly", target_audience: "students", length_s: 60, tone: "bold",
     tone_custom: null, optimize_for: "comments", product_details: "x" } */
});
test("Generate is disabled until there is a product", () => { /* EMPTY_BRIEF → disabled; product "x" → enabled */ });
test("the counter appears next to the hint near the limit", async () => { /* product of 180 chars focused → "180 / 200" */ });
test("GrainBackground renders the shader, still under reduced motion", () => { /* data-speed "0.25"; with matchMedia reduce → "0" */ });
test("GrainBackground falls back without WebGL2", () => { /* mock hasWebGL2 → false → getByTestId("grain-fallback") */ });
```

- [ ] **Step 2: Run to verify they fail** — Expected: FAIL.
- [ ] **Step 3: Implement** the files above; `App.tsx` passes `visible={view === "brief"}` to `GrainBackground`.
- [ ] **Step 4: Run to verify they pass** — Run: `npm test && npm run build` — Expected: pass.
- [ ] **Step 5: Check in the browser** — Run the API (`make app`, or the dev server on :5173 with the API on :9000). Expected: the brief screen matches the prototype's first screen, menus open below their pills, long text wraps.
- [ ] **Step 6: Commit**

```bash
git add src/frontend
git commit -m "[M4.2] brief screen: sentence with pink pills, grain background"
```

---

### Task 6: GrainCard and the elapsed timer

**Files:**
- Create: `src/hooks/useElapsed.ts`, `src/components/GrainCard.tsx`
- Test: `tests/unit/GrainCard.test.tsx`

**Interfaces:**
- Consumes: `fmtTime` (`format.ts`), `fmtSpan`, `useReducedMotion`, `hasWebGL2`.
- Produces:
  - `useElapsed(startedAt: number | null): string` — `"0:00"`, updated every 250 ms, `""` when `startedAt` is null.
  - `GrainCard(props: { phase: "loading" | "done"; startedAt: number | null; hook: TimedText | null; score: number | null; animate: boolean })`. Loading: 360 px tall, `MeshGradient` with spec 5.5's colors and parameters at `speed` 1.1 (0 under reduced motion), a frosted chip `role="status"` with "Writing three versions and keeping the best…" and the timer. Done: `speed` 0, the white veil (spec 5.6 stops), the cover ("Hook" in accent, the hook timecode in faint, the hook at 27 px semibold, max 68 % wide) and the badge (`score100(score)` in accent and "engagement score"; "unscored" when `score` is null); the card's height animates from 360 px to the cover's measured height over 0.75 s when `animate`, and is set directly otherwise. Same fallback rule as `GrainBackground`.

- [ ] **Step 1: Write the failing tests**

```tsx
test("loading shows the status chip and a running timer", async () => {
  /* fake timers, startedAt = now → role status contains "Writing three versions"; after 2 s → "0:02"; mesh data-speed "1.1" */
});
test("done freezes the grain and shows the hook and score", () => {
  /* phase done, hook "I stopped buying…", score 0.71 → text "I stopped buying…", "71", "engagement score"; data-speed "0"; no role status */
});
test("an unscored result says so on the card", () => { /* score null → "unscored" */ });
```

- [ ] **Step 2: Run to verify they fail** — Expected: FAIL.
- [ ] **Step 3: Implement.** If time runs short, the height animation is the first thing to drop (spec section 8): set the cover height directly and fade the text in.
- [ ] **Step 4: Run to verify they pass** — Run: `npm test` — Expected: pass.
- [ ] **Step 5: Commit**

```bash
git add src/frontend/src/hooks/useElapsed.ts src/frontend/src/components/GrainCard.tsx src/frontend/tests/unit/GrainCard.test.tsx
git commit -m "[M4.2] GrainCard: grain swirl while generating, frozen hook cover when done"
```

---

### Task 7: Script page, errors and the request lifecycle

**Files:**
- Rewrite: `src/components/ScriptView.tsx`
- Create: `src/components/BriefSummary.tsx`, `VersionList.tsx`, `ScriptRows.tsx`, `ScoreFooter.tsx`, `ErrorState.tsx`
- Modify: `src/App.tsx`
- Test: `tests/unit/ScriptView.test.tsx`, `tests/unit/App.test.tsx`

**Interfaces:**
- Consumes: `GrainCard`, `score100`, `weightsLine`, `scriptToText`, `fmtSpan`, `atLeast`, `MIN_LOADING_MS`, `cleanBrief`, `generate`, `addToHistory`, sonner `toast`, shadcn `Tooltip`.
- Produces:
  - `type Result = { status: "loading"; startedAt: number } | { status: "error"; message: string } | { status: "done"; response: GenerateResponse; animate: boolean }` (exported from `ScriptView.tsx`).
  - `ScriptView(props: { brief: Brief; result: Result; selectedId: string; onSelect: (id: string) => void; onRegenerate: () => void; onEditBrief: () => void })`: spec 5.5–5.6. Sidebar: `BriefSummary({ brief })` (one sentence ending "ranked by <goal>.", product and audience in bold, custom tone text when tone is custom), "Edit brief", "Versions" with `VersionList({ variants, selectedId, onSelect })` (hidden while loading; "Version A" + `score100` or "unscored"), and the meta line "Written by {model} and ranked by scorer {scorer}, in {seconds} s." ("not ranked" when `scorer` is null). Sheet: header ("Version A", Regenerate, Copy script with toast "Copied"), `GrainCard`, `ScriptRows({ script })` (scenes + CTA, timecode gutter, "Shot" / "On screen" line, hashtags under the CTA), `ScoreFooter({ variant })` (Shares, Comments, Likes as `score100`; "Score: {weightsLine} (ranked by {goal}). Each number is a percentile against videos the model was trained on; small gaps are noise."; unscored: "Unscored: no scorer model is loaded, or it failed on this request (see the API log).") and the sample notice when `model === "mock"`. Errors replace the card with `ErrorState({ message, onRetry, onEditBrief })` ("Try again", "Edit brief").
  - `App`: `run(brief)` sets `{ status: "loading", startedAt: Date.now() }`, awaits `atLeast(generate(cleanBrief(brief)), MIN_LOADING_MS)`, ignores the answer if a newer run started (`latestRun`), then `{ status: "done", response, animate: true }` and `addToHistory`; opening a History entry sets `animate: false`.

- [ ] **Step 1: Write the failing tests**

```tsx
// ScriptView.test.tsx — fixtures: a scored 3-variant response, a 1-variant response, an unscored response, an old sample entry
test("lists only the versions the API returned", () => { /* 1 variant → one "Version A", no "Version B" */ });
test("unscored: list and card say unscored, the footer explains, no NaN", () => { /* … not /NaN/ */ });
test("the footer shows percentiles and the weights", () => { /* "79", "41", "34", "80 % shares, 10 % comments, 10 % likes" */ });
test("an old mock entry shows the sample notice and opens without animation", () => { /* animate false → card height set, notice text */ });
test("Copy script copies the selected version as text and confirms", async () => { /* clipboard.writeText called with scriptToText(...), "Copied" */ });
test("an error shows the message with Try again and Edit brief", async () => {
  /* result { status: "error", message: "model server down" } → text "model server down", no mesh;
     click "Try again" → onRegenerate called; click "Edit brief" → onEditBrief called */
});

// App.test.tsx — mock generate with deferred promises
test("the loading state lasts at least 1.5 s", async () => { /* resolves at 10 ms → still loading at 1499 ms, done at 1500 ms */ });
test("a newer request wins over a late older one", async () => {
  /* run A (deferred), Edit brief, run B (deferred); resolve B then A → the page shows B's hook */
});
test("a finished generation is saved to history", async () => { /* history count goes from 5 to 6 */ });
```

- [ ] **Step 2: Run to verify they fail** — Expected: FAIL.
- [ ] **Step 3: Implement** (sidebar `w-[270px] bg-side border-r border-line`, sheet max 780 px).
- [ ] **Step 4: Run to verify they pass** — Run: `npm test && npm run build` — Expected: pass.
- [ ] **Step 5: Check in the browser** with `MODEL_MODE=mock` (and `local` if Ollama is available): generate, watch the card freeze and shrink, switch versions, copy, regenerate, edit the brief; stop the API to see the network error.
- [ ] **Step 6: Commit**

```bash
git add src/frontend
git commit -m "[M4.2] script page: versions sidebar, grain card to cover, rows, score footer, errors"
```

---

### Task 8: History and empty states

**Files:**
- Rewrite: `src/components/HistoryView.tsx`
- Create: `src/components/EmptyState.tsx`
- Test: `tests/unit/HistoryView.test.tsx`, `tests/unit/history.test.ts`

**Interfaces:**
- Consumes: `HistoryEntry`, `loadHistory`, `addToHistory`, `clearHistory`, `score100`, `bestScore`.
- Produces: `HistoryView(props: { entries: HistoryEntry[]; onOpen: (e: HistoryEntry) => void; onClear: () => void; onNew: () => void })` per spec 5.7 ("History", "Saved in this browser only. Last 20 scripts.", "Clear history"; rows with product, "sample" tag, options, best hook in quotes, best score, date); `EmptyState(props: { message: string; actionLabel: string; onAction: () => void })`, used with "No scripts yet." / "New script".

- [ ] **Step 1: Write the failing tests**

```tsx
test("rows show product, sample tag, hook and best score", () => { /* SAMPLE_HISTORY[0] → "Glow serum", "sample", its hook, score100 */ });
test("clicking a row opens it", async () => { /* onOpen called with the entry */ });
test("no entries shows the empty state", async () => { /* "No scripts yet." and New script → onNew */ });
// history.test.ts
test("first load seeds the 5 samples; an entry without candidates still loads", () => {
  /* empty localStorage → loadHistory().length 5; store one entry whose response has no `candidates`
     → loadHistory()[0].response.variants[0].id === "A" */
});
test("adding keeps at most 20 entries, newest first", () => { /* add 25 → length 20, newest first */ });
```

- [ ] **Step 2: Run to verify they fail** — Expected: FAIL (the history tests may already pass; keep them as regression tests).
- [ ] **Step 3: Implement**; `App` renders `HistoryView` on the white page (no grain).
- [ ] **Step 4: Run to verify they pass** — Run: `npm test` — Expected: pass.
- [ ] **Step 5: Commit**

```bash
git add src/frontend
git commit -m "[M4.2] history screen and empty state in the new style"
```

---

### Task 9: Logo, small screens, cleanup and full check

**Files:**
- Create: `public/logo.png`, `public/favicon.png`
- Modify: `src/components/AppHeader.tsx`, components touched by breakpoints
- Delete: `src/styles.css`

- [ ] **Step 1: Cut out the logo**

Source: `/Users/nate/dev/academic/Toktik/docs/design/brand/ScriptCue.png` (not in git). Make the pink background transparent (pixels within a small distance of the corner color → alpha 0, soft edge), crop to content, save `public/logo.png` (height 88 px, shown at 22 px) and a square `public/favicon.png` (mascot only, 64 px). A one-off: `uv run --with pillow python -c "…"`; note the source and method in the frontend README.

- [ ] **Step 2: Breakpoints (spec 5.9)**

Below 900 px the sidebar stacks above the sheet; below 640 px the sentence is 22 px and the page padding 16 px.

- [ ] **Step 3: Remove the old styles and format**

Delete `src/styles.css` and its import; remove leftover classes. Run `npm run format`, then `npm run lint`. Expected: no lint errors.

- [ ] **Step 4: Full check**

Run: `npm test && npm run build`, then from the repo root `docker compose build frontend && make app`.
Expected: tests pass, the image builds, http://localhost:3000 works. Then in the browser at 1440 × 900 and 375 × 812: every state in spec 5.4–5.8 (brief, menus, custom tone, long example with 200-character product and audience, loading, cover, version switch, copy, unscored, sample notice, network error, history, empty history), keyboard only through the brief, reduced motion on, and no sideways scrolling. Compare against `docs/ms4/redesign_prototype.html` and the tells in spec section 1.

- [ ] **Step 5: Commit**

```bash
git add src/frontend
git commit -m "[M4.2] logo, small-screen layout, remove the old stylesheet"
```

---

### Task 10: Docs and evidence

**Files:**
- Modify: `src/frontend/README.md`, `README.md` (App section), `docs/decisions.md`, `docs/status.md`
- Create: `docs/ms4/screenshots/*.png`

- [ ] **Step 1: Screenshots** of every state from Task 9 Step 4 at 1440 × 900 into `docs/ms4/screenshots/` (names `brief.png`, `brief-menu.png`, `brief-long.png`, `generating.png`, `script.png`, `script-unscored.png`, `error.png`, `history.png`, `history-empty.png`).
- [ ] **Step 2: README** — `src/frontend/README.md`: new structure (file map above), `npm test` / `npm run lint` / `npm run format`, the Paper Shaders fallback, the logo source; root `README.md` App section: one paragraph and a screenshot link.
- [ ] **Step 3: Decisions and status** — `docs/decisions.md` rows dated 2026-11-26: (1) frontend redesign per `docs/ms4/frontend_redesign.md` on Tailwind + shadcn/ui + Paper Shaders; (2) TypeScript pinned to 6.0.3 because typescript-eslint requires `<6.1.0` and TypeScript 7 has no JS API; (3) the goal is shown as "ranked by", following the 2026-10-23 row. `docs/status.md`: tick M4.2 with one line (what, where).
- [ ] **Step 4: Verify** — Run: `cd src/frontend && npm test && npm run lint && npm run format:check`; from the root `uv run pytest -q` (API untouched, must still pass). Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add docs src/frontend/README.md README.md
git commit -m "[M4.2] docs: frontend README, decisions, status, screenshots"
```
