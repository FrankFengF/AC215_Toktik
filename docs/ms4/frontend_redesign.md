# MS4 frontend redesign (M4.2)

Owner: Nate. Status: design for approval (2026-11-26); every choice in section 4 was made by Nate. Plan step: M4.2 "frontend polish". The look
was chosen with Nate in a series of clickable prototypes. The final one is
[redesign_prototype.html](redesign_prototype.html): open it in Chrome to see every screen and the
motion. It is a throwaway sketch, not app code.

## 1. Intent

The app works end to end, but its look reads as generated: a near-black background with one neon
pink accent, `01 / BRIEF` all-caps labels, monospace data labels, meta lines joined with dots,
`→` on buttons and the same rounded card around everything. Nate's words: it feels "plastic, like
AI made it". MS4 is the milestone where the frontend is graded (usability, loading / error / empty
states, a screenshot or demo of the UI with the API), and the same UI goes on stage at the
Showcase on 12/10.

The redesign gives ScriptCue a calm, modern SaaS look with one distinctive moment, the grain
gradient, and makes the brief faster to fill in. It does not change what the app does.

## 2. Goals, non-goals, anti-goals

**Goals**

- G1. A light, minimal look: white page, one accent (the logo's raspberry), one typeface, hierarchy
  from type and spacing instead of boxes.
- G2. A brief that reads as one sentence the user completes, with every editable part obviously
  clickable.
- G3. A grain-gradient background and a grain "swirl" loading animation that make the 60–100 s
  wait feel intentional.
- G4. The generated script laid out like a script document that is easy to read and copy.
- G5. Clear loading, error and empty states (course requirement).
- G6. Code split into small components with tests, so M4.5 (CI) and M4.6 (tests) have units to
  test and every teammate can explain the code.

**Non-goals**

- Any API, schema or backend change. `types.ts` keeps mirroring `src/shared/schemas.py`.
- New features: editing a script, exporting files, accounts, server-side history.
- Deploying the new frontend to Cloud Run (`make push-web deploy-web`). That happens after the PR
  is merged and Nate says so.
- A tuned phone layout. Desktop is required; phones only need to be usable (section 5.9).

**Anti-goals** (failure even if it works)

- Any of the generated-look tells listed in section 1 coming back.
- Native `<select>` menus (the macOS menu breaks the look).
- Motion that crawls or swarms. An earlier prototype with hundreds of jittering dots was rejected
  as "gross".
- Long text breaking the sentence layout or overflowing the page.
- Breaking `make app` (one command, no manual setup), the Docker build, or the existing API tests.

## 3. Constraints

- **Deadline:** MS4 is due 2026-12-01 22:00 ET. The Showcase is 12/10.
- **Stack in place:** React 19 + TypeScript + Vite in `src/frontend/`, built by `npm ci && npm run
  build` in `src/frontend/Dockerfile` and served by nginx on :3000. `VITE_API_URL` is baked in at
  build time.
- **AGENTS.md:** everything in English; no over-abstracted framework code; every teammate must be
  able to explain each line in TF Q&A; add tests with new features; update the README.
- **History stays compatible:** `localStorage` key `scriptcue.history.v1`, same entry shape, the 5
  seeded samples, at most 20 entries.
- **Browsers:** current Chrome, Safari and Firefox on desktop. The background needs WebGL2, so it
  must fall back gracefully without it (section 5.2).

## 4. Approaches considered

Every row was a prototype Nate clicked through.

| Decision | Options shown | Picked | Why |
|---|---|---|---|
| Overall direction | A script page (document feel); B studio with a video timeline; C one centred column of large spoken lines | **A** | Easiest to read and copy; B and C felt ordinary |
| Background motion | Swarming dust that gathers into text lines; dot grid; floating motes; drifting strokes; **grain gradient** (from a reference site Nate shared) | **Grain gradient** | The dust was "gross", motes and strokes were "weird", the dot grid was only "OK". Nate liked the fine, shimmering grain |
| Loading animation | A grain swirl; B orbiting particles; C grain blob | **A grain swirl** | Same grain texture as the background, so the page has one visual language |
| Brief input | Sentence with underlined blanks; **sentence with filled pills**; labelled form with a live summary; one question at a time | **Pills** | Underlines did not look clickable; the form felt generic; one-at-a-time is slow for repeat use |
| Pill color | Pink pill, dark text; pink pill, raspberry text | **Pink pill, dark text** | The pink alone marks what is editable; more raspberry would fight the minimal look |
| Long text in a blank | Fixed width with "…"; **wraps with the sentence** | **Wraps** | A highlighter-style span that wraps like normal words. The box never grows taller, and the sentence stays one sentence |
| Text limit | 60 characters; **200** | **200** | Nate needs room for longer product and audience descriptions |
| Menus | Native `<select>`; **custom menu** | **Custom** | The native menu looks out of place |
| Grain on the script page | Band behind the whole page, dimmed; **grain only on the card** | **Card only** | With the band behind the header, the sidebar and the card, the layers felt confused |
| Motion after generating | Keep moving; **freeze** | **Freeze** | Moving grain next to text makes reading uncomfortable |
| Script page layout | **Sidebar (brief, versions) + sheet**; one column with version tabs | **Sidebar** | Nate prefers the three versions as a list on the left. The earlier split feeling came from the band running behind the header, sidebar and card, which is gone |
| Goal wording | "written to get more shares"; **"ranked by shares"** | **"ranked by"** | `optimize_for` only re-weights the ranking (and, with the fine-tuned model, no longer changes the prompt: decisions 2026-11-25). The 2026-10-23 decision says its effect must not be presented as "optimised for your goal" |
| Card after loading | **A: freezes and shrinks into a still cover for the hook**; B: folds away, the hook becomes the first row | **A, still cover** | Loading and result are one card, so nothing jumps; the hook gets the most room; nothing moves while reading |
| Stack | Plain CSS (current); **Tailwind + shadcn/ui**; Tailwind only; MUI / Chakra | **Tailwind + shadcn/ui** | Nate does not want hand-written HTML/CSS/JS. shadcn gives accessible menus, toasts and skeletons whose source sits in the repo. MUI / Chakra have a strong default look that is hard to escape |
| Shader effects | Hand-written WebGL; **Paper Shaders** (`@paper-design/shaders-react`) | **Paper Shaders** | It is what the reference site uses, it is a React component, Apache-2.0, and supports React 19 |

## 5. Design

### 5.1 Visual system

Colors (Tailwind theme tokens; names are suggestions):

| Token | Value | Use |
|---|---|---|
| `ink` | `#1D1D1F` | Text, primary button |
| `ink-2` | `#44444B` | Secondary text |
| `muted` | `#6B6B73` | Labels, hints |
| `faint` | `#9A9AA2` | Timecodes, meta |
| `line` | `#ECECEF` | Dividers, borders |
| `accent` | `#B92352` | The logo's raspberry: focus rings, the hook timecode, the lead score, the menu check, links |
| `pill` / `pill-hover` | `#FBEEF2` / `#F7E0E8` | Editable parts of the brief, menu highlight |
| `pill-placeholder` / `pill-dash` | `#C58AA0` / `#E3A6BB` | Empty field text and outline |
| focus ring | `rgba(185,35,82,.14)`, 4–5 px | Around anything focused |

- **Type:** Schibsted Grotesk (400 / 500 / 600 / 700), one family for everything. Scale: brief
  sentence 30 px, hook on the cover 27, spoken lines 17, body 15, small 14 / 13. Tabular figures
  only for scores.
- **Radius:** pills 10 px, buttons 8–9 px, menus 12 px, the grain card 18 px.
- **Rules (anti-goals):** no all-caps labels, no monospace, no `→` in buttons, no text joined with
  middle dots, no emoji, no gradients other than the shader.

### 5.2 Grain gradient background

- Paper Shaders `MeshGradient`, fixed to the top of the viewport, 46 vh tall, behind everything
  (`pointer-events: none`), fading to white with a CSS gradient overlay (transparent at 0 %,
  `rgba(255,255,255,.35)` at 45 %, white at 92 %).
- Parameters from the prototype: `colors ["#ffffff", "#f5c4d4", "#fff4f7", "#e48aa8", "#f2e2f2"]`,
  `distortion 0.85`, `swirl 0.2`, `grainMixer 0.3`, `grainOverlay 0.28`, `speed 0.25`.
- **Only on the brief screen.** When Generate is pressed the band fades out (0.5 s) and stops;
  the generating and script screens have a plain white page, and so does History. The only grain
  there is the card in 5.5.
- `prefers-reduced-motion`: `speed 0`, a still frame.
- **No WebGL2 (or the shader fails):** render a static CSS stand-in (two or three soft pink radial
  gradients) instead of crashing. Tests (jsdom) have no WebGL, so tests mock the shader component.
- Keep GPU load modest: cap the rendered pixel count (the component's `maxPixelCount`), since the
  band is decorative.

### 5.3 Header

The logo at the left (section 5.11), "New script" and "History" at the right. No background of its
own; on the brief screen the band shows through, elsewhere it sits on white.

### 5.4 Brief screen

A centred column (max 780 px), vertically centred:

> New script
> A **[30-second ▾]** **[playful ▾]** video about **[Brewly cold brew kit]** for **[college
> students]**, ranked by **[shares ▾]**.
> Click a pink word to change it.
> *Anything it must say? Optional* [textarea]
> [Generate script] Takes about a minute. You get three versions, best first.

**Menu pills** (length, tone, ranked by): a pink pill with the value and a small raspberry chevron.
Clicking opens a custom menu below it (white card, 12 px radius, soft shadow). Each option has its
value and a one-line hint; the selected option shows a raspberry check; the hovered or
keyboard-active option gets the pink background. Keyboard: Enter / Space / ↓ opens, ↑ ↓ moves,
Enter picks, Esc closes, Tab moves on. A click outside closes.

| Menu | Options (hint) |
|---|---|
| Length | 15-second (One idea, fast) · 30-second (Hook, two or three scenes, a call to action) · 60-second (Room for a short story) |
| Tone | playful (Light and funny) · informative (Clear facts, calm pace) · emotional (Personal and heartfelt) · bold (Direct and punchy) · then a divider and **Describe your own…** (Type the tone in your words) |
| Ranked by | shares (Reach new viewers) · comments (Spark conversation) · likes (Quick approval) |

**Describe your own…** turns the tone pill into an inline text field (below), placeholder
"describe the tone", 80 characters. Leaving it empty restores the previous tone.

**Inline text fields** (product, audience, custom tone): an inline, editable span, not an `<input>`.
It wraps with the sentence like normal words, and its pink background follows each line
(`box-decoration-break: clone`), so long text never makes a box grow taller.

- Focus: white background with a raspberry outline and ring on every line.
- Empty: white with a dashed pink outline, placeholder in pink-grey ("your product", "who it's for").
- Product is required. While it is empty, Generate is disabled. Audience may be empty.
- Limit 200 characters (custom tone 80). A quiet `183 / 200` appears next to the hint only from
  20 characters before the limit. Typing or pasting past the limit keeps the part that fits.
- Enter ends editing instead of adding a line. Paste is plain text, with line breaks turned into
  spaces. Whitespace is collapsed and trimmed on blur.

**Mapping to `Brief`** (unchanged API):

| UI | `Brief` field |
|---|---|
| Length pill | `length_s`: 15 / 30 / 60 |
| Tone pill | `tone`; a custom tone sends `tone: "custom"` and `tone_custom: <text>` |
| Product | `product` (trimmed) |
| Audience | `target_audience` (trimmed, may be `""`) |
| Ranked-by pill | `optimize_for` |
| Textarea | `product_details` |

"Edit brief" from the script page returns here with every value kept.

### 5.5 Generating state

- The brief fades up and out (about 0.4 s) and the page grain fades out. The page is white.
- The script page layout appears (5.6): the sidebar shows the brief and "Edit brief"; the version
  list, the title, Regenerate and Copy stay hidden until the answer arrives.
- In the sheet, the **grain card**: Paper Shaders `MeshGradient`, full sheet width, 360 px tall,
  18 px radius, hairline pink border, `colors ["#fff6f9", "#eea0b8", "#b92352", "#f8dbe4"]`,
  `distortion 1`, `swirl 0.8`, `grainMixer 0.35`, `grainOverlay 0.5`, `speed 1.1`. This is the only
  moving thing on the screen.
- On the card, bottom left, a small frosted chip: "Writing three versions and keeping the best…"
  and an elapsed timer (`0:42`), in an `aria-live` region. (The copy says "three" because
  `serving.n_variants` is 3; take the number from the response's variant count where one exists.)
- **Minimum time** (builder-check answer): the loading state stays at least 1.5 s, even if the API
  answers sooner. Only `mock` mode ever answers that fast, and without it the card would flash for
  one frame on `make app`.
- A newer request supersedes an older one (keep `App.tsx`'s `latestRun` guard).
- Reduced motion: the card is a still frame; the timer still counts.

### 5.6 Script page

Two columns: a 270 px sidebar (light grey `#FAFAFB`, hairline right border) and the script sheet
(max 780 px, centred in the width the sidebar leaves; changed 2026-11-28, it was left-aligned and
left a wide window empty on the right). The page itself is white, with no grain behind it.

**Sidebar:** "Brief" with the brief as one sentence, ending "…, ranked by shares." (product and audience in bold) and an "Edit
brief" link; "Versions" with Version A / B / C and each score as a whole number (0.71 → **71**),
the selected one in white with a hairline border and its score in raspberry; under the list one
quiet line naming the generator, the scorer and the time ("Written by qwen3.5:2b-q4_K_M and ranked
by scorer v1-vertex, in 84 s."). The app always shows which generator wrote a result (decided in
MS2).

**Sheet header:** the version's name ("Version A") with Regenerate (outline) and Copy script
(dark) at the right. Copy uses the existing `scriptToText` and confirms with a short "Copied"
toast. Switching versions in the sidebar swaps the header, the card text, the score and the rows.

**The card after loading** becomes a still cover for the hook:

1. The grain **freezes** where it is (`speed 0`). From here on nothing on the page moves.
2. A white veil fades in over the left two-thirds of the card (left to right: white 94 % → 86 % at
   48 % → 15 % at 82 % → clear), so text there sits on near-white and the frozen swirl stays visible
   on the right.
3. The card shrinks (about 0.75 s, ease-out) to fit its content: "Hook" in raspberry with the
   hook's timecode in grey, then the hook at 27 px semibold, max 68 % of the card's width. At the
   top right, a frosted badge with the engagement score (**71**, raspberry) and "engagement score"
   under it.
4. The rows fade in below.

**Rows:** one per scene and one for the CTA, each with a timecode gutter (82 px, `0:03–0:11`,
grey) and the spoken line at 17 px with a grey line under it ("**Shot** Overhead, mason jar on a
dorm desk   **On screen** No machine needed"; for the CTA, the hashtags). Hairlines between rows.

**Bottom line:** Shares, Comments and Likes as whole numbers, and how the score is made and read:
"Score: 80 % shares, 10 % comments, 10 % likes (ranked by shares). Each number is a percentile
against videos the model was trained on; small gaps are noise." The weights come from
`VariantScore.weights` and stay visible, as decided on 2026-10-23 ("the three predicted
percentiles and the weights behind the score … shown").

- **Unscored** (no scorer, or it failed): the version list and the card say "unscored", and the
  bottom line says why in one sentence.
- **Sample output** (`model === "mock"`): a quiet notice above the rows, as today: the scripts are
  templates, only the scores are real.
- **Opened from History:** the page appears directly in its final state (still card, no
  animation).

The old proportional timeline bar is dropped; the timecode gutter does its job.

### 5.7 History screen

Same column width as the brief. "History", with "Saved in this browser only. Last 20 scripts."
under it and "Clear history" at the right. Each row is a button: product (semibold) with a
"sample" tag when seeded, the brief options in grey, the best version's hook in quotes, and at the
right the best score and the date. Clicking reopens the result without calling the API.

**Empty:** "No scripts yet." and a "New script" button.

### 5.8 Errors

Shown in the sheet in place of the grain card (no grain), with a "Try again" button that resends the same brief and an
"Edit brief" link. Messages say what happened and what to do:

| Case | Message |
|---|---|
| Network error | Can't reach the API at `<VITE_API_URL>`. Is it running? (`make app`) |
| 422 validation | The field and the reason, from FastAPI's `detail` list |
| 422 content filter | The API's own sentence ("this brief cannot be used: …") |
| 429 | The API's sentence, which says how many seconds to wait (`Retry-After`) |
| 501 / 502 | The API's `detail` (e.g. the model server cannot be reached) |
| Anything else | `API error <status>` |

`api.ts` reads FastAPI's `detail` (string, or the validation list). If the API later moves to plan
M4.3's `{"error": {"code", "message"}}`, it reads `error.message` as well; no M4.3 work exists
yet, so today's shape is the one tested. Streaming (`/v1/generate/stream`) is out of scope.

### 5.9 Smaller screens

- Below 900 px the sidebar moves above the sheet (brief and versions in one compact block).
- Below 640 px the brief sentence drops to 22 px and the page padding to 16 px.
- Nothing scrolls sideways at 375 px.

### 5.10 Accessibility

Visible focus ring everywhere; menus keyboard-operable with listbox semantics (shadcn / Radix);
inline fields are `role="textbox"` with an `aria-label`; the loading chip is `aria-live`; motion
respects `prefers-reduced-motion`; text contrast meets WCAG AA (the faint grey is for
non-essential meta only).

### 5.11 Logo

Use the raspberry mascot logo, the latest concept in Nate's `docs/design/brand/ScriptCue.png`
(not committed yet). Cut it out from its pink background into a transparent PNG for the header
(about 22 px tall, mascot plus wordmark) and a square favicon. Only those derived files go into
`src/frontend/public/`.

## 6. Code organization

Tailwind CSS v4 (Vite plugin) and shadcn/ui, initialised in `src/frontend/`. shadcn copies each
component's source into `src/components/ui/`, so the code sits in the repo and can be read.

```text
src/frontend/src/
├── main.tsx, App.tsx      App: current screen, request lifecycle (latestRun), history state
├── api.ts, types.ts       unchanged contract; api.ts keeps the error-message mapping (5.8)
├── history.ts, sampleHistory.ts, format.ts   kept
├── index.css              Tailwind import + theme tokens (5.1), font
├── lib/utils.ts           shadcn's cn() helper
└── components/
    ├── ui/                shadcn components, restyled with our tokens
    ├── GrainBackground    the band on the brief screen (5.2), with the CSS fallback
    ├── GrainCard          loading swirl + chip + timer, then the frozen hook cover (5.5, 5.6)
    ├── AppHeader
    ├── BriefForm          the sentence, details, Generate (5.4)
    ├── ChoicePill         pill + custom menu (length / tone / ranked by)
    ├── InlineField        the wrapping editable span (limit, Enter, paste, counter)
    ├── ScriptView         the generating / script page layout (5.5, 5.6)
    ├── BriefSummary, VersionList, ScriptRows, ScoreFooter
    ├── ErrorState, EmptyState
    └── HistoryView
```

Names follow plan M4.2 where they fit (BriefForm, ScriptView, VersionList for VariantTabs,
ScriptRows for SceneTable, ErrorState for ErrorBanner, EmptyState). `styles.css` and the DM Mono / Hanken Grotesk fonts are removed.

**React note for `InlineField`:** a `contenteditable` span must not be re-rendered from state while
the user types, or the caret jumps. Keep it uncontrolled (a ref), report text up on input, and
write `textContent` only when the value changes from outside (opening an entry from History).

**New dependencies** (pinned in `package-lock.json`): `tailwindcss` and `@tailwindcss/vite`;
what `shadcn init` adds (Radix packages, `class-variance-authority`, `clsx`, `tailwind-merge`,
`lucide-react`); `sonner` for the toast; `@paper-design/shaders-react` 0.0.82;
`@fontsource/schibsted-grotesk` (font served with the app, no Google Fonts request). Dev:
`vitest`, `@testing-library/react`, `@testing-library/user-event`, `jsdom`, and ESLint +
Prettier with `npm run lint` / `npm run format` (builder-check answer: set them up here, so the
frontend is formatted once, in this PR; the CI job that runs them is M4.5).

## 7. Tests and done criteria

**Tests** (Vitest + Testing Library, `npm test`; CI wiring is M4.5):

- `InlineField`: text beyond 200 is cut to fit, Enter does not add a line, a pasted multi-line
  text becomes one line, the counter shows only near the limit.
- `BriefForm`: the values become the right `Brief` (including a custom tone), Generate is disabled
  while the product is empty.
- `ChoicePill`: picks by mouse and keyboard, Esc closes.
- `api.ts`: the error messages of section 5.8.
- `history.ts`: old entries still load; adding keeps at most 20.
- `GrainCard`: shows the chip and timer while loading, the hook and score once done, and asks
  the shader for speed 0 when done.
- The two shader components are mocked in tests.

**Done when:**

1. `make app` starts everything; http://localhost:3000 shows the new brief, and a brief generates
   end to end against the API in `mock` mode (and in `local` mode when available).
2. `npm run build` (type check + build) and `npm test` pass; the Docker image builds.
3. Every state in sections 5.4–5.8 can be reached and looks like the prototype.
4. The tells in section 1 are gone (checked by eye against this document).
5. `src/frontend/README.md` describes the new structure; `docs/decisions.md` gets a row for the
   stack and Paper Shaders; screenshots of every state go to `docs/ms4/screenshots/`, where the
   M4.1 design doc (`docs/design/design_doc.md`, its own branch) picks them up.

## 8. Order of work, and what can slip

One PR (`feat/M4.2-frontend-redesign`), built in this order so the app keeps working after each
step:

1. Tailwind + shadcn + tokens + font; existing screens still render.
2. Brief screen (pills, menus, inline fields) and the API mapping, with tests.
3. Script page (sidebar, rows, bottom line), the generating state with the grain card, errors.
4. History, empty states, the grain background on the brief screen.
5. ESLint / Prettier pass, README, decisions row, screenshots.
6. Polish: the card-to-cover animation, the logo cutout and favicon, the phone layout.

If time runs out before 12/1, step 6 can move to the Showcase (12/10); without it the card simply
fades out after freezing and the hook shows as the first row (23 px semibold, raspberry timecode),
with the engagement score in the bottom line.

## 9. Left to the builder

- Select vs DropdownMenu vs Popover from shadcn for the menu pills, as long as 5.4's behaviour and
  look hold.
- Exact component boundaries inside the list in section 6.
- Easing and durations within the numbers above; small copy edits that keep the voice (plain,
  sentence case, no exclamation marks).
- Whether "Clear history" asks for confirmation.
- The exact static fallback for the background, and the shader pixel cap.
- Phone layout details beyond 5.9.
