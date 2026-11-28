# frontend (M2.13, redesigned in M4.2)

React 19 + TypeScript + Vite, styled with Tailwind CSS v4 and shadcn/ui, with the grain effects drawn
by [Paper Shaders](https://github.com/paper-design/shaders) (`@paper-design/shaders-react`). Three
screens: the brief (one sentence with pink parts to fill in), the generated script (versions in a
sidebar, the hook on a grain cover, the rest of the script and the scores), and History. The design
and every choice behind it: [docs/ms4/frontend_redesign.md](../../docs/ms4/frontend_redesign.md);
screenshots of every state: [docs/ms4/screenshots/](../../docs/ms4/screenshots/).

```bash
make app          # Docker: nginx on http://localhost:3000, API on :9000

# or a dev server with hot reload (API must be running on :9000):
cd src/frontend && npm install && npm run dev     # http://localhost:5173
npm test          # Vitest + Testing Library (tests/unit/)
npm run lint      # ESLint
npm run format    # Prettier (npm run format:check only checks)
npm run build     # type-check + production build into dist/
```

## Where things are

| Path                                               | What it does                                                                                                                                                                                     |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `src/App.tsx`                                      | Current screen, the request lifecycle (at least 1.5 s of loading; a newer request wins over a late older one), history                                                                           |
| `src/api.ts`, `src/types.ts`                       | The only code that calls the API; `types.ts` mirrors `src/shared/schemas.py` (change both together)                                                                                              |
| `src/history.ts`, `src/sampleHistory.ts`           | Past results in `localStorage` (`scriptcue.history.v1`, last 20, 5 seeded samples)                                                                                                               |
| `src/format.ts`                                    | Times, latency, the plain-text script for Copy                                                                                                                                                   |
| `src/lib/`                                         | Pure helpers: menu options and limits (`options.ts`), brief cleanup (`brief.ts`), score display (`score.ts`), text limits (`text.ts`), minimum loading time (`async.ts`), WebGL check (`env.ts`) |
| `src/hooks/`                                       | `useReducedMotion`, `useElapsed` (the loading timer)                                                                                                                                             |
| `src/components/BriefForm.tsx`                     | The brief sentence: `ChoicePill` (pill + menu), `ToneField` (tone or your own words), `InlineField` (editable text that wraps with the sentence)                                                 |
| `src/components/GrainBackground.tsx`               | The grain band at the top of the brief screen                                                                                                                                                    |
| `src/components/ScriptView.tsx`                    | The script page: `BriefSummary`, `VersionList`, `GrainCard` (loading swirl, then the frozen hook cover), `ScriptRows`, `ScoreFooter`, `ErrorState`                                               |
| `src/components/HistoryView.tsx`, `EmptyState.tsx` | History                                                                                                                                                                                          |
| `src/components/ui/`                               | shadcn/ui components (button, select, textarea, tooltip, sonner), kept as generated                                                                                                              |
| `src/index.css`                                    | Tailwind import and the design tokens (colors, font)                                                                                                                                             |
| `public/logo.png`, `public/favicon.png`            | The logo, cut out of `docs/design/brand/ScriptCue.png` (see below)                                                                                                                               |

## Notes

- **Grain effects need WebGL2.** Without it, or if a shader fails, both effects show a still CSS
  gradient instead (`ShaderBoundary.tsx`). With "reduce motion" turned on in the system, they stand
  still. Once a script is in, the card's grain freezes (`speed 0`), so nothing moves while reading.
- **Tests** run in jsdom, which has no WebGL and cannot type into editable text: `tests/setup.ts`
  replaces the shader with a plain `div` (its `data-speed` shows whether it moves), and the
  `InlineField` tests fire the browser's input events directly.
- **TypeScript is pinned to 6.0.x**: TypeScript 7 has no JavaScript API, which typescript-eslint
  needs (decisions.md 2026-11-26).
- **Logo:** `public/logo.png` and `public/favicon.png` were made once from the brand file by
  turning the pink background transparent (each pixel's opacity = how far it is from the pink
  toward the raspberry `#B92352`) and cropping; the favicon is the mascot alone.
- **Font:** Schibsted Grotesk ships with the app (`@fontsource/schibsted-grotesk`), so the page makes
  no request to Google Fonts.

The API URL is baked in at build time: `VITE_API_URL` (default `http://localhost:9000`,
set as a build arg in `docker-compose.yml`).

**On Cloud Run** (`scriptcue-web`, public): `make push-web` builds the image with
`VITE_API_URL` = the deployed API's URL and pushes it (fast on a Mac: the Node stage runs on the
build machine's own platform), `make deploy-web` deploys it on port 3000. The browser then calls
the API directly, so the API's `CORS_ORIGINS` must list the frontend's URLs; `make deploy-api`
sets both of them (Cloud Run gives every service two). See `docs/deploy.md`.
