# frontend (M2.13)

React + Vite + TypeScript. Two screens: the campaign brief (`components/BriefForm.tsx`) and the
generated script (`components/ScriptView.tsx`), plus a History tab (`components/HistoryView.tsx`;
past generations in the browser's localStorage via `history.ts`, seeded with 5 samples from
`sampleHistory.ts`); `App.tsx` switches between them and holds the state. `api.ts` is the only file that talks to the API; `types.ts` mirrors `src/shared/schemas.py`
(change both together). Styles come from the MS1 wireframe (`docs/design/wireframe/`).

```bash
make app          # Docker: nginx on http://localhost:3000, API on :9000

# or a dev server with hot reload (API must be running on :9000):
cd src/frontend && npm install && npm run dev     # http://localhost:5173
npm run build     # type-check + production build into dist/
```

The API URL is baked in at build time: `VITE_API_URL` (default `http://localhost:9000`,
set as a build arg in `docker-compose.yml`).

**On Cloud Run** (`scriptcue-web`, public): `make push-web` builds the image with
`VITE_API_URL` = the deployed API's URL and pushes it (fast on a Mac: the Node stage runs on the
build machine's own platform), `make deploy-web` deploys it on port 3000. The browser then calls
the API directly, so the API's `CORS_ORIGINS` must list the frontend's URLs; `make deploy-api`
sets both of them (Cloud Run gives every service two). See `docs/deploy.md`.
