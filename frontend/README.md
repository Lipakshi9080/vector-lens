# Vector Lens

Interactive Embedding Visualization & Semantic Retrieval Platform — React frontend.

This is the frontend only. It expects an existing FastAPI backend exposing
projection, retrieval, and metadata endpoints (see `src/api/`).

## Stack

React 19 · TypeScript · Vite · Tailwind CSS · shadcn/ui-style primitives ·
Plotly.js (`scattergl`) · Axios · TanStack Query · Zustand · Framer Motion

## Getting started

```bash
npm install
cp .env.example .env    # point VITE_API_BASE_URL at your FastAPI server
npm run dev
```

## Project structure

```
src/
  api/            Axios instance + one service module per backend concern
                  (projection, retrieval, metadata, images)
  components/     One folder per component, feature-based
  hooks/          React Query hooks wrapping the API layer
  pages/          Dashboard.tsx composes the full workspace layout
  store/          Zustand store — all cross-component UI state
  types/          Shared domain types mirroring backend response shapes
  utils/          Formatting + className helpers
```

## Backend contract — confirm before shipping

Every endpoint the frontend calls is marked with a `TODO` comment in
`src/api/*.ts` because the exact FastAPI routes weren't specified. Current
assumptions:

| Concern              | Assumed route              | File                    |
| --------------------- | --------------------------- | ------------------------ |
| Projection coordinates | `GET /projections`         | `src/api/projection.ts` |
| Retrieval search       | `POST /retrieval/search`   | `src/api/retrieval.ts`  |
| Backend health          | `GET /health`               | `src/api/retrieval.ts`  |
| Image metadata          | `GET /metadata/:id`         | `src/api/metadata.ts`   |
| Category list            | `GET /metadata/categories` | `src/api/metadata.ts`   |
| Image URLs                | static mount `/images/*`   | `src/api/images.ts`     |

Update these once the real backend routes are confirmed — no other file
needs to change, since every component consumes data through the typed
hooks in `src/hooks/`, never the API modules directly.

## Notes

- The embedding plot uses `scattergl` for large point counts and is
  code-split via a dynamic `import()` (see `EmbeddingPlot/PlotlyPlot.ts`)
  since Plotly is a heavy dependency. The plot's toolbar has explicit
  zoom in / zoom out / reset / download-as-PNG controls, in addition to
  Plotly's built-in scroll-to-zoom and lasso/box select.
- Dark mode is class-based (`.dark` on `<html>`) and persisted to
  `localStorage`; the default follows the OS preference on first load.
