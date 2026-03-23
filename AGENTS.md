# AGENTS.md

This repository is a TypeScript content moderation demo/control-plane with a local web UI, Adaline tracing, deterministic guardrails, and a vector-store-backed retrieval loop.

## Stack

- Node.js 20+
- pnpm 9.6.0
- TypeScript
- `tsx` for local execution
- Local web UI in `web/`
- Optional Postgres + pgvector via Docker Compose

## Repository Map

- `src/agent.ts`: moderation orchestration
- `src/guardrails.ts`: deterministic enforcement
- `src/tools.ts`: tool/signal gathering
- `src/vectorStore.ts`: retrieval and persistence
- `src/webServer.ts`: local demo server and APIs
- `web/`: browser UI
- `data/`: policy and case seed data
- `scripts/db/`: schema setup

## Commands

- Build: `pnpm build`
- Typecheck: `pnpm typecheck`
- Demo: `pnpm demo`
- Chat: `pnpm chat`
- Web: `pnpm web`
- Start DB: `pnpm db:up`
- Stop DB: `pnpm db:down`
- Seed DB: `pnpm db:seed`

## Working Agreement

- Keep the fixed moderation narrative intact: input validation, retrieval, tools, reasoning, and explanation.
- Preserve the separation between deterministic guardrails and model-based reasoning.
- Prefer changes that improve trace readability and operational clarity over clever abstractions.
- Never commit real credentials or environment secrets.

## Validation

- Run `pnpm typecheck` for code changes.
- Run the narrowest runtime flow that exercises the change: `pnpm demo`, `pnpm chat`, or `pnpm web`.
- If retrieval or persistence changes, validate both the configured backend path and seed-data assumptions.
