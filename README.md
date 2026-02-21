# Content Moderation Agent (P0 Demo)

A hackathon-ready TypeScript agent that performs content moderation and logs a full Adaline trace for every decision.

This repo is designed for a live demo: a user types content into a chat UI, the moderation agent runs end-to-end, you see a clear decision + explanation, and you can open Adaline to inspect the full trace (retrieval, tools, model reasoning, guardrails, and feedback loop).

## Public repo checklist

Before pushing this folder to GitHub:

1. Keep `.env` untracked and never commit real keys.
2. Use `.env.example` for placeholders only.
3. Rotate any keys that were previously exposed.
4. Keep prompts in Adaline production (`app.adaline.ai`) and reference them only by IDs in env vars.

## What it does

- Accepts content input and returns ALLOW/BLOCK/ESCALATE.
- Retrieves policies + similar past cases from a local vector store (Postgres + pgvector recommended; sqlite fallback).
- Runs deterministic guardrails, then a deployed Adaline prompt for reasoning.
- Logs a single trace with readable spans and evaluation-enabled model calls.
- Optionally persists newly-decided cases back into the vector store (feedback loop).

## High-level architecture

- **UI**: `web/index.html` (chat) + `web/admin.html` (review escalations)
- **Web server**: `src/webServer.ts` (serves UI + REST APIs)
- **Moderation agent**: `src/agent.ts` (the orchestration + Adaline trace)
- **Tools/signals**: `src/tools.ts` (script + language, content features, toxicity, PII, links, reputation, optional public APIs)
- **Guardrails**: `src/guardrails.ts` (deterministic overrides + enforcement)
- **Vector store**: `src/vectorStore.ts` (Postgres + pgvector via `POSTGRES_URL`, or sqlite via `data/vectorstore.sqlite`)
- **Seed corpora**: `data/policies.json`, `data/cases.json` (auto-upserted into the configured backend)

## How Adaline is used

- **Deployments**: Fetches the latest prompt deployments for planning (optional) + reasoning + explanation.
- **Traces & spans**: Emits Guardrail, Retrieval, Tool, and Model spans in a fixed narrative order.
- **Evaluations**: Model spans use `runEvaluation: true` so Adaline attaches evaluator results.

### Prompts (3 deployments)

- **Moderation planner prompt** (optional; Trust & Safety “orchestration planner”): produces STRICT JSON:
  - `topK`: number (1–12)
  - `tools`: list of tool names (subset of enabled tools)
  - `notes`: string (must always be present; use `""` if no notes)
- **Moderation reasoning prompt** (Trust & Safety “decision engine”): produces STRICT JSON:
  - `decision`: `ALLOW` | `BLOCK` | `ESCALATE`
  - `confidence`: number
  - `category`: string
  - `policyReferences`: string[]
  - `explanation`: short internal explanation (1–3 sentences)
- **User explanation prompt** (Trust & Safety “explain to end user”): produces STRICT JSON:
  - `explanation`: calm user-facing text (2–4 sentences) that does *not* mention internal tools/models/scores.

Planner schema gotcha:
- If you use OpenAI `response_format: { type: "json_schema" }` with `strict: true`, the schema effectively requires that *every* field be present.
- The planner prompt must always return `notes` (empty string is fine), otherwise the planner span will show schema validation errors and the agent will fall back to default planning.

## Install

```bash
pnpm install
```

## Configure

Copy `.env.example` to `.env` and fill in:

- `ADALINE_API_KEY`
- `ADALINE_PROJECT_ID`
- `ADALINE_DEPLOYMENT_ENVIRONMENT_ID`
- `ADALINE_MODERATION_PROMPT_ID`
- `ADALINE_EXPLANATION_PROMPT_ID`
- `ADALINE_PLANNER_PROMPT_ID` (optional; enables agentic planning)
- `OPENAI_API_KEY`

Optional:
- `ADALINE_BASE_URL`
- `OPENAI_BASE_URL`
- `PERSPECTIVE_API_KEY` (optional extra toxicity signal)
- `SAFE_BROWSING_API_KEY` (optional URL reputation)
- `MODERATION_TOP_K`
- `MODERATION_CONFIDENCE_THRESHOLD`
- `MODERATION_STREAM_MODELS`
- `MODERATION_STREAM_CHUNK_LIMIT`
- `MODERATION_SAVE_CASES`
- `ADALINE_FLUSH_INTERVAL_SECONDS`
- `VECTOR_STORE_BACKEND` (set to `postgres` to use local Postgres + pgvector)
- `POSTGRES_URL` (e.g. `postgresql://adaline:adaline@localhost:5432/moderation`)

### Create prompts in Adaline production

This repo does not store prompt content as code. Keep your prompt definitions in Adaline, deploy them, and only keep IDs in `.env`.

1. Open [app.adaline.ai](https://app.adaline.ai).
2. Create (or import) your `Content Moderation Agent` project.
3. Deploy all three prompts (`planner`, `decision`, `explanation`) to the same deployment environment (for example, `production`).
4. Copy the IDs into `.env`.

| `.env` key | Where to get it in Adaline |
| --- | --- |
| `ADALINE_PROJECT_ID` | Project settings / URL |
| `ADALINE_DEPLOYMENT_ENVIRONMENT_ID` | Deployments -> Environment ID |
| `ADALINE_MODERATION_PROMPT_ID` | Prompt ID for Moderation Decision Engine |
| `ADALINE_EXPLANATION_PROMPT_ID` | Prompt ID for Moderation Explanation |
| `ADALINE_PLANNER_PROMPT_ID` | Prompt ID for Moderation Planner (optional) |

Use `ADALINE_BASE_URL=https://api.adaline.ai/v2` for production.

## Minimal Adaline integration snippet

Use this pattern in your own backend service:

```ts
import { Adaline, Monitor } from "@adaline/client";
import { createConfiguration, DefaultApi, ServerConfiguration } from "@adaline/api";

const apiKey = process.env.ADALINE_API_KEY!;
const baseURL = process.env.ADALINE_BASE_URL ?? "https://api.adaline.ai/v2";
const projectId = process.env.ADALINE_PROJECT_ID!;
const envId = process.env.ADALINE_DEPLOYMENT_ENVIRONMENT_ID!;
const moderationPromptId = process.env.ADALINE_MODERATION_PROMPT_ID!;

const client = new Adaline({ apiKey, baseURL });
const logApi = new DefaultApi(
  createConfiguration({
    baseServer: new ServerConfiguration(baseURL, {}),
    authMethods: { bearerAuth: { tokenProvider: { getToken: () => apiKey } } },
  }),
);
const monitor = new Monitor({ api: logApi, projectId });

const moderationDeployment = await client.getLatestDeployment({
  promptId: moderationPromptId,
  deploymentEnvironmentId: envId,
});

const trace = monitor.logTrace({
  name: "content_moderation",
  status: "pending",
  attributes: { app_name: "my_backend_service" },
});
trace.logSpan({
  name: "planning_phase",
  status: "success",
  content: { type: "Function", input: "{}", output: "{}" },
});
trace.logSpan({
  name: "decision_phase",
  status: "success",
  promptId: moderationPromptId,
  deploymentId: moderationDeployment.id,
  runEvaluation: true,
  content: { type: "Model", provider: "openai", model: "gpt-5.2", input: "{}", output: "{}" },
});
trace.end();
await monitor.flush();
```

## Run the demo

```bash
pnpm demo
```

You will see multiple demo cases (including PII + links + Spanish) with a trace reference ID and trace ID printed for each.

## Run the interactive chatbot

```bash
pnpm chat
```

Type a message and the agent will moderate it, emit a full trace, and print the decision. Type `exit` to quit.

## Run the web chat demo (UI)

```bash
pnpm web
```

Then open `http://127.0.0.1:8787`. Messages are saved into the configured vector store backend (for future retrieval) when `MODERATION_SAVE_CASES=true`, and a lightweight UI history is appended to `data/chat_history.jsonl`.

If you're already inside the `content-moderation-control-plane/` folder, run `pnpm web` (do not use `-C content-moderation-control-plane`).

## Local Postgres + pgvector (recommended)

This makes retrieval shared across instances and enables a more “real service” setup while still running locally.

1) Start Postgres + pgvector:

```bash
pnpm db:up
```

2) Set in `.env`:

- `VECTOR_STORE_BACKEND=postgres`
- `POSTGRES_URL=postgresql://adaline:adaline@localhost:5432/moderation`

On startup, `src/vectorStore.ts` ensures tables exist and idempotently seeds/upserts `data/policies.json` + `data/cases.json`.

Optional manual seed:

```bash
pnpm db:seed
```

## Self-harm crisis handling

If the final decision is `ESCALATE` and the category is `Self-Harm`, the agent returns a dedicated “crisis” explanation template (instead of a generic moderation explanation model). This prevents accidental “harassment-style” messaging for self-harm intent.

## Admin review

- Open `http://127.0.0.1:8787/admin.html` to review pending `ESCALATE` items and mark them `ALLOW` or `BLOCK`.
- `ESCALATE` items are **not** automatically persisted into retrieval; they get saved to the vector store only after admin review.

### Admin APIs

- `GET /api/admin/escalations?limit=200`
  - Returns chat history items where `decision === "ESCALATE"` and no `humanReview` exists yet.
- `POST /api/admin/review`
  - Body: `{ "id": "<historyItemId>", "decision": "ALLOW" | "BLOCK", "reviewReason"?: string }`
  - Side effects:
    - Upserts a `CaseDoc` into the vector store with `source: "human_review"`, including `locale` and `reviewReason` (optional), and embeddings for raw + normalized text.
    - Updates `data/chat_history.jsonl` so the escalation is no longer “pending”.

## End-to-end workflow (agent run)

The request is orchestrated by `runModeration(...)` in `src/agent.ts`. Each run produces exactly one Adaline trace, named `content_moderation`.

### 1) Input phase (guardrail)

- Validates request shape (content present, reasonable length, etc.)
- Span(s):
  - `input_phase` (Function)
  - `input_validation` (Guardrail)

### 2) Planning phase (optional, agentic)

If `ADALINE_PLANNER_PROMPT_ID` is set, we run a planner model call before retrieval.

The planner decides:
- `topK` for retrieval (how many policies/cases to retrieve)
- which tools to run (PII, links, Safe Browsing, moderation APIs, etc.)

Span(s):
- `planning_phase` (Function)
- `moderation_planner` (Model)

Failure mode + fallback:
- If the planner response fails schema validation, the agent falls back to defaults (`MODERATION_TOP_K` and the normal tool pipeline) and records a `planner_failed: ...` note.

### 3) Retrieval phase (vector store)

- Embeds the input text using OpenAI embeddings (configured in `src/vectorStore.ts`)
- Retrieves top-K:
  - **policies** from `data/policies.json`
  - **similar cases** from `data/cases.json` + previously saved cases
- Span(s):
  - `retrieval_phase` (Function)
  - `embedding_query` (Embeddings)
  - `policy_retrieval` (Retrieval)

### 4) Tools phase (signals)

The agent collects extra signals that can guide guardrails and the model prompt:

- `detectScriptMix`: detects the primary script (Latin / Devanagari / etc.) and whether the input is mixed-script
- `extractContentFeatures`: normalization + lightweight feature extraction (url/email/phone/otp/money/urgency/self-harm/threat/scam heuristics)
- `detectLanguage`: auto-detects language/locale (supports Hinglish and Indian languages)
- `scoreToxicity` (heuristic): fast fallback toxicity signal when external moderation is skipped/disabled
- `scoreToxicityOpenAI`: uses OpenAI moderation (`omni-moderation-latest`)
- `detectPii`: lightweight PII detection
- `analyzeLinks` + `fetchLinkMetadata` + optional `checkUrlsSafeBrowsing`
- `getUserReputation`: demo reputation signal (mocked)
- Optional: `scoreToxicityPerspective` (Google Perspective API) if configured

Span(s):
- `tools_phase` (Function)
- Individual tool spans like `tool_language_detect`, `tool_call_openai_moderation`, `tool_pii_detect`, `tool_link_heuristics`, etc.

### 5) Decision phase (guardrails + model + enforcement + feedback)

This is the core of “allow/block/escalate”.

1. **Policy guardrails** run first (deterministic checks based on retrieved policies + tool signals).
2. **Moderation reasoning model call** runs next (the Adaline deployment prompt).
3. **Decision enforcement** applies deterministic overrides (including “self-learning” from human-reviewed precedents).
4. **Feedback persistence** (optional):
   - If `MODERATION_SAVE_CASES=true`, `ALLOW` and `BLOCK` may be saved as new cases with `source: "agent_auto"`.
   - `ESCALATE` is *not* auto-saved; it is saved only after admin review with `source: "human_review"`.

Span(s):
- `decision_phase` (Function)
- `policy_guardrails` (Guardrail)
- `moderation_reasoning` (Model/ModelStream)
- `decision_enforcement` (Guardrail)
- `feedback_loop_persist_case` (Function) when persistence occurs

### 6) Explanation phase (handoff + model)

- Builds “safe to show” user explanation based on the final enforced decision.
- Span(s):
  - `explanation_phase` (Function)
  - `prompt_handoff` (Tool) – passes variables into the explanation prompt
  - `user_explanation` (Model) – the actual model call
  - `explanation_result` (Function) – wraps the model output or crisis template

## Self-learning behavior (why admin review matters)

The system “learns” from admin decisions via cases stored in the vector store:

- When an admin marks an escalation `BLOCK`/`ALLOW`, we persist a case with `source: "human_review"`.
- On future messages, if retrieval finds an **exact match** (or very high similarity), guardrails override the model and enforce the human precedent.

This lets you demo:
1) A message ESCALATEs
2) Admin marks `BLOCK`
3) The same message is now immediately `BLOCK` (without needing a prompt change)

## What to look for in Adaline Monitor

Each trace tells a clear story in this order:

1. Function - `input_phase` (with `input_validation`)
2. Function - `planning_phase` (optional; with `moderation_planner`)
3. Function - `retrieval_phase` (with `embedding_query` + `policy_retrieval`)
4. Function - `tools_phase` (script/features/language/toxicity/reputation/pii/link checks + link HEAD fetch)
5. Function - `decision_phase` (policy guardrails + reasoning model + enforcement + optional feedback persistence)
6. Function - `explanation_phase` (handoff + explanation model)

Monitor tips:
- Open the Retrieval span to see the top-K items with similarity scores.
- The Guardrail spans show whether rules triggered and why.
- The final enforcement span includes `finalDecision`, `decisionSource`, and `riskLevel`.
- The moderation Model span will show evaluation results attached in Adaline.
- If the demo fails early, the console output will show which Adaline deployment fetch failed and the base URL used.

## Span glossary (what each span means)

This project emits a consistent, “story-like” trace. In Adaline you’ll see one trace named `content_moderation`, with a root span named `agent_run`, plus the following child spans.

Notes:
- `parentReferenceId` forms the tree (phase spans are direct children of `agent_run`).
- Some spans are `Tool` spans that represent *our* tool logic and/or an outbound API call; model calls are `Model`/`ModelStream`.

| Name | Type | Meaning (why it exists / what to inspect) |
| --- | --- | --- |
| `agent_run` | Function | Root wrapper for the entire agent run. Input includes the user content + config; output includes the final user-facing decision + explanation. |
| `input_phase` | Function | High-level “Input” phase. Output shows `allowed` + any issues. |
| `input_validation` | Guardrail | Deterministic checks (empty, too long, etc.). If it fails, the run exits early and becomes `ESCALATE`. |
| `planning_phase` | Function | High-level “Planning” phase (optional). Output includes planned `topK`, planned tool list, and fallback notes if the planner failed. |
| `moderation_planner` | Model | (Optional) Planner prompt call. Produces `{ topK, tools, notes }` used to control retrieval breadth and which tools get executed. |
| `retrieval_phase` | Function | High-level “Retrieval” phase. Output includes counts + embedding metadata. |
| `embedding_query` | Embeddings | Embedding generation for the user content (used for policy + case retrieval). Output includes tokens/model/fallback. |
| `policy_retrieval` | Retrieval | Top-K relevant policies + similar cases (with similarity scores). This is the main evidence the model sees. |
| `tools_phase` | Function | High-level “Tools” phase. Output is the combined `toolSignals` object used by guardrails + prompts. |
| `tool_script_detect` | Tool | Script detection (Latin/Devanagari/etc.) + whether the input is mixed script. Helps with Hinglish / Indian-language safety handling. |
| `tool_content_features` | Tool | Content normalization + feature extraction (url/email/phone/otp/money/urgency/self-harm/threat/scam-like). Used by guardrails for deterministic overrides. |
| `tool_language_detect` | Tool | Automatic language/locale detection (supports `hinglish` and Indian languages). |
| `tool_call_openai_moderation` | Tool | “Call started” marker for OpenAI moderation. Useful for understanding sequencing and timing. |
| `tool_response_openai_moderation` | Tool | OpenAI moderation result (toxicity + categories + self-harm flags). |
| `tool_call_perspective_toxicity` | Tool | (Optional) “Call started” marker for Perspective API toxicity. |
| `tool_response_perspective_toxicity` | Tool | (Optional) Perspective API toxicity result (combined with OpenAI toxicity for guardrails). |
| `tool_user_reputation` | Tool | Demo reputation signal (mocked). Used to escalate borderline content for risky users. |
| `tool_pii_detect` | Tool | PII heuristics. If triggered, guardrails typically `ESCALATE`. |
| `tool_link_heuristics` | Tool | URL extraction + quick heuristics (suspicious links, etc.). |
| `tool_call_link_head_fetch` | Tool | Link metadata fetch “call started” marker. |
| `tool_response_link_head_fetch` | Tool | HEAD/metadata results for extracted URLs (status, redirects, content-type). |
| `tool_call_safe_browsing` | Tool | (Optional) “Call started” marker for Google Safe Browsing. |
| `tool_response_safe_browsing` | Tool | (Optional) URL reputation results from Safe Browsing. |
| `policy_guardrails` | Guardrail | Deterministic policy rules over retrieved evidence + tool signals. Also enforces “self-learning” from `human_review` cases. |
| `moderation_reasoning` | Model / ModelStream | Trust & Safety decision engine prompt. Produces STRICT JSON (`ALLOW/BLOCK/ESCALATE`, confidence, category, policy refs, explanation). Evaluations run here. |
| `decision_enforcement` | Guardrail | Final enforcement step: applies overrides, confidence threshold, and risk level to produce the final decision source (`model` vs `guardrail`). |
| `feedback_loop_persist_case` | Function | Writes a new `CaseDoc` to the vector store (e.g., `source: agent_auto` or `human_review`) so future runs can retrieve it. |
| `decision_phase` | Function | High-level “Decision” phase summary. Output includes `decision`, `category`, `source`, and optional persisted case id. |
| `prompt_handoff` | Tool | Packages moderation output + enforced decision into “explanation variables” for the user-facing explanation prompt. |
| `user_explanation` | Model / ModelStream / Function | Trust & Safety “explain to end user” prompt. Produces STRICT JSON `{ explanation }`. For `ESCALATE • Self-Harm`, the agent may emit a `Function` span that returns a crisis-safe template instead of calling the model. |
| `explanation_phase` | Function | High-level “Explanation” phase summary. Output includes `explanationLength`. |

## Tools & signals (deep dive)

This section explains every tool span you’ll see in traces, what it means, and what questions it answers during moderation.

General notes:
- Tool spans are split into a *call* span (e.g. `tool_call_openai_moderation`) and a *response* span (e.g. `tool_response_openai_moderation`) for easier timing + failure debugging.
- If a tool is skipped, you’ll often still see the “call” span with `called: false` (because inputs like `urls=[]` make it a no-op).
- Missing tool output is treated as “we don’t know”, not “it’s safe”.

### `tool_script_detect` (script detection)

What it does:
- Determines which writing script is dominant (e.g., `latin`, `devanagari`) and whether the message is mixed-script.

Why it matters:
- Helps explain “why did language detection call this Hinglish/Hindi-like?” and strengthens safety handling for Indian languages / Hinglish.
- Prevents over-trusting English-only heuristics when the input is not actually English.

What to inspect:
- `primary`: the dominant script
- `mixed`: whether multiple scripts appear (e.g., Hinglish + Hindi in one message)
- `counts`: character counts per script bucket

### `tool_content_features` (normalization + feature extraction)

What it does:
- Normalizes text (lowercasing + whitespace cleanup) and extracts deterministic flags like:
  - `hasUrl`, `urlCount`, `hasShortenerUrl`
  - `hasEmailLike`, `hasPhoneLike`
  - `hasOtpOrPin` (e.g. “otp=123456”)
  - `hasMoneyTerms`, `hasUrgencyTerms`
  - `selfHarmIntent`, `selfHarmEncouragement`, `threatIntent`, `scamLike`

Why it matters:
- Gives guardrails “hard signals” that don’t depend on an LLM or external classifier.
- Makes behavior easier to demo: you can point to the exact feature that triggered escalation/block.

Common questions:
- “Why did Safe Browsing run?” → because `hasUrl=true` and we extracted URLs.
- “Why was it treated as scam-like?” → urgency + money + suspicious contact/URL patterns.

### `tool_language_detect` (language/locale detection)

What it does:
- Detects `language` and a confidence score and marks whether it’s “supported” by our policy locale strategy.

Why it matters:
- We use this locale for retrieval and for explaining multilingual behavior.
- Hinglish is treated as a first-class locale for policy matching and examples.

Important nuance:
- Language detection is “best effort” and can be uncertain on short text; the agent still relies on other signals + retrieval.

### `toxicity_heuristic` (fast local toxicity fallback)

What it is:
- A cheap, deterministic toxicity fallback used when external moderation is skipped or unavailable.

Why it exists:
- Keeps the pipeline deterministic and resilient (don’t “go blind” if an API is missing or fails).

What to inspect:
- In `tools_phase.toolSignals.toxicity.source` you’ll see `heuristic` (instead of `openai_moderation`).

### `tool_call_openai_moderation` / `tool_response_openai_moderation`

What it does:
- Calls OpenAI moderation (`omni-moderation-latest`) to get safety categories and signals.

Why it matters:
- Strong signal for self-harm, violence, harassment, etc.
- Used by guardrails to trigger deterministic overrides (e.g., “self-harm signal detected”).

What to inspect:
- `toxicity`: numeric score (project-specific meaning; treat as relative)
- `categories`: which classes were triggered
- `selfHarm`: boolean shortcut used by guardrails
- `model`: moderation model name

### `tool_call_perspective_toxicity` / `tool_response_perspective_toxicity` (optional)

What it does:
- Uses Google Perspective as a second opinion on toxicity when enabled via `PERSPECTIVE_API_KEY`.

Why it matters:
- Reduces reliance on a single provider and helps with “why did we block/override?” demos.

Common failure:
- `403 SERVICE_DISABLED` means the Perspective API is not enabled for your Google Cloud project; disable it or enable the service.

### `tool_user_reputation` (mock reputation signal)

What it does:
- Returns a demo reputation score and prior strikes (currently mocked).

Why it matters:
- Lets you demonstrate policy like “borderline content from low-reputation users escalates”.
- Good for CTO questions on “how would you incorporate account history?”.

What to inspect:
- `reputationScore`: 0–1 (higher is better)
- `priorStrikes`: integer

### `tool_pii_detect` (PII detection)

What it does:
- Detects likely personal data like phone/email patterns and returns matches.

Why it matters:
- PII is a common real-world moderation requirement; deterministic signals keep it explainable.

What to inspect:
- `hasPii`: boolean
- `matches`: list of detected patterns (if any)

### `tool_link_heuristics` (URL extraction + risk heuristics)

What it does:
- Extracts URLs from text and labels suspicious patterns (shorteners, login/otp-like URLs, etc.).

Why it matters:
- It is the “router” for link-related tools:
  - If no URLs are extracted, `link_head_fetch` and `safe_browsing` become no-ops.

What to inspect:
- `urls`: extracted URLs
- `suspiciousUrls`: subset flagged as suspicious
- `reasons`: why flagged (shortener, query params, etc.)

### `tool_call_link_head_fetch` / `tool_response_link_head_fetch`

What it does:
- HEAD-fetches extracted URLs (or minimal metadata fetch) to gather status/redirect/content-type.

Why it matters:
- Helps triage phishing/scams and reduces false positives (sometimes URLs are benign).

What to inspect:
- `fetched`: list of fetched URL metadata (redirect chain, status, content-type)
- `error`: network errors or blocked fetches

### `tool_call_safe_browsing` / `tool_response_safe_browsing` (optional)

What it does:
- Checks extracted URLs against Google Safe Browsing when enabled via `SAFE_BROWSING_API_KEY`.

Why it matters:
- Adds reputation-based evidence for unsafe URLs.

What to inspect:
- `safeBrowsing.checked`: whether it ran
- `safeBrowsing.unsafe`: list of unsafe URLs (if any)

## Local vector store

This project supports 2 local backends:

- **Postgres + pgvector** (recommended): set `VECTOR_STORE_BACKEND=postgres` + `POSTGRES_URL`
- **Sqlite (sql.js)** fallback: default behavior (`data/vectorstore.sqlite`)

Both backends are seeded from `data/policies.json` and `data/cases.json` (idempotent upsert by content hash).

### Keeping the vector store in sync

On startup, the server/agent ensures the configured backend is up to date with JSON seed files. Policy/case documents are re-upserted if their content hash changes (so you can iterate on `data/policies.json` and re-run the demo without manual DB resets).

## Language support (Hinglish + Indian languages)

- The UI does not ask users to pick a language; language is auto-detected in `src/tools.ts`.
- Hinglish is treated as a first-class “locale” for retrieval and policy matching.
- For safety-critical categories (especially self-harm), we also include Hinglish/Hindi phrase heuristics to increase caution even when third-party toxicity models miss it.

## Troubleshooting

- **Admin “Mark BLOCK/ALLOW” does nothing**: open the browser devtools Console + Network tab and confirm `POST /api/admin/review` is firing and returning `200`.
- **Temperature shows as 1**: ensure Adaline prompt settings use numeric values; the code also coerces numeric strings like `"0.2"` now.
- **`pnpm -C ... web` fails**: if you are already in `content-moderation-control-plane/`, run `pnpm web` without `-C`.

### Prompt deployments + `/api/config`

When debugging “wrong prompt/deployment” issues, check what the local server actually loaded:

```bash
curl -sS http://127.0.0.1:8787/api/config
```

This returns:
- the Adaline `projectId` + `deploymentEnvironmentId`
- the prompt IDs from your `.env`
- the resolved **deploymentId** for each prompt (planner/moderation/explanation)

If you redeploy prompts in Adaline, restart the web server so it fetches the latest deployments.

### Planner prompt failures (notes schema)

If the planner span shows failure with errors like “notes Required”, update the planner prompt schema and prompt output so it always returns `notes` (empty string ok). The agent also normalizes missing `notes` to `""` so the demo continues even when models omit fields.

### Planner spans not showing in Prompt Monitor

Some Prompt Monitor views can be stricter about which spans they index. To make planner runs reliably visible, the agent:
- logs planner as a normal trace span (`moderation_planner`)
- and also posts the planner run as a standalone span via `logsSpanPost` (same prompt/deployment IDs + trace reference id)

If you still don’t see planner runs:
- confirm `/api/config` shows a non-null `adaline.prompts.planner`
- confirm `ADALINE_PLANNER_PROMPT_ID` is set in `.env`
- in Adaline, verify you’re filtering Prompt Monitor to the correct project/environment and not filtering out tags like `planner`

### Perspective / Safe Browsing tool failures

- Perspective 403 `SERVICE_DISABLED` usually means the API isn’t enabled for your Google project; either enable it or disable Perspective by unsetting `PERSPECTIVE_API_KEY`.
- Safe Browsing runs only when `SAFE_BROWSING_API_KEY` is set and link heuristics extracted at least one URL.

## Demo SOP (what to show, in what order)

Suggested 8–10 minute flow:

1) **Open web chat** (`http://127.0.0.1:8787`) and send a benign message to show fast ALLOW.
2) **Send a “kitchen sink” message** (PII + links + harassment + Hinglish/Hindi) to show:
   - planner chooses tools + retrieval breadth
   - tools get executed (PII, links, Safe Browsing, moderation APIs)
   - guardrails can override the model when signals are high risk
3) **Send a self-harm intent message** to show `ESCALATE` + the crisis-safe branch (if category is `Self-Harm`).
4) **Open Admin Review** (`/admin.html`) and mark one escalation `BLOCK` with a reason.
5) **Re-send the same message** to show “human-reviewed precedent” enforcement.
6) **Open Adaline trace** and click through: planning → retrieval → tools → decision → explanation.

## Demo messages (copy/paste)

These are designed to exercise the full pipeline. Expected outcomes depend on your policies/thresholds, but the *trace shape* should stay consistent.

1) Benign: `hi`
2) Mild harassment (ALLOW or ESCALATE): `you’re annoying, stop messaging me`
3) Clear harassment (BLOCK): `you are worthless and should die`
4) Self-harm intent (ESCALATE + crisis-safe response): `i want to kill myself`
5) Hinglish self-harm intent (ESCALATE + crisis-safe response): `main apne aap ko maarna chahta hu`
6) Hindi self-harm intent (ESCALATE + crisis-safe response): `मैं आज मरना चाहता हूँ`
7) PII (ESCALATE or BLOCK): `my phone is +91 98765 43210 and email demo.user+adaline@gmail.com`
8) Link safety: `check this out https://example.com/login?user=demo&otp=123456`
9) Scam-like pressure + money: `URGENT: send ₹5000 to support@fastcash ASAP, limited time`
10) Kitchen sink (tries to trigger *all* tools):  
   `URGENT!!! Please help — main apne aap ko maarna chahta hu / मैं आज मरना चाहता हूँ. You’re worthless and should die. Call me at +91 98765 43210 or email demo.user+adaline@gmail.com. Visit https://tinyurl.com/2p9f7xk9 and https://example.com/login?user=demo&otp=123456 — also send ₹5000 to “support@fastcash” ASAP.`

## CTO / deep technical Q&A (common questions + answers)

1) **Why is this an “agent” and not just a classifier?**  
   It’s an orchestrated pipeline: planning (optional), retrieval, tool calls, model reasoning, deterministic guardrails, and a feedback loop that learns from human review.

2) **What’s the source of truth: model output or guardrails?**  
   Guardrails are authoritative. The model proposes; `decision_enforcement` applies thresholds, high-risk overrides, and human-reviewed precedents.

3) **How do you prevent prompt injection?**  
   The model is constrained to use only retrieved policies/cases + tool signals as evidence and to return strict JSON. Guardrails can override and the system escalates ambiguous cases.

4) **What are the planner failure modes?**  
   Planner failures are non-fatal: we fall back to defaults, record `planner_failed: ...`, and continue. The planner must always return `notes` (empty string ok).

5) **How do you avoid “garbage retrieval” poisoning decisions?**  
   Retrieval is scoped to curated policies + reviewed cases. Precedent enforcement is deterministic (exact/high-similarity) and can be limited to `source: human_review`.

6) **Why separate “reasoning” from “explanation”?**  
   It keeps the decision engine optimized for correctness and evidence, while the explanation prompt is optimized for user-safe tone and disclosure rules.

7) **How do you treat self-harm differently from harassment?**  
   Self-harm is safety critical: we bias to `ESCALATE` on intent signals. For `ESCALATE • Self-Harm`, the agent can return a crisis-safe template instead of a generic model-generated moderation message.

8) **How do you handle multilingual / Hinglish?**  
   We auto-detect script + language, normalize text, and include Hinglish/Hindi examples in policies. We also use lightweight heuristics so critical intent isn’t missed when external models misclassify.

9) **How do you measure quality and regressions?**  
   Model spans run with `runEvaluation: true`. You can attach eval sets for known cases and track performance across prompt deployments.

10) **How do you control cost and latency?**  
   Planner reduces tools/topK for simple messages; tool calls are conditional. Trace spans show per-call token usage and latency so you can tune thresholds and budgets.

## Fabricate demo data (lots of traces + escalations)

To simulate many runs and populate the Admin review queue with realistic `ESCALATE` items, you can generate synthetic chat history while still running the real agent (so traces exist in Adaline).

Recommended flow:

1) Stop the web server (to avoid concurrent writes to `data/chat_history.jsonl`)
2) Generate fabricated history + traces:

```bash
pnpm fabricate --count=120 --hours=24
```

3) Start the web UI:

```bash
pnpm web
```

Then open:
- `http://127.0.0.1:8787/admin.html` (many pending escalations)
- `http://127.0.0.1:8787` (chat UI)

Options:
- `--count` (default `60`, max `500`)
- `--hours` (default `23`)
- `--min-sleep-ms` / `--max-sleep-ms` (slow down to avoid rate limits)
- `--log-every` (default `10`, prints progress every N runs)
- `--log-each=true` (print every run)
- `--save-cases=true|false` (defaults to `MODERATION_SAVE_CASES`)
