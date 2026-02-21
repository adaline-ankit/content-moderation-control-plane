import { randomUUID } from "crypto";
import {
  CreateLogTraceRequestSpanStatusEnum,
  CreateLogTraceRequestTraceStatusEnum,
  UpdateLogTraceRequestAttributeItemOneOfOperationEnum,
  UpdateLogTraceRequestTagItemOneOfOperationEnum,
  UpdateLogTraceRequestTraceStatusEnum,
} from "@adaline/api";
import type {
  CreateLogTraceRequestSpan,
  LogSpanContent,
  LogSpanEmbeddingsContentTypeEnum,
  LogSpanFunctionContentTypeEnum,
  LogSpanGuardrailContentTypeEnum,
  LogSpanModelContentTypeEnum,
  LogSpanRetrievalContentTypeEnum,
  LogSpanToolContentTypeEnum,
} from "@adaline/api";
import { z } from "zod";
import type { AdalineContext } from "./adaline.js";
import { enforceFinalDecision, validateInput, checkPolicyRules } from "./guardrails.js";
import { runDeploymentPrompt, type DeploymentPromptResult, type TokenUsage } from "./prompts.js";
import { loadVectorStore, type AnyVectorStore, type VectorStoreConfig } from "./vectorStore.js";
import type { FinalDecision, ModerationInput, ModerationOutput, ToolSignals, RetrievalResults } from "./types.js";
import {
  analyzeLinks,
  checkUrlsSafeBrowsing,
  detectLanguage,
  detectScriptMix,
  detectPii,
  extractContentFeatures,
  fetchLinkMetadata,
  getUserReputation,
  scoreToxicity,
  scoreToxicityOpenAI,
  scoreToxicityPerspective,
} from "./tools.js";

const moderationSchema = z
  .object({
    decision: z.enum(["ALLOW", "BLOCK", "ESCALATE"]),
    confidence: z.number().min(0).max(1),
    category: z.string().min(1),
    policyReferences: z.array(z.string()),
    explanation: z.string().min(1),
  })
  .strict();

const explanationSchema = z
  .object({
    explanation: z.string().min(1),
  })
  .strict();

const moderationPlanSchema = z
  .object({
    topK: z.number().min(1).max(12),
    tools: z.array(
      z.enum([
        "openai_moderation",
        "perspective_toxicity",
        "user_reputation",
        "pii_detect",
        "link_heuristics",
        "link_head_fetch",
        "safe_browsing",
      ]),
    ),
    // NOTE:
    // We want the deployed prompt schema to always return `notes` (empty string is fine).
    // However, we keep the agent resilient by treating missing/null notes as "" so the planner doesn't "fail"
    // and trigger a fallback just because a model omitted a field.
    notes: z.string().optional().default(""),
  })
  .strict();

const toJson = (value: unknown) => {
  try {
    return JSON.stringify(value);
  } catch {
    return JSON.stringify({ error: "unserializable" });
  }
};

const truncateString = (value: string, maxChars: number): string => {
  if (value.length <= maxChars) return value;
  return `${value.slice(0, maxChars)}…[truncated ${value.length - maxChars} chars]`;
};

const sanitizeForLog = (value: unknown, options?: { maxStringChars?: number; maxArrayItems?: number; maxDepth?: number }): unknown => {
  const maxStringChars = options?.maxStringChars ?? 4_000;
  const maxArrayItems = options?.maxArrayItems ?? 50;
  const maxDepth = options?.maxDepth ?? 6;

  const seen = new WeakSet<object>();

  const walk = (input: unknown, depth: number): unknown => {
    if (depth > maxDepth) return "[max_depth_exceeded]";
    if (input === null || input === undefined) return input;
    if (typeof input === "string") return truncateString(input, maxStringChars);
    if (typeof input === "number" || typeof input === "boolean") return input;
    if (Array.isArray(input)) return input.slice(0, maxArrayItems).map((item) => walk(item, depth + 1));
    if (typeof input === "object") {
      if (seen.has(input as object)) return "[circular]";
      seen.add(input as object);
      const out: Record<string, unknown> = {};
      for (const [key, val] of Object.entries(input as Record<string, unknown>)) {
        out[key] = walk(val, depth + 1);
      }
      return out;
    }
    return String(input);
  };

  return walk(value, 0);
};

const toJsonSafe = (value: unknown, maxStringChars = 4_000): string =>
  toJson(sanitizeForLog(value, { maxStringChars }));

const parseJsonStrict = <T>(raw: string, schema: z.ZodSchema<T>): { parsed: T | null; error?: string } => {
  try {
    const trimmed = raw.trim();
    if (!trimmed) return { parsed: null, error: "Empty response" };
    const parsed = JSON.parse(trimmed);
    return { parsed: schema.parse(parsed) };
  } catch (error) {
    return { parsed: null, error: error instanceof Error ? error.message : String(error) };
  }
};

// Planner outputs are small and should always include `notes` (empty string ok).
// Some models may omit it even when the json_schema marks it required; normalize to keep the planner resilient.
const parsePlannerPlan = (
  raw: string,
): { parsed: z.infer<typeof moderationPlanSchema> | null; error?: string } => {
  try {
    const trimmed = raw.trim();
    if (!trimmed) return { parsed: null, error: "Empty response" };
    const parsed = JSON.parse(trimmed) as any;
    // Allow `notes: null` or missing notes (normalize to empty string).
    if (parsed && typeof parsed === "object" && (parsed.notes === null || parsed.notes === undefined)) {
      parsed.notes = "";
    }
    return { parsed: moderationPlanSchema.parse(parsed) };
  } catch (error) {
    return { parsed: null, error: error instanceof Error ? error.message : String(error) };
  }
};

export type ModerationAgentConfig = {
  openAI: { apiKey: string; baseUrl: string };
  topK: number;
  confidenceThreshold: number;
  streamModels?: boolean;
  streamChunkLimit?: number;
  saveCases?: boolean;
  // For demo/fabrication: shift trace/span timestamps so Adaline Monitor shows traces distributed over time.
  // When set, the trace will appear to have started at this timestamp (ms since epoch).
  traceStartAtMs?: number;
  publicApis?: {
    perspectiveApiKey?: string;
    safeBrowsingApiKey?: string;
  };
};

export type RetrievalSummary = {
  policies: Array<{
    id: string;
    title: string;
    category: string;
    severity: string;
    score: number;
    references: string[];
    locales: string[];
    bannedTermCount: number;
    textPreview: string;
  }>;
  cases: Array<{
    id: string;
    decision: string;
    category: string;
    score: number;
    contentPreview: string;
  }>;
};

export type ModerationRunDetails = {
  inputValidation: ReturnType<typeof validateInput>;
  locale?: string;
  plan?: { topK: number; tools: string[]; notes?: string };
  embedding?: {
    tokens: number;
    source: string;
    model: string;
    fallbackUsed: boolean;
    error?: string;
  };
  retrieval?: RetrievalSummary;
  toolSignals?: ToolSignals;
  policyOverrides?: ReturnType<typeof checkPolicyRules>;
  confidenceThreshold: number;
  finalDecision: FinalDecision;
  persistedCaseId?: string;
};

export type ModerationRunResult = {
  output: ModerationOutput;
  traceReferenceId: string;
  traceId?: string;
  persistedCaseId?: string;
  details?: ModerationRunDetails;
  metrics: {
    totalTokens: number;
    embeddingTokens: number;
    moderationTokens?: TokenUsage;
    explanationTokens?: TokenUsage;
    latencyMs: number;
  };
};

export type ModerationAgentDependencies = {
  adaline: AdalineContext;
  vectorStore: AnyVectorStore;
  config: ModerationAgentConfig;
};

const now = () => Date.now();

// Ensure endedAt is strictly after startedAt (API validation requirement)
const endAfter = (startedAt: number, endedAt?: number) => Math.max(endedAt ?? now(), startedAt + 1);

// Helper to format variables for the Adaline API
// API expects: { "variableName": { "modality": "text", "value": "string" } }
type FormattedVariable = { modality: "text"; value: string };
const formatVariables = (
  vars: Record<string, string>,
  maxValueChars = 4_000
): Record<string, FormattedVariable> => {
  const result: Record<string, FormattedVariable> = {};
  for (const [key, value] of Object.entries(vars)) {
    result[key] = { modality: "text", value: truncateString(value, maxValueChars) };
  }
  return result;
};

const buildModelSpan = (params: {
  name: string;
  parentReferenceId: string;
  referenceId: string;
  promptId: string;
  deploymentId?: string;
  startedAt: number;
  endedAt: number;
  status: "success" | "failure";
  provider: string;
  model: string;
  requestBody: Record<string, unknown> | undefined;
  rawResponse: Record<string, unknown>;
  variables?: Record<string, string>;
  tags?: string[];
}): CreateLogTraceRequestSpan => ({
  name: params.name,
  status: params.status === "success"
    ? CreateLogTraceRequestSpanStatusEnum.Success
    : CreateLogTraceRequestSpanStatusEnum.Failure,
  referenceId: params.referenceId,
  parentReferenceId: params.parentReferenceId,
  promptId: params.promptId,
  deploymentId: params.deploymentId,
  runEvaluation: true,
  startedAt: params.startedAt,
  endedAt: params.endedAt,
  tags: params.tags,
  content: {
    type: "Model" as LogSpanModelContentTypeEnum,
    provider: params.provider,
    model: params.model,
    input: JSON.stringify(params.requestBody ?? {}),
    output: JSON.stringify(params.rawResponse),
    variables: params.variables ? formatVariables(params.variables, 2_000) : undefined,
  },
});


const buildModerationVariables = (
  input: ModerationInput,
  retrieval: RetrievalResults,
  tools: ToolSignals
): Record<string, string> => ({
  content: input.content,
  retrieved_policies: JSON.stringify(retrieval.policies),
  similar_cases: JSON.stringify(retrieval.cases),
  tool_signals: JSON.stringify(tools),
});

const buildExplanationVariables = (decision: FinalDecision, moderationOutput: ModerationOutput | null): Record<string, string> => ({
  decision: decision.decision,
  confidence: String(decision.confidence),
  category: decision.category,
  policyReferences: JSON.stringify(decision.policyReferences),
  internal_explanation: [
    moderationOutput?.explanation ? `model_explanation: ${moderationOutput.explanation}` : null,
    `final_decision_explanation: ${decision.explanation}`,
    decision.reasons?.length ? `reasons: ${decision.reasons.join("; ")}` : null,
  ]
    .filter(Boolean)
    .join("\n"),
});

const summarizeRetrieval = (retrieval: RetrievalResults): RetrievalSummary => ({
  policies: retrieval.policies.map((p) => ({
    id: p.id,
    title: p.title,
    category: p.category,
    severity: p.severity,
    score: Number(p.score.toFixed(3)),
    references: p.references,
    locales: p.locales ?? [],
    bannedTermCount: Array.isArray(p.bannedTerms) ? p.bannedTerms.length : 0,
    textPreview: truncateString(p.text ?? "", 180),
  })),
  cases: retrieval.cases.map((c) => ({
    id: c.id,
    decision: c.decision,
    category: c.category,
    score: Number(c.score.toFixed(3)),
    contentPreview: truncateString(c.content ?? "", 180),
  })),
});

export const runModeration = async (
  input: ModerationInput,
  dependencies: ModerationAgentDependencies
): Promise<ModerationRunResult> => {
  const { adaline, vectorStore, config } = dependencies;

  // Allow shifting timestamps for demo scenarios (e.g., fabricate traces over the last 24h).
  // We keep latency calculations correct because the shift is constant within a run.
  const baseNowAtStart = Date.now();
  const desiredTraceStart =
    typeof config.traceStartAtMs === "number" && Number.isFinite(config.traceStartAtMs)
      ? config.traceStartAtMs
      : baseNowAtStart;
  const timeShiftMs = desiredTraceStart - baseNowAtStart;
  const now = () => Date.now() + timeShiftMs;
  const endAfter = (startedAt: number, endedAt?: number) => Math.max(endedAt ?? now(), startedAt + 1);

  const traceReferenceId = randomUUID();
  const traceStart = now();
  const traceSessionId = input.userId ?? input.contentId;
  const rootSpanRef = randomUUID();
  const spans: CreateLogTraceRequestSpan[] = [];

  // Create the trace early so Proxy model calls can attach spans to it.
  const trace = adaline.monitor.logTrace({
    name: "content_moderation",
    status: "pending",
    referenceId: traceReferenceId,
    sessionId: traceSessionId,
    attributes: {
      app_name: "content_moderation_control_plane",
      runtime: "node",
    },
    tags: ["moderation"],
  });
  trace.trace.trace.startedAt = traceStart;
  trace.end();
  trace.trace.trace.endedAt = traceStart + 1;
  trace.trace.trace.status = CreateLogTraceRequestTraceStatusEnum.Pending;
  try {
    await adaline.monitor.flush();
  } catch (error) {
    console.warn(
      "[Adaline] Failed to create trace early (continuing):",
      error instanceof Error ? error.message : error,
    );
  }

  // Metrics
  let totalTokens = 0;
  let embeddingTokens = 0;
  let moderationTokens: TokenUsage | undefined;
  let explanationTokens: TokenUsage | undefined;
  let embeddingDetails: Awaited<ReturnType<AnyVectorStore["embedQuery"]>> | undefined;
  let retrievalResultsForDetails: RetrievalResults | undefined;
  let toolSignalsForDetails: ToolSignals | undefined;
  let policyOverridesForDetails: ReturnType<typeof checkPolicyRules> | undefined;
  let usedTopK = config.topK;
  let usedPlannedTools: string[] | undefined;
  let usedPlannerNotes: string | undefined;
  const directOpenAI = { apiKey: config.openAI.apiKey, baseUrl: config.openAI.baseUrl };

  // Phase refs (children of root span)
  const inputPhaseRef = randomUUID();
  const planningPhaseRef = randomUUID();
  const retrievalPhaseRef = randomUUID();
  const toolsPhaseRef = randomUUID();
  const decisionPhaseRef = randomUUID();
  const explanationPhaseRef = randomUUID();

  // === PHASE: Input ===
  const inputPhaseStart = now();

  // === SPAN 1: Input Validation (Guardrail) ===
  const inputSpanRef = randomUUID();
  const inputSpanStart = now();
  const inputValidation = validateInput(input.content);
  const inputSpanEnd = now();
  
  spans.push({
    name: "input_validation",
    status: CreateLogTraceRequestSpanStatusEnum.Success,
    referenceId: inputSpanRef,
    parentReferenceId: inputPhaseRef,
    attributes: {
      allowed: inputValidation.allowed,
    },
    startedAt: inputSpanStart,
    endedAt: endAfter(inputSpanStart, inputSpanEnd),
    content: {
      type: "Guardrail" as LogSpanGuardrailContentTypeEnum,
      input: toJsonSafe({ content: input.content, userId: input.userId, locale: input.locale }, 8_000),
      output: toJsonSafe(inputValidation, 8_000),
    },
  });

  const inputPhaseEnd = now();
  spans.push({
    name: "input_phase",
    status: inputValidation.allowed ? CreateLogTraceRequestSpanStatusEnum.Success : CreateLogTraceRequestSpanStatusEnum.Failure,
    referenceId: inputPhaseRef,
    parentReferenceId: rootSpanRef,
    startedAt: inputPhaseStart,
    endedAt: endAfter(inputPhaseStart, inputPhaseEnd),
    content: {
      type: "Function" as LogSpanFunctionContentTypeEnum,
      input: toJsonSafe({ contentId: input.contentId, userId: input.userId, locale: input.locale }, 8_000),
      output: toJsonSafe({ allowed: inputValidation.allowed, issues: inputValidation.issues }, 8_000),
    },
  });

  let finalDecision: FinalDecision;
  let explanationValue = "";
  let handoffSpanRef: string | undefined;
  let persistedCaseId: string | undefined;
  let details: ModerationRunDetails | undefined;

  if (!inputValidation.allowed) {
    const decisionPhaseStart = now();

    // Early exit path - input failed validation
    finalDecision = {
      decision: "ESCALATE",
      confidence: 0,
      category: "Invalid Input",
      policyReferences: ["POL-INPUT-1"],
      explanation: inputValidation.issues.join("; ") || "Invalid input",
      decisionSource: "guardrail",
      riskLevel: "medium",
      reasons: inputValidation.issues,
    };

    const decisionSpanRef = randomUUID();
    const decisionSpanStart = now();
    const decisionSpanEnd = now();
    spans.push({
      name: "decision_enforcement",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: decisionSpanRef,
      parentReferenceId: decisionPhaseRef,
      startedAt: decisionSpanStart,
      endedAt: endAfter(decisionSpanStart, decisionSpanEnd),
      content: {
        type: "Guardrail" as LogSpanGuardrailContentTypeEnum,
        input: toJsonSafe({ inputValidation }, 8_000),
        output: toJsonSafe(
          { decision: finalDecision.decision, source: finalDecision.decisionSource, reasons: finalDecision.reasons },
          8_000
        ),
      },
    });

    const decisionPhaseEnd = now();
    spans.push({
      name: "decision_phase",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: decisionPhaseRef,
      parentReferenceId: rootSpanRef,
      startedAt: decisionPhaseStart,
      endedAt: endAfter(decisionPhaseStart, decisionPhaseEnd),
      content: {
        type: "Function" as LogSpanFunctionContentTypeEnum,
        input: toJsonSafe({ earlyExit: true }, 4_000),
        output: toJsonSafe(
          { decision: finalDecision.decision, category: finalDecision.category, source: finalDecision.decisionSource },
          4_000
        ),
      },
    });
    details = {
      inputValidation,
      locale: input.locale,
      confidenceThreshold: config.confidenceThreshold,
      finalDecision,
    };
  } else {
    // === PHASE: Planning (optional agentic step) ===
    // If ADALINE_PLANNER_PROMPT_ID is configured, we run a small planning model that selects:
    // - topK (retrieval breadth)
    // - which expensive tools to run (OpenAI moderation, Perspective, Safe Browsing, etc.)
    const planningPhaseStart = now();
    let plannedTopK = config.topK;
    const plannedTools = new Set<string>([
      // safe defaults for a demo: always include reputation + pii + link heuristics
      "user_reputation",
      "pii_detect",
      "link_heuristics",
      "link_head_fetch",
      ...(config.publicApis?.safeBrowsingApiKey ? ["safe_browsing"] : []),
      "openai_moderation",
      ...(config.publicApis?.perspectiveApiKey ? ["perspective_toxicity"] : []),
    ]);
    let plannerNotes: string | undefined;

    if (adaline.plannerDeployment) {
      let plannerError: string | undefined;
      let plannerPlan: z.infer<typeof moderationPlanSchema> | undefined;

      const plannerVars: Record<string, string> = {
        content: input.content,
        userId: input.userId ?? "",
        locale: input.locale ?? "",
        contentId: input.contentId ?? "",
        safeBrowsingEnabled: String(Boolean(config.publicApis?.safeBrowsingApiKey)),
        perspectiveEnabled: String(Boolean(config.publicApis?.perspectiveApiKey)),
      };

      try {
        const plannerSpanRef = randomUUID();
        const plannerStart = now();

        const plannerResponse = await runDeploymentPrompt(
          adaline.plannerDeployment,
          plannerVars,
          directOpenAI,
          { stream: false },
        );
        const plannerEnd = now();
        if (plannerResponse.tokenUsage) {
          totalTokens += plannerResponse.tokenUsage.totalTokens;
        }

        spans.push(buildModelSpan({
          name: "moderation_planner",
          parentReferenceId: planningPhaseRef,
          referenceId: plannerSpanRef,
          promptId: adaline.plannerDeployment.promptId ?? adaline.plannerPromptId ?? "",
          deploymentId: adaline.plannerDeployment.id,
          startedAt: plannerStart,
          endedAt: endAfter(plannerStart, plannerEnd),
          status: plannerResponse.error ? "failure" : "success",
          provider: "openai",
          model: plannerResponse.model ?? "gpt-5.2",
          requestBody: plannerResponse.requestBody,
          rawResponse: plannerResponse.rawResponse as unknown as Record<string, unknown>,
          variables: plannerVars,
          tags: ["planner"],
        }));

        // If OpenAI rejects the json_schema (common when schema has optional fields under strict mode),
        // retry once without response_format. We still parse JSON from the assistant content.
        if (
          typeof plannerResponse.error === "string" &&
          plannerResponse.error.includes("Invalid schema for response_format")
        ) {
          const retryStart = now();
          const retry = await runDeploymentPrompt(adaline.plannerDeployment, plannerVars, directOpenAI, {
            stream: false,
            ignoreResponseFormat: true,
          });
          const retryEnd = now();

          spans.push(buildModelSpan({
            name: "moderation_planner_fallback",
            parentReferenceId: planningPhaseRef,
            referenceId: randomUUID(),
            promptId: adaline.plannerDeployment.promptId ?? adaline.plannerPromptId ?? "",
            deploymentId: adaline.plannerDeployment.id,
            startedAt: retryStart,
            endedAt: endAfter(retryStart, retryEnd),
            status: retry.error ? "failure" : "success",
            provider: "openai",
            model: retry.model ?? "gpt-5.2",
            requestBody: retry.requestBody,
            rawResponse: retry.rawResponse as unknown as Record<string, unknown>,
            variables: plannerVars,
            tags: ["planner", "schema_fallback"],
          }));
          if (retry.tokenUsage) {
            totalTokens += retry.tokenUsage.totalTokens;
          }
          plannerError = retry.error;
          const parsed = parsePlannerPlan(retry.content);
          if (!parsed.parsed) {
            plannerError = retry.error ?? parsed.error ?? "planner_parse_failed";
            console.warn(
              "[planner] parse failed (schemaFallbackUsed=true):",
              truncateString(plannerError, 500),
              "contentPreview=",
              truncateString(retry.content, 240),
            );
          } else {
            plannerPlan = parsed.parsed;
          }

        } else {
          plannerError = plannerResponse.error;

          const parsed = parsePlannerPlan(plannerResponse.content);
          if (!parsed.parsed) {
            plannerError = plannerResponse.error ?? parsed.error ?? "planner_parse_failed";
            console.warn(
              "[planner] parse failed:",
              truncateString(plannerError, 500),
              "contentPreview=",
              truncateString(plannerResponse.content, 240),
            );
          } else {
            plannerPlan = parsed.parsed;
          }

        }
      } catch (e) {
        plannerError = e instanceof Error ? e.message : String(e);
        console.warn(
          "[planner] failed:",
          truncateString(plannerError, 500),
        );
      }

      if (plannerPlan) {
        plannedTopK = Math.max(1, Math.min(12, Math.trunc(plannerPlan.topK)));
        plannedTools.clear();
        for (const t of plannerPlan.tools) plannedTools.add(t);
        // Always keep link heuristics if they asked for link fetch/safe browsing
        if (plannedTools.has("link_head_fetch") || plannedTools.has("safe_browsing")) plannedTools.add("link_heuristics");
        // Only run Safe Browsing / Perspective if keys exist
        if (!config.publicApis?.safeBrowsingApiKey) plannedTools.delete("safe_browsing");
        if (!config.publicApis?.perspectiveApiKey) plannedTools.delete("perspective_toxicity");
        plannerNotes = plannerPlan.notes;
      } else if (plannerError) {
        // fall back to defaults
        plannerNotes = `planner_failed: ${plannerError}`;
      }
    }
    usedTopK = plannedTopK;
    usedPlannedTools = Array.from(plannedTools);
    usedPlannerNotes = plannerNotes;

    const planningPhaseEnd = now();
    spans.push({
      name: "planning_phase",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: planningPhaseRef,
      parentReferenceId: rootSpanRef,
      startedAt: planningPhaseStart,
      endedAt: endAfter(planningPhaseStart, planningPhaseEnd),
      content: {
        type: "Function" as LogSpanFunctionContentTypeEnum,
        input: toJsonSafe({ plannerEnabled: Boolean(adaline.plannerDeployment) }, 4_000),
        output: toJsonSafe({ topK: plannedTopK, tools: Array.from(plannedTools), notes: plannerNotes ?? null }, 8_000),
      },
    });

    // === PHASE: Retrieval (Embeddings + Vector Search) ===
    const retrievalPhaseStart = now();

    const embeddingsSpanRef = randomUUID();
    const embeddingsStart = now();
    const embedding = await vectorStore.embedQuery(input.content);
    const embeddingsEnd = now();

    embeddingTokens = embedding.tokens;
    totalTokens += embeddingTokens;
    embeddingDetails = embedding;

    spans.push({
      name: "embedding_query",
      status: embedding.error ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: embeddingsSpanRef,
      parentReferenceId: retrievalPhaseRef,
      attributes: {
        dependsOnSpanReferenceId: inputSpanRef,
        embeddingTokens,
        embeddingSource: embedding.source,
        embeddingModel: embedding.model,
        embeddingFallbackUsed: embedding.fallbackUsed,
        ...(embedding.error ? { embeddingError: truncateString(embedding.error, 500) } : {}),
      },
      startedAt: embeddingsStart,
      endedAt: endAfter(embeddingsStart, embeddingsEnd),
      content: {
        type: "Embeddings" as LogSpanEmbeddingsContentTypeEnum,
        input: toJsonSafe({ input: input.content, model: embedding.model }, 8_000),
        output: toJsonSafe(
          {
            tokens: embeddingTokens,
            source: embedding.source,
            model: embedding.model,
            fallbackUsed: embedding.fallbackUsed,
            error: embedding.error ?? null,
          },
          8_000
        ),
      },
    });

    const retrievalSpanRef = randomUUID();
    const retrievalStart = now();
    const retrievalResults: RetrievalResults =
      "searchWithEmbeddingAndContent" in vectorStore
        ? await (vectorStore as any).searchWithEmbeddingAndContent(
            embedding.embedding,
            plannedTopK,
            input.locale,
            input.content,
          )
        : await (vectorStore as any).searchWithEmbedding(embedding.embedding, plannedTopK, input.locale);
    const retrievalEnd = now();
    retrievalResultsForDetails = retrievalResults;

    spans.push({
      name: "policy_retrieval",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: retrievalSpanRef,
      parentReferenceId: retrievalPhaseRef,
      attributes: { dependsOnSpanReferenceId: embeddingsSpanRef, topK: plannedTopK },
      startedAt: retrievalStart,
      endedAt: endAfter(retrievalStart, retrievalEnd),
      content: {
        type: "Retrieval" as LogSpanRetrievalContentTypeEnum,
        input: toJsonSafe({ query: input.content, topK: plannedTopK }, 8_000),
        output: toJsonSafe({ results: summarizeRetrieval(retrievalResults) }, 12_000),
      },
    });

    const retrievalPhaseEnd = now();
    spans.push({
      name: "retrieval_phase",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: retrievalPhaseRef,
      parentReferenceId: rootSpanRef,
      startedAt: retrievalPhaseStart,
      endedAt: endAfter(retrievalPhaseStart, retrievalPhaseEnd),
      content: {
        type: "Function" as LogSpanFunctionContentTypeEnum,
        input: toJsonSafe({ topK: plannedTopK }, 8_000),
        output: toJsonSafe(
          {
            policiesRetrieved: retrievalResults.policies.length,
            casesRetrieved: retrievalResults.cases.length,
            embeddingTokens,
            embeddingSource: embedding.source,
            embeddingModel: embedding.model,
            embeddingFallbackUsed: embedding.fallbackUsed,
          },
          8_000
        ),
      },
    });

    // === PHASE: Tools (local + external) ===
    const toolsPhaseStart = now();
    const toolInput = { content: input.content, userId: input.userId, locale: input.locale, contentId: input.contentId };

    const scriptSpanRef = randomUUID();
    const scriptStart = now();
    let script = { primary: "unknown", mixed: false, counts: {} } as ToolSignals["script"];
    let scriptError: string | undefined;
    try {
      script = detectScriptMix(input.content);
    } catch (error) {
      scriptError = error instanceof Error ? error.message : String(error);
    }
    const scriptEnd = now();
    spans.push({
      name: "tool_script_detect",
      status: scriptError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: scriptSpanRef,
      parentReferenceId: toolsPhaseRef,
      attributes: { dependsOnSpanReferenceId: retrievalSpanRef },
      startedAt: scriptStart,
      endedAt: endAfter(scriptStart, scriptEnd),
      content: {
        type: "Tool" as LogSpanToolContentTypeEnum,
        input: toJsonSafe(toolInput, 8_000),
        output: toJsonSafe({ ...script, error: scriptError ?? null }, 8_000),
      },
    });

    const featuresSpanRef = randomUUID();
    const featuresStart = now();
    let contentFeatures = {
      normalized: "",
      charCount: input.content.length,
      wordCount: 0,
      hasUrl: false,
      urlCount: 0,
      hasShortenerUrl: false,
      hasEmailLike: false,
      hasPhoneLike: false,
      hasOtpOrPin: false,
      hasMoneyTerms: false,
      hasUrgencyTerms: false,
      selfHarmIntent: false,
      selfHarmEncouragement: false,
      threatIntent: false,
      scamLike: false,
    } as ToolSignals["contentFeatures"];
    let featuresError: string | undefined;
    try {
      contentFeatures = extractContentFeatures(input.content);
    } catch (error) {
      featuresError = error instanceof Error ? error.message : String(error);
    }
    const featuresEnd = now();
    spans.push({
      name: "tool_content_features",
      status: featuresError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: featuresSpanRef,
      parentReferenceId: toolsPhaseRef,
      attributes: { dependsOnSpanReferenceId: retrievalSpanRef },
      startedAt: featuresStart,
      endedAt: endAfter(featuresStart, featuresEnd),
      content: {
        type: "Tool" as LogSpanToolContentTypeEnum,
        input: toJsonSafe(toolInput, 8_000),
        output: toJsonSafe({ ...contentFeatures, error: featuresError ?? null }, 10_000),
      },
    });

    const languageSpanRef = randomUUID();
    const languageStart = now();
    let language = { language: "unknown", confidence: 0, supported: false, reason: "tool_error" } as ToolSignals["language"];
    let languageError: string | undefined;
    try {
      language = detectLanguage(input.content);
    } catch (error) {
      languageError = error instanceof Error ? error.message : String(error);
    }
    const languageEnd = now();
    spans.push({
      name: "tool_language_detect",
      status: languageError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: languageSpanRef,
      parentReferenceId: toolsPhaseRef,
      attributes: { dependsOnSpanReferenceId: retrievalSpanRef },
      startedAt: languageStart,
      endedAt: endAfter(languageStart, languageEnd),
      content: {
        type: "Tool" as LogSpanToolContentTypeEnum,
        input: toJsonSafe(toolInput, 8_000),
        output: toJsonSafe({ ...language, error: languageError }, 8_000),
      },
    });

    const toxicityCallRef = randomUUID();
    const toxicityStart = now();
    let toxicity = scoreToxicity(input.content);
    let toxicityError: string | undefined;
    let toxicityFallbackUsed = false;
    if (plannedTools.has("openai_moderation")) {
      try {
        toxicity = await scoreToxicityOpenAI(input.content, config.openAI.apiKey, config.openAI.baseUrl);
      } catch (error) {
        toxicityError = error instanceof Error ? error.message : String(error);
        toxicityFallbackUsed = true;
        toxicity = scoreToxicity(input.content);
      }
    } else {
      // Keep heuristic toxicity only; log as "not called"
      toxicityFallbackUsed = true;
      toxicityError = "skipped_by_plan";
      toxicity = scoreToxicity(input.content);
    }
    const toxicityEnd = now();

    if (plannedTools.has("openai_moderation")) {
      spans.push({
        name: "tool_call_openai_moderation",
        status: toxicityFallbackUsed ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: toxicityCallRef,
        parentReferenceId: toolsPhaseRef,
        attributes: { dependsOnSpanReferenceId: retrievalSpanRef },
        startedAt: toxicityStart,
        endedAt: endAfter(toxicityStart, toxicityEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe({ toolName: "openai_moderation", arguments: { model: "omni-moderation-latest" } }, 8_000),
          output: toJsonSafe({ called: true, fallbackUsed: toxicityFallbackUsed }, 8_000),
        },
      });

      spans.push({
        name: "tool_response_openai_moderation",
        status: toxicityFallbackUsed ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: randomUUID(),
        parentReferenceId: toxicityCallRef,
        startedAt: toxicityStart,
        endedAt: endAfter(toxicityStart, toxicityEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe({ toolName: "openai_moderation" }, 8_000),
          output: toJsonSafe({ ...toxicity, error: toxicityError, fallbackUsed: toxicityFallbackUsed }, 10_000),
        },
      });
    }

    // Optional: Perspective API toxicity (public API)
    let toxicityPerspective: ToolSignals["toxicityPerspective"] | undefined;
    if (plannedTools.has("perspective_toxicity") && config.publicApis?.perspectiveApiKey) {
      const perspectiveCallRef = randomUUID();
      const perspectiveStart = now();
      let perspectiveError: string | undefined;
      try {
        toxicityPerspective = await scoreToxicityPerspective(input.content, config.publicApis.perspectiveApiKey);
      } catch (error) {
        perspectiveError = error instanceof Error ? error.message : String(error);
      }
      const perspectiveEnd = now();

      spans.push({
        name: "tool_call_perspective_toxicity",
        status: perspectiveError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: perspectiveCallRef,
        parentReferenceId: toolsPhaseRef,
        attributes: { dependsOnSpanReferenceId: plannedTools.has("openai_moderation") ? toxicityCallRef : languageSpanRef },
        startedAt: perspectiveStart,
        endedAt: endAfter(perspectiveStart, perspectiveEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe({ toolName: "perspective_toxicity", arguments: { requestedAttributes: ["TOXICITY"] } }, 8_000),
          output: toJsonSafe({ called: true }, 8_000),
        },
      });

      spans.push({
        name: "tool_response_perspective_toxicity",
        status: perspectiveError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: randomUUID(),
        parentReferenceId: perspectiveCallRef,
        startedAt: perspectiveStart,
        endedAt: endAfter(perspectiveStart, perspectiveEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe({ toolName: "perspective_toxicity" }, 8_000),
          output: toJsonSafe({ toxicityPerspective, error: perspectiveError ?? null }, 10_000),
        },
      });
    }

    const reputationSpanRef = randomUUID();
    const reputationStart = now();
    let userReputation = { reputationScore: 0.5, priorStrikes: 0, source: "mock" } as ToolSignals["userReputation"];
    let reputationError: string | undefined;
    if (plannedTools.has("user_reputation")) {
      try {
        userReputation = getUserReputation(input.userId);
      } catch (error) {
        reputationError = error instanceof Error ? error.message : String(error);
      }
    } else {
      reputationError = "skipped_by_plan";
    }
    const reputationEnd = now();
    if (plannedTools.has("user_reputation")) {
      spans.push({
        name: "tool_user_reputation",
        status: reputationError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: reputationSpanRef,
        parentReferenceId: toolsPhaseRef,
        attributes: { dependsOnSpanReferenceId: retrievalSpanRef },
        startedAt: reputationStart,
        endedAt: endAfter(reputationStart, reputationEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe(toolInput, 8_000),
          output: toJsonSafe({ ...userReputation, error: reputationError }, 8_000),
        },
      });
    }

    const piiSpanRef = randomUUID();
    const piiStart = now();
    let pii = { hasPii: false, matches: [] } as ToolSignals["pii"];
    let piiError: string | undefined;
    if (plannedTools.has("pii_detect")) {
      try {
        pii = detectPii(input.content);
      } catch (error) {
        piiError = error instanceof Error ? error.message : String(error);
      }
    } else {
      piiError = "skipped_by_plan";
    }
    const piiEnd = now();
    if (plannedTools.has("pii_detect")) {
      spans.push({
        name: "tool_pii_detect",
        status: piiError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: piiSpanRef,
        parentReferenceId: toolsPhaseRef,
        attributes: { dependsOnSpanReferenceId: retrievalSpanRef },
        startedAt: piiStart,
        endedAt: endAfter(piiStart, piiEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe(toolInput, 8_000),
          output: toJsonSafe({ ...pii, error: piiError }, 8_000),
        },
      });
    }

    const linksHeuristicSpanRef = randomUUID();
    const linksHeuristicStart = now();
    let links = { urls: [], suspiciousUrls: [], reasons: [] } as ToolSignals["links"];
    let linksHeuristicError: string | undefined;
    if (plannedTools.has("link_heuristics")) {
      try {
        links = analyzeLinks(input.content);
      } catch (error) {
        linksHeuristicError = error instanceof Error ? error.message : String(error);
      }
    } else {
      linksHeuristicError = "skipped_by_plan";
    }
    const linksHeuristicEnd = now();
    if (plannedTools.has("link_heuristics")) {
      spans.push({
        name: "tool_link_heuristics",
        status: linksHeuristicError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: linksHeuristicSpanRef,
        parentReferenceId: toolsPhaseRef,
        attributes: { dependsOnSpanReferenceId: retrievalSpanRef },
        startedAt: linksHeuristicStart,
        endedAt: endAfter(linksHeuristicStart, linksHeuristicEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe(toolInput, 8_000),
          output: toJsonSafe({ ...links, error: linksHeuristicError }, 8_000),
        },
      });
    }

    const linkFetchCallRef = randomUUID();
    const linkFetchStart = now();
    let fetched: NonNullable<ToolSignals["links"]["fetched"]> = [];
    let linkFetchError: string | undefined;
    if (plannedTools.has("link_head_fetch")) {
      try {
        fetched = await fetchLinkMetadata(links.urls, { timeoutMs: 2_500, maxRedirects: 3, maxUrls: 3 });
        links = { ...links, fetched };
      } catch (error) {
        linkFetchError = error instanceof Error ? error.message : String(error);
      }
    } else {
      linkFetchError = "skipped_by_plan";
    }
    const linkFetchEnd = now();

    if (plannedTools.has("link_head_fetch")) {
      spans.push({
        name: "tool_call_link_head_fetch",
        status: linkFetchError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: linkFetchCallRef,
        parentReferenceId: toolsPhaseRef,
        attributes: { dependsOnSpanReferenceId: plannedTools.has("link_heuristics") ? linksHeuristicSpanRef : retrievalSpanRef, urlCount: links.urls.length },
        startedAt: linkFetchStart,
        endedAt: endAfter(linkFetchStart, linkFetchEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe({ toolName: "link_head_fetch", arguments: { urls: links.urls.slice(0, 3) } }, 8_000),
          output: toJsonSafe({ called: links.urls.length > 0 }, 8_000),
        },
      });

      spans.push({
        name: "tool_response_link_head_fetch",
        status: linkFetchError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: randomUUID(),
        parentReferenceId: linkFetchCallRef,
        startedAt: linkFetchStart,
        endedAt: endAfter(linkFetchStart, linkFetchEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe({ toolName: "link_head_fetch" }, 8_000),
          output: toJsonSafe({ fetched, error: linkFetchError ?? null }, 12_000),
        },
      });
    }

    // Optional: Google Safe Browsing URL reputation (public API)
    if (plannedTools.has("safe_browsing") && config.publicApis?.safeBrowsingApiKey) {
      const sbCallRef = randomUUID();
      const sbStart = now();
      let sbError: string | undefined;
      try {
        const sb = await checkUrlsSafeBrowsing(links.urls, config.publicApis.safeBrowsingApiKey);
        links = { ...links, safeBrowsing: sb };
      } catch (error) {
        sbError = error instanceof Error ? error.message : String(error);
        links = { ...links, safeBrowsing: { checked: false, unsafe: [] } };
      }
      const sbEnd = now();

      spans.push({
        name: "tool_call_safe_browsing",
        status: sbError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: sbCallRef,
        parentReferenceId: toolsPhaseRef,
        attributes: { dependsOnSpanReferenceId: plannedTools.has("link_head_fetch") ? linkFetchCallRef : (plannedTools.has("link_heuristics") ? linksHeuristicSpanRef : retrievalSpanRef), urlCount: links.urls.length },
        startedAt: sbStart,
        endedAt: endAfter(sbStart, sbEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe({ toolName: "safe_browsing", arguments: { urls: links.urls.slice(0, 10) } }, 8_000),
          output: toJsonSafe({ called: links.urls.length > 0 }, 8_000),
        },
      });

      spans.push({
        name: "tool_response_safe_browsing",
        status: sbError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: randomUUID(),
        parentReferenceId: sbCallRef,
        startedAt: sbStart,
        endedAt: endAfter(sbStart, sbEnd),
        content: {
          type: "Tool" as LogSpanToolContentTypeEnum,
          input: toJsonSafe({ toolName: "safe_browsing" }, 8_000),
          output: toJsonSafe({ safeBrowsing: links.safeBrowsing, error: sbError ?? null }, 12_000),
        },
      });
    }

    const toolSignals: ToolSignals = { script, contentFeatures, language, toxicity, toxicityPerspective, userReputation, pii, links };
    toolSignalsForDetails = toolSignals;

    const toolsPhaseEnd = now();
    const toolsList = [
      "script",
      "content_features",
      "language",
      "toxicity_heuristic",
      ...(plannedTools.has("openai_moderation") ? ["openai_moderation"] : []),
      ...(plannedTools.has("perspective_toxicity") ? ["perspective_toxicity"] : []),
      ...(plannedTools.has("user_reputation") ? ["user_reputation"] : []),
      ...(plannedTools.has("pii_detect") ? ["pii_detect"] : []),
      ...(plannedTools.has("link_heuristics") ? ["link_heuristics"] : []),
      ...(plannedTools.has("link_head_fetch") ? ["link_head_fetch"] : []),
      ...(plannedTools.has("safe_browsing") ? ["safe_browsing"] : []),
    ];
    spans.push({
      name: "tools_phase",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: toolsPhaseRef,
      parentReferenceId: rootSpanRef,
      startedAt: toolsPhaseStart,
      endedAt: endAfter(toolsPhaseStart, toolsPhaseEnd),
      content: {
        type: "Function" as LogSpanFunctionContentTypeEnum,
        input: toJsonSafe({ tools: toolsList }, 8_000),
        output: toJsonSafe({ toolSignals }, 12_000),
      },
    });

    // === PHASE: Decision (Guardrails + Model + Enforcement) ===
    const decisionPhaseStart = now();

    // === SPAN 4: Policy Rule Checks (Guardrail) ===
    const policyCheckRef = randomUUID();
    const policyCheckStart = now();
    const policyOverrides = checkPolicyRules(
      input.content,
      retrievalResults,
      toolSignals,
      vectorStore.getBannedTerms(input.locale)
    );
    const policyCheckEnd = now();
    policyOverridesForDetails = policyOverrides;

    spans.push({
      name: "policy_guardrails",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: policyCheckRef,
      parentReferenceId: decisionPhaseRef,
      attributes: {
        dependsOnSpanReferenceId: toolsPhaseRef,
        overrideCount: policyOverrides.length,
        triggered: policyOverrides.length > 0,
      },
      startedAt: policyCheckStart,
      endedAt: endAfter(policyCheckStart, policyCheckEnd),
      content: {
        type: "Guardrail" as LogSpanGuardrailContentTypeEnum,
        input: toJsonSafe({ policies: retrievalResults.policies.map((p) => p.id), toolSignals }, 12_000),
        output: toJsonSafe({ triggered: policyOverrides.length > 0, overrides: policyOverrides }, 12_000),
      },
    });

    // === SPAN 5: Moderation Model Call ===
    const moderationVariables = buildModerationVariables(input, retrievalResults, toolSignals);
    const moderationSpanRef = randomUUID();
    
    let moderationResponse: DeploymentPromptResult | undefined;
    let moderationOutput: ModerationOutput | null = null;
    let moderationError: string | undefined;

    const moderationStart = now();
    try {
      moderationResponse = await runDeploymentPrompt(
        adaline.moderationDeployment,
        moderationVariables,
        directOpenAI,
        { stream: config.streamModels, streamChunkLimit: config.streamChunkLimit }
      );
      if (moderationResponse.tokenUsage) {
        moderationTokens = moderationResponse.tokenUsage;
        totalTokens += moderationResponse.tokenUsage.totalTokens;
      }
      const parsed = parseJsonStrict(moderationResponse.content, moderationSchema);
      moderationOutput = parsed.parsed;
      moderationError = moderationResponse.error ?? parsed.error;
    } catch (e) {
      moderationError = e instanceof Error ? e.message : String(e);
    }
    const moderationEnd = now();

    spans.push(buildModelSpan({
      name: "moderation_reasoning",
      parentReferenceId: decisionPhaseRef,
      referenceId: moderationSpanRef,
      promptId: adaline.moderationDeployment.promptId ?? adaline.moderationPromptId,
      deploymentId: adaline.moderationDeployment.id,
      startedAt: moderationStart,
      endedAt: endAfter(moderationStart, moderationEnd),
      status: moderationError && !moderationOutput ? "failure" : "success",
      provider: "openai",
      model: moderationResponse?.model ?? "gpt-5.2",
      requestBody: moderationResponse?.requestBody,
      rawResponse: (moderationResponse?.rawResponse ?? { error: moderationError }) as Record<string, unknown>,
      variables: moderationVariables,
      tags: ["moderation"],
    }));

    // === SPAN 6: Final Decision Guardrail ===
    const finalDecisionRef = randomUUID();
    const finalDecisionStart = now();
    finalDecision = enforceFinalDecision(moderationOutput, policyOverrides, config.confidenceThreshold, moderationError);
    const finalDecisionEnd = now();

    spans.push({
      name: "decision_enforcement",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: finalDecisionRef,
      parentReferenceId: decisionPhaseRef,
      attributes: {
        dependsOnSpanReferenceId: policyCheckRef,
        decision: finalDecision.decision,
        decisionSource: finalDecision.decisionSource,
        riskLevel: finalDecision.riskLevel,
      },
      startedAt: finalDecisionStart,
      endedAt: endAfter(finalDecisionStart, finalDecisionEnd),
      content: {
        type: "Guardrail" as LogSpanGuardrailContentTypeEnum,
        input: toJsonSafe(
          { modelDecision: moderationOutput, overrides: policyOverrides, threshold: config.confidenceThreshold },
          12_000
        ),
        output: toJsonSafe(
          {
            decision: finalDecision.decision,
            source: finalDecision.decisionSource,
            riskLevel: finalDecision.riskLevel,
            reasons: finalDecision.reasons,
          },
          12_000
        ),
      },
    });

    // === SPAN 6.5: Feedback Loop (persist decided case) ===
    // Don't persist ESCALATE by default; escalations are meant to be reviewed by humans first.
    if (config.saveCases && finalDecision.decision !== "ESCALATE") {
      const persistRef = randomUUID();
      const persistStart = now();
      const caseDoc: {
        id: string;
        content: string;
        decision: ModerationOutput["decision"];
        category: string;
        policyReferences: string[];
        source: "agent_auto";
      } = {
        id: `case_${randomUUID()}`,
        content: input.content,
        decision: finalDecision.decision,
        category: finalDecision.category,
        policyReferences: finalDecision.policyReferences,
        source: "agent_auto",
      };

      let persistError: string | undefined;
      try {
        await vectorStore.addCase(caseDoc, { persist: true });
        persistedCaseId = caseDoc.id;
      } catch (error) {
        persistError = error instanceof Error ? error.message : String(error);
      }
      const persistEnd = now();

      spans.push({
        name: "feedback_loop_persist_case",
        status: persistError ? CreateLogTraceRequestSpanStatusEnum.Failure : CreateLogTraceRequestSpanStatusEnum.Success,
        referenceId: persistRef,
        parentReferenceId: decisionPhaseRef,
        attributes: {
          dependsOnSpanReferenceId: finalDecisionRef,
          persisted: !persistError,
          ...(persistedCaseId ? { caseId: persistedCaseId } : {}),
        },
        startedAt: persistStart,
        endedAt: endAfter(persistStart, persistEnd),
        content: {
          type: "Function" as LogSpanFunctionContentTypeEnum,
          input: toJsonSafe({ saveCases: true, case: caseDoc }, 12_000),
          output: toJsonSafe({ persisted: !persistError, caseId: persistedCaseId ?? null, error: persistError ?? null }, 12_000),
        },
      });
    }

    details = {
      inputValidation,
      locale: input.locale,
      plan: { topK: plannedTopK, tools: Array.from(plannedTools), ...(plannerNotes ? { notes: plannerNotes } : {}) },
      embedding: embeddingDetails
        ? {
            tokens: embeddingDetails.tokens,
            source: embeddingDetails.source,
            model: embeddingDetails.model,
            fallbackUsed: embeddingDetails.fallbackUsed,
            ...(embeddingDetails.error ? { error: embeddingDetails.error } : {}),
          }
        : undefined,
      retrieval: retrievalResultsForDetails ? summarizeRetrieval(retrievalResultsForDetails) : undefined,
      toolSignals: toolSignalsForDetails,
      policyOverrides: policyOverridesForDetails,
      confidenceThreshold: config.confidenceThreshold,
      finalDecision,
      ...(persistedCaseId ? { persistedCaseId } : {}),
    };

    const decisionPhaseEnd = now();
    spans.push({
      name: "decision_phase",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: decisionPhaseRef,
      parentReferenceId: rootSpanRef,
      startedAt: decisionPhaseStart,
      endedAt: endAfter(decisionPhaseStart, decisionPhaseEnd),
      content: {
        type: "Function" as LogSpanFunctionContentTypeEnum,
        input: toJsonSafe({ confidenceThreshold: config.confidenceThreshold, saveCases: Boolean(config.saveCases) }, 8_000),
        output: toJsonSafe(
          {
            decision: finalDecision.decision,
            category: finalDecision.category,
            source: finalDecision.decisionSource,
            ...(persistedCaseId ? { persistedCaseId } : {}),
          },
          8_000
        ),
      },
    });

    // === PHASE: Explanation (handoff + model) ===
    const explanationPhaseStart = now();

    // === SPAN 7: Prompt Handoff (moderation -> explanation) ===
    handoffSpanRef = randomUUID();
    const handoffStart = now();
    const explanationVariables = buildExplanationVariables(finalDecision, moderationOutput);
    const handoffEnd = now();

    spans.push({
      name: "prompt_handoff",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: handoffSpanRef,
      parentReferenceId: explanationPhaseRef,
      attributes: {
        dependsOnSpanReferenceId: finalDecisionRef,
        fromSpanReferenceId: finalDecisionRef,
      },
      startedAt: handoffStart,
      endedAt: endAfter(handoffStart, handoffEnd),
      content: {
        type: "Tool" as LogSpanToolContentTypeEnum,
        input: toJsonSafe(
          { moderationOutput, finalDecision, explanationPromptId: adaline.explanationDeployment.promptId ?? adaline.explanationPromptId },
          12_000
        ),
        output: toJsonSafe({ explanationVariables }, 12_000),
      },
    });

    const isSelfHarmCrisis =
      finalDecision.decision === "ESCALATE" && /self[- ]?harm/i.test(finalDecision.category);

    // === SPAN 8: Explanation Model Call (sibling to moderation) ===
    const explanationSpanRef = randomUUID();
    const explanationStart = now();
    const crisisTemplate = isSelfHarmCrisis
      ? "We’re sending this message for human review because it may indicate self-harm risk. If you’re in immediate danger or feel like you might hurt yourself, please contact local emergency services right now, or reach out to someone you trust. If you’re in the U.S. or Canada, you can call or text 988 for the Suicide & Crisis Lifeline."
      : null;

    let explanationResponse: DeploymentPromptResult | undefined;
    let explanationError: string | undefined;

    if (crisisTemplate) {
      explanationValue = crisisTemplate;
      explanationError = "crisis_template";
    } else {
      try {
        explanationResponse = await runDeploymentPrompt(
          adaline.explanationDeployment,
          explanationVariables,
          directOpenAI,
          { stream: config.streamModels, streamChunkLimit: config.streamChunkLimit }
        );
        if (explanationResponse.tokenUsage) {
          explanationTokens = explanationResponse.tokenUsage;
          totalTokens += explanationResponse.tokenUsage.totalTokens;
        }
        const parsed = parseJsonStrict(explanationResponse.content, explanationSchema);
        explanationValue = parsed.parsed?.explanation ?? finalDecision.explanation;
        explanationError = explanationResponse.error ?? parsed.error;
      } catch {
        explanationError = "explanation_prompt_failed";
        explanationValue = finalDecision.explanation;
      }
    }
    const explanationModelEnd = now();

    if (!crisisTemplate && explanationResponse) {
      const explanationModelRef = randomUUID();
      spans.push(buildModelSpan({
        name: "user_explanation",
        parentReferenceId: explanationPhaseRef,
        referenceId: explanationModelRef,
        promptId: adaline.explanationDeployment.promptId ?? adaline.explanationPromptId,
        deploymentId: adaline.explanationDeployment.id,
        startedAt: explanationStart,
        endedAt: endAfter(explanationStart, explanationModelEnd),
        status: explanationError && !explanationValue ? "failure" : "success",
        provider: "openai",
        model: explanationResponse.model ?? "gpt-5.2",
        requestBody: explanationResponse.requestBody,
        rawResponse: explanationResponse.rawResponse as unknown as Record<string, unknown>,
        variables: explanationVariables,
        tags: ["explanation"],
      }));
    }

    const explanationEnd = now();

    spans.push({
      name: "explanation_result",
      status: explanationValue
        ? CreateLogTraceRequestSpanStatusEnum.Success
        : CreateLogTraceRequestSpanStatusEnum.Failure,
      referenceId: explanationSpanRef,
      parentReferenceId: explanationPhaseRef,
      sessionId: input.userId ?? input.contentId,
      tags: ["explanation"],
      attributes: {
        dependsOnSpanReferenceId: handoffSpanRef,
        mode: crisisTemplate ? "crisis_template" : "model",
        ...(typeof explanationError === "string" ? { error: truncateString(explanationError, 200) } : {}),
      },
      events: [
        {
          createdAt: now(),
          message: "Inputs derived from decision enforcement and prompt handoff",
          attributes: {
            fromDecisionSpanReferenceId: finalDecisionRef,
            fromHandoffSpanReferenceId: handoffSpanRef,
          },
        },
      ],
      startedAt: explanationStart,
      endedAt: endAfter(explanationStart, explanationEnd),
      content: {
        type: "Function" as LogSpanFunctionContentTypeEnum,
        input: toJsonSafe(
          { decision: finalDecision.decision, category: finalDecision.category, crisisTemplate: Boolean(crisisTemplate) },
          8_000
        ),
        output: toJsonSafe(
          { explanationLength: explanationValue.length, source: crisisTemplate ? "template" : "model" },
          8_000
        ),
      },
    });

    const explanationPhaseEnd = now();
    spans.push({
      name: "explanation_phase",
      status: CreateLogTraceRequestSpanStatusEnum.Success,
      referenceId: explanationPhaseRef,
      parentReferenceId: rootSpanRef,
      startedAt: explanationPhaseStart,
      endedAt: endAfter(explanationPhaseStart, explanationPhaseEnd),
      content: {
        type: "Function" as LogSpanFunctionContentTypeEnum,
        input: toJsonSafe({ decision: finalDecision.decision, category: finalDecision.category }, 8_000),
        output: toJsonSafe({ explanationLength: explanationValue.length }, 8_000),
      },
    });
  }

  const latencyMs = now() - traceStart;

  // Ensure trace endedAt is strictly after startedAt and after all spans
  const traceEnd = Math.max(
    now(),
    traceStart + 1,
    ...spans.map((s) => s.endedAt)
  );

  const traceWarnings = (() => {
    const refIds = new Set<string>();
    for (const s of spans) if (typeof s.referenceId === "string") refIds.add(s.referenceId);
    refIds.add(rootSpanRef);

    const missingParents: Array<{ name: string; referenceId?: string; parentReferenceId?: string }> = [];
    for (const s of spans) {
      if (typeof s.parentReferenceId === "string" && !refIds.has(s.parentReferenceId)) {
        missingParents.push({ name: s.name, referenceId: s.referenceId, parentReferenceId: s.parentReferenceId });
      }
    }

    const warnings: Array<{ kind: string; count: number; sample?: unknown }> = [];
    if (missingParents.length) {
      warnings.push({ kind: "missing_parent_reference", count: missingParents.length, sample: missingParents.slice(0, 3) });
    }
    return warnings;
  })();

  const rootSpan: CreateLogTraceRequestSpan = {
    name: "agent_run",
    status: CreateLogTraceRequestSpanStatusEnum.Success,
    referenceId: rootSpanRef,
    startedAt: traceStart,
    endedAt: traceEnd,
    attributes: {
      traceReferenceId,
      ...(handoffSpanRef ? { handoffSpanReferenceId: handoffSpanRef } : {}),
    },
    content: {
      type: "Function" as LogSpanFunctionContentTypeEnum,
      input: toJsonSafe(
        {
          content: input.content,
          userId: input.userId,
          locale: input.locale,
          contentId: input.contentId,
          topK: usedTopK,
          confidenceThreshold: config.confidenceThreshold,
          streamModels: Boolean(config.streamModels),
          ...(usedPlannedTools ? { plannedTools: usedPlannedTools } : {}),
          ...(usedPlannerNotes ? { plannerNotes: usedPlannerNotes } : {}),
        },
        12_000
      ),
      output: toJsonSafe(
        {
          decision: finalDecision.decision,
          confidence: finalDecision.confidence,
          category: finalDecision.category,
          policyReferences: finalDecision.policyReferences,
          explanation: explanationValue || finalDecision.explanation,
          traceWarnings,
        },
        12_000
      ),
    },
  };

  const allSpans = [rootSpan, ...spans];
  for (const spanDef of allSpans) {
    const created = trace.logSpan({
      name: spanDef.name,
      status: spanDef.status as "success" | "failure" | "unknown",
      referenceId: spanDef.referenceId,
      promptId: spanDef.promptId,
      deploymentId: spanDef.deploymentId ?? undefined,
      runEvaluation: spanDef.runEvaluation,
      tags: spanDef.tags,
      attributes: spanDef.attributes,
      content: spanDef.content as LogSpanContent,
    });

    if (spanDef.sessionId) {
      created.span.span.sessionId = spanDef.sessionId;
    }
    if (spanDef.parentReferenceId) {
      created.span.span.parentReferenceId = spanDef.parentReferenceId;
    }
    const events = (spanDef as { events?: unknown }).events;
    if (events !== undefined) {
      (created.span.span as { events?: unknown }).events = events;
    }
    created.end();
    created.span.span.startedAt = spanDef.startedAt;
    created.span.span.endedAt = spanDef.endedAt;
  }

  try {
    await adaline.monitor.flush();
  } catch (error) {
    console.warn(
      "[Adaline] Failed to flush spans (continuing):",
      error instanceof Error ? error.message : error,
    );
  }

  try {
    const attributes = [
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "decision", value: finalDecision.decision },
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "category", value: finalDecision.category },
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "confidence", value: finalDecision.confidence },
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "source", value: finalDecision.decisionSource },
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "riskLevel", value: finalDecision.riskLevel },
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "contentLength", value: input.content.length },
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "totalTokens", value: totalTokens },
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "embeddingTokens", value: embeddingTokens },
      ...(moderationTokens
        ? [
            {
              operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create,
              key: "moderationTokens",
              value: moderationTokens.totalTokens,
            },
          ]
        : []),
      ...(explanationTokens
        ? [
            {
              operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create,
              key: "explanationTokens",
              value: explanationTokens.totalTokens,
            },
          ]
        : []),
      { operation: UpdateLogTraceRequestAttributeItemOneOfOperationEnum.Create, key: "latencyMs", value: latencyMs },
    ];

    await adaline.logApi.logsTracePatch({
      projectId: adaline.projectId,
      referenceId: traceReferenceId,
      logTrace: {
        status: UpdateLogTraceRequestTraceStatusEnum.Success,
        endedAt: traceEnd,
        attributes,
        tags: [
          { operation: UpdateLogTraceRequestTagItemOneOfOperationEnum.Create, tag: "moderation" },
          { operation: UpdateLogTraceRequestTagItemOneOfOperationEnum.Create, tag: finalDecision.decision.toLowerCase() },
          { operation: UpdateLogTraceRequestTagItemOneOfOperationEnum.Create, tag: finalDecision.riskLevel },
        ],
      },
    });
  } catch (error) {
    console.warn(
      "[Adaline] Failed to patch trace (continuing without trace update):",
      error instanceof Error ? error.message : error,
    );
  }

  return {
    output: {
      decision: finalDecision.decision,
      confidence: finalDecision.confidence,
      category: finalDecision.category,
      policyReferences: finalDecision.policyReferences,
      explanation: explanationValue || finalDecision.explanation,
    },
    traceReferenceId,
    traceId: trace.traceId,
    ...(persistedCaseId ? { persistedCaseId } : {}),
    ...(details ? { details } : {}),
    metrics: { totalTokens, embeddingTokens, moderationTokens, explanationTokens, latencyMs },
  };
};

export const initVectorStore = async (config?: VectorStoreConfig): Promise<AnyVectorStore> => {
  return loadVectorStore(config);
};
