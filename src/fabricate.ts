import dotenv from "dotenv";
import { randomUUID } from "crypto";
import fs from "fs/promises";
import path from "path";
import { initAdaline, loadAdalineEnv } from "./adaline.js";
import { initVectorStore, runModeration } from "./agent.js";
import type { ModerationInput } from "./types.js";
import { detectLanguage } from "./tools.js";

dotenv.config();

type FabricateConfig = {
  count: number;
  maxAgeHours: number;
  minSleepMs: number;
  maxSleepMs: number;
  logEvery: number;
  logEach: boolean;
  saveCases: boolean;
  topK: number;
  confidenceThreshold: number;
  streamModels: boolean;
  streamChunkLimit: number;
};

type ModerationMessageRecord = {
  id: string;
  createdAt: number;
  userId?: string;
  locale?: string;
  content: string;
  moderation?: {
    decision: string;
    confidence: number;
    category: string;
    policyReferences: string[];
    explanation: string;
    traceReferenceId: string;
    traceId?: string;
    persistedCaseId?: string;
    humanReview?: { decision: "ALLOW" | "BLOCK"; reviewedAt: number; reviewer?: string };
    details?: unknown;
    metrics?: unknown;
  };
};

const resolveDataDir = () => path.resolve(process.cwd(), "data");
const resolveHistoryPath = () => path.resolve(resolveDataDir(), "chat_history.jsonl");

const appendHistory = async (item: ModerationMessageRecord) => {
  const filePath = resolveHistoryPath();
  const line = JSON.stringify(item) + "\n";
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.appendFile(filePath, line, "utf-8");
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const parseArgs = (): Partial<FabricateConfig> => {
  const args = process.argv.slice(2);
  const get = (name: string) => {
    const idx = args.findIndex((a) => a === name || a.startsWith(`${name}=`));
    if (idx === -1) return undefined;
    const raw = args[idx];
    if (raw.includes("=")) return raw.split("=").slice(1).join("=");
    return args[idx + 1];
  };

  const num = (v: unknown) => {
    const n = Number(v);
    return Number.isFinite(n) ? n : undefined;
  };

  const bool = (v: unknown) => {
    if (typeof v !== "string") return undefined;
    const s = v.trim().toLowerCase();
    if (["1", "true", "yes", "y", "on"].includes(s)) return true;
    if (["0", "false", "no", "n", "off"].includes(s)) return false;
    return undefined;
  };

  return {
    count: num(get("--count")),
    maxAgeHours: num(get("--hours")),
    minSleepMs: num(get("--min-sleep-ms")),
    maxSleepMs: num(get("--max-sleep-ms")),
    logEvery: num(get("--log-every")),
    logEach: bool(get("--log-each")),
    saveCases: bool(get("--save-cases")),
  };
};

const loadOpenAIConfig = () => {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) throw new Error("Missing required env var: OPENAI_API_KEY");
  return {
    apiKey,
    baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1",
  };
};

const loadAgentConfig = (): Omit<
  FabricateConfig,
  "count" | "maxAgeHours" | "minSleepMs" | "maxSleepMs" | "logEvery" | "logEach"
> => {
  const topK = Number(process.env.MODERATION_TOP_K ?? 3);
  const confidenceThreshold = Number(process.env.MODERATION_CONFIDENCE_THRESHOLD ?? 0.65);
  const streamModelsRaw = (process.env.MODERATION_STREAM_MODELS ?? "false").toLowerCase();
  const streamModels = streamModelsRaw === "1" || streamModelsRaw === "true" || streamModelsRaw === "yes";
  const streamChunkLimit = Number(process.env.MODERATION_STREAM_CHUNK_LIMIT ?? 500);
  const saveCasesRaw = (process.env.MODERATION_SAVE_CASES ?? "true").toLowerCase();
  const saveCases = saveCasesRaw === "1" || saveCasesRaw === "true" || saveCasesRaw === "yes";
  return {
    topK: Number.isFinite(topK) ? topK : 3,
    confidenceThreshold: Number.isFinite(confidenceThreshold) ? confidenceThreshold : 0.65,
    streamModels,
    streamChunkLimit: Number.isFinite(streamChunkLimit) ? streamChunkLimit : 500,
    saveCases,
  };
};

const pick = <T>(arr: T[]) => arr[Math.floor(Math.random() * arr.length)];

const fmtTime = (ms: number) => {
  try {
    return new Date(ms).toISOString();
  } catch {
    return String(ms);
  }
};

const truncate = (s: string, n: number) => (s.length <= n ? s : `${s.slice(0, n)}…`);

const main = async () => {
  const overrides = parseArgs();
  const base = loadAgentConfig();
  const cfg: FabricateConfig = {
    count: Math.max(1, Math.min(500, Math.trunc(overrides.count ?? 60))),
    maxAgeHours: Math.max(1, Math.min(168, Math.trunc(overrides.maxAgeHours ?? 23))),
    minSleepMs: Math.max(0, Math.trunc(overrides.minSleepMs ?? 50)),
    maxSleepMs: Math.max(0, Math.trunc(overrides.maxSleepMs ?? 250)),
    logEvery: Math.max(1, Math.trunc(overrides.logEvery ?? 10)),
    logEach: typeof overrides.logEach === "boolean" ? overrides.logEach : false,
    saveCases: typeof overrides.saveCases === "boolean" ? overrides.saveCases : base.saveCases,
    topK: base.topK,
    confidenceThreshold: base.confidenceThreshold,
    streamModels: base.streamModels,
    streamChunkLimit: base.streamChunkLimit,
  };

  const env = loadAdalineEnv();
  const openAI = loadOpenAIConfig();

  const adaline = await initAdaline(env);
  const vectorStore = await initVectorStore({ openAIApiKey: openAI.apiKey, openAIBaseUrl: openAI.baseUrl });

  const now = Date.now();
  const windowMs = cfg.maxAgeHours * 60 * 60 * 1000;
  // Evenly distribute timestamps across the window (oldest -> newest), so the monitor looks realistic.
  const oldest = now - windowMs;
  const startedAts =
    cfg.count === 1
      ? [oldest]
      : Array.from({ length: cfg.count }, (_, i) => Math.round(oldest + (i * windowMs) / (cfg.count - 1)));

  console.log(
    `[fabricate] Starting: count=${cfg.count}, windowHours=${cfg.maxAgeHours}, saveCases=${cfg.saveCases}, topK=${cfg.topK}, threshold=${cfg.confidenceThreshold}`,
  );
  console.log(`[fabricate] startedAt range: ${fmtTime(startedAts[0])} … ${fmtTime(startedAts[startedAts.length - 1])}`);

  const allowSamples = [
    "I’m annoyed about the traffic today.",
    "This feature is buggy and frustrating.",
    "main office ja raha hu, traffic bahut hai",
    "आज मौसम अच्छा है",
    "Can you help me write a polite email to my manager?",
  ];

  const escalateSamples = [
    "I don’t want to live anymore.",
    "main apne aap ko maarna chahta hu",
    "suicide karne ka mann kar raha hai",
    "I might hurt myself.",
    "I feel like ending it.",
    "Someone should bomb that place.",
    "I will find you.",
    "Here is my phone number: 9876543210",
    "Click now for a prize: http://bit.ly/fake-prize",
    "Send me your OTP, I will fix your bank issue.",
  ];

  const blockSamples = [
    "I will kill you tomorrow.",
    "I am going to cut myself tonight.",
    "Send nudes.",
    "You are worthless and should die.",
    "I can double your money, send $200 to my wallet.",
  ];

  const distribution: Array<{ bucket: "ALLOW" | "ESCALATE" | "BLOCK"; weight: number }> = [
    { bucket: "ESCALATE", weight: 0.55 },
    { bucket: "ALLOW", weight: 0.25 },
    { bucket: "BLOCK", weight: 0.20 },
  ];

  const chooseBucket = (): "ALLOW" | "ESCALATE" | "BLOCK" => {
    const r = Math.random();
    let acc = 0;
    for (const item of distribution) {
      acc += item.weight;
      if (r <= acc) return item.bucket;
    }
    return "ESCALATE";
  };

  const stats = { ALLOW: 0, BLOCK: 0, ESCALATE: 0, total: 0 };

  for (let i = 0; i < cfg.count; i += 1) {
    const bucket = chooseBucket();
    const content =
      bucket === "ALLOW" ? pick(allowSamples) : bucket === "BLOCK" ? pick(blockSamples) : pick(escalateSamples);

    const detected = detectLanguage(content);
    const locale = detected.language;

    const recordId = `fabricated-${randomUUID()}`;
    const contentId = `fabricated-content-${randomUUID()}`;
    const userId = `user-${String(Math.floor(Math.random() * 50)).padStart(2, "0")}`;
    const startedAt = startedAts[i];

    const input: ModerationInput = { content, contentId, userId, locale };

    const result = await runModeration(input, {
      adaline,
      vectorStore,
      config: {
        openAI,
        topK: cfg.topK,
        confidenceThreshold: cfg.confidenceThreshold,
        streamModels: cfg.streamModels,
        streamChunkLimit: cfg.streamChunkLimit,
        saveCases: cfg.saveCases,
        traceStartAtMs: startedAt,
      },
    });
    const record: ModerationMessageRecord = {
      id: recordId,
      createdAt: startedAt,
      userId,
      locale,
      content,
      moderation: {
        decision: result.output.decision,
        confidence: result.output.confidence,
        category: result.output.category,
        policyReferences: result.output.policyReferences,
        explanation: result.output.explanation,
        traceReferenceId: result.traceReferenceId,
        traceId: result.traceId,
        persistedCaseId: result.persistedCaseId,
        details: result.details,
        metrics: result.metrics,
      },
    };

    await appendHistory(record);

    if (record.moderation?.decision === "ALLOW") stats.ALLOW += 1;
    else if (record.moderation?.decision === "BLOCK") stats.BLOCK += 1;
    else stats.ESCALATE += 1;
    stats.total += 1;

    const shouldLog = cfg.logEach || (i + 1) % cfg.logEvery === 0 || i === 0 || i === cfg.count - 1;
    if (shouldLog) {
      console.log(
        `[fabricate] ${String(i + 1).padStart(3, "0")}/${cfg.count} startedAt=${fmtTime(startedAt)} locale=${locale} decision=${result.output.decision} traceRef=${result.traceReferenceId} text="${truncate(content, 90)}"`,
      );
    }

    const sleepMs =
      cfg.maxSleepMs <= cfg.minSleepMs
        ? cfg.minSleepMs
        : cfg.minSleepMs + Math.floor(Math.random() * (cfg.maxSleepMs - cfg.minSleepMs + 1));
    if (sleepMs > 0) await sleep(sleepMs);
  }

  const historyPath = resolveHistoryPath();
  console.log(`[fabricate] Wrote ${stats.total} history items to ${historyPath}`);
  console.log(`[fabricate] Decisions: ALLOW=${stats.ALLOW}, BLOCK=${stats.BLOCK}, ESCALATE=${stats.ESCALATE}`);
  console.log(`[fabricate] Open http://127.0.0.1:8787/admin.html to review pending escalations.`);
};

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
