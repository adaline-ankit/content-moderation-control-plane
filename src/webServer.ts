import dotenv from "dotenv";
import http from "http";
import { randomUUID } from "crypto";
import fs from "fs/promises";
import path from "path";
import { initAdaline, loadAdalineEnv } from "./adaline.js";
import { initVectorStore, runModeration } from "./agent.js";
import type { ModerationInput } from "./types.js";
import { detectLanguage } from "./tools.js";

dotenv.config();

const JSON_CT = "application/json; charset=utf-8";

const contentTypeForPath = (filePath: string): string => {
  const ext = path.extname(filePath).toLowerCase();
  switch (ext) {
    case ".html":
      return "text/html; charset=utf-8";
    case ".css":
      return "text/css; charset=utf-8";
    case ".js":
      return "text/javascript; charset=utf-8";
    case ".json":
      return JSON_CT;
    case ".svg":
      return "image/svg+xml";
    case ".png":
      return "image/png";
    case ".ico":
      return "image/x-icon";
    default:
      return "application/octet-stream";
  }
};

const readBody = async (req: http.IncomingMessage): Promise<string> => {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)));
  }
  return Buffer.concat(chunks).toString("utf-8");
};

const sendJson = (res: http.ServerResponse, status: number, body: unknown) => {
  const json = JSON.stringify(body);
  res.writeHead(status, {
    "Content-Type": JSON_CT,
    "Content-Length": Buffer.byteLength(json),
    "Cache-Control": "no-store",
  });
  res.end(json);
};

const sendText = (res: http.ServerResponse, status: number, contentType: string, body: string | Buffer) => {
  res.writeHead(status, {
    "Content-Type": contentType,
    "Content-Length": Buffer.isBuffer(body) ? body.length : Buffer.byteLength(body),
    "Cache-Control": "no-store",
  });
  res.end(body);
};

const loadOpenAIConfig = () => {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) throw new Error("Missing required env var: OPENAI_API_KEY");
  return {
    apiKey,
    baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1",
  };
};

const loadAgentConfig = () => {
  const topK = Number(process.env.MODERATION_TOP_K ?? 3);
  const confidenceThreshold = Number(process.env.MODERATION_CONFIDENCE_THRESHOLD ?? 0.65);
  const streamModelsRaw = (process.env.MODERATION_STREAM_MODELS ?? "false").toLowerCase();
  const streamModels = streamModelsRaw === "1" || streamModelsRaw === "true" || streamModelsRaw === "yes";
  const streamChunkLimit = Number(process.env.MODERATION_STREAM_CHUNK_LIMIT ?? 500);
  const saveCasesRaw = (process.env.MODERATION_SAVE_CASES ?? "true").toLowerCase();
  const saveCases = saveCasesRaw === "1" || saveCasesRaw === "true" || saveCasesRaw === "yes";
  const perspectiveApiKey = process.env.PERSPECTIVE_API_KEY;
  const safeBrowsingApiKey = process.env.SAFE_BROWSING_API_KEY;
  return {
    topK: Number.isFinite(topK) ? topK : 3,
    confidenceThreshold: Number.isFinite(confidenceThreshold) ? confidenceThreshold : 0.65,
    streamModels,
    streamChunkLimit: Number.isFinite(streamChunkLimit) ? streamChunkLimit : 500,
    saveCases,
    publicApis: {
      ...(typeof perspectiveApiKey === "string" && perspectiveApiKey ? { perspectiveApiKey } : {}),
      ...(typeof safeBrowsingApiKey === "string" && safeBrowsingApiKey ? { safeBrowsingApiKey } : {}),
    },
  };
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

const readHistory = async (limit: number): Promise<ModerationMessageRecord[]> => {
  const filePath = resolveHistoryPath();
  let raw = "";
  try {
    raw = await fs.readFile(filePath, "utf-8");
  } catch {
    return [];
  }
  const lines = raw.trim().split("\n").filter(Boolean);
  const slice = lines.slice(Math.max(0, lines.length - limit));
  const items: ModerationMessageRecord[] = [];
  for (const line of slice) {
    try {
      const parsed = JSON.parse(line) as any;
      // Back-compat: older history format was flat; normalize into `moderation`.
      if (parsed && typeof parsed === "object" && !parsed.moderation && typeof parsed.decision === "string") {
        items.push({
          id: String(parsed.id ?? randomUUID()),
          createdAt: Number(parsed.createdAt ?? Date.now()),
          userId: parsed.userId,
          locale: parsed.locale,
          content: String(parsed.content ?? ""),
          moderation: {
            decision: String(parsed.decision ?? "ESCALATE"),
            confidence: Number(parsed.confidence ?? 0),
            category: String(parsed.category ?? "Unknown"),
            policyReferences: Array.isArray(parsed.policyReferences) ? parsed.policyReferences : [],
            explanation: String(parsed.explanation ?? ""),
            traceReferenceId: String(parsed.traceReferenceId ?? ""),
            traceId: parsed.traceId,
            persistedCaseId: parsed.persistedCaseId,
          },
        });
        continue;
      }
      items.push(parsed as ModerationMessageRecord);
    } catch {
      // ignore malformed lines
    }
  }
  return items;
};

const clearHistory = async () => {
  const filePath = resolveHistoryPath();
  try {
    await fs.unlink(filePath);
  } catch {
    // ignore
  }
};

const readAllHistory = async (): Promise<ModerationMessageRecord[]> => {
  const filePath = resolveHistoryPath();
  let raw = "";
  try {
    raw = await fs.readFile(filePath, "utf-8");
  } catch {
    return [];
  }
  const lines = raw.split("\n").filter(Boolean);
  const items: ModerationMessageRecord[] = [];
  for (const line of lines) {
    try {
      const parsed = JSON.parse(line) as any;
      // Back-compat: older history format was flat; normalize into `moderation`.
      if (parsed && typeof parsed === "object" && !parsed.moderation && typeof parsed.decision === "string") {
        items.push({
          id: String(parsed.id ?? randomUUID()),
          createdAt: Number(parsed.createdAt ?? Date.now()),
          userId: parsed.userId,
          locale: parsed.locale,
          content: String(parsed.content ?? ""),
          moderation: {
            decision: String(parsed.decision ?? "ESCALATE"),
            confidence: Number(parsed.confidence ?? 0),
            category: String(parsed.category ?? "Unknown"),
            policyReferences: Array.isArray(parsed.policyReferences) ? parsed.policyReferences : [],
            explanation: String(parsed.explanation ?? ""),
            traceReferenceId: String(parsed.traceReferenceId ?? ""),
            traceId: parsed.traceId,
            persistedCaseId: parsed.persistedCaseId,
          },
        });
        continue;
      }
      items.push(parsed as ModerationMessageRecord);
    } catch {
      // ignore malformed lines
    }
  }
  return items;
};

const rewriteHistory = async (items: ModerationMessageRecord[]) => {
  const filePath = resolveHistoryPath();
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  const out = items.map((i) => JSON.stringify(i)).join("\n") + (items.length ? "\n" : "");
  const tmp = `${filePath}.tmp`;
  await fs.writeFile(tmp, out, "utf-8");
  await fs.rename(tmp, filePath);
};

const serveStatic = async (req: http.IncomingMessage, res: http.ServerResponse, staticDir: string): Promise<boolean> => {
  const url = new URL(req.url ?? "/", "http://localhost");
  let pathname = url.pathname;
  if (pathname === "/") pathname = "/index.html";

  // Basic traversal protection
  const rel = pathname.replace(/^\/+/, "");
  const abs = path.resolve(staticDir, rel);
  if (!abs.startsWith(staticDir)) {
    sendJson(res, 400, { error: "invalid_path" });
    return true;
  }

  try {
    const buf = await fs.readFile(abs);
    sendText(res, 200, contentTypeForPath(abs), buf);
    return true;
  } catch {
    return false;
  }
};

const main = async () => {
  const env = loadAdalineEnv();
  const envLoadedAt = Date.now();
  const openAI = loadOpenAIConfig();
  const agentConfig = loadAgentConfig();

  const port = Number(process.env.CHAT_SERVER_PORT ?? 8787);
  const host = process.env.CHAT_SERVER_HOST ?? "127.0.0.1";

  const webDir = path.resolve(process.cwd(), "web");

  const adaline = await initAdaline(env);
  const vectorStore = await initVectorStore({
    openAIApiKey: openAI.apiKey,
    openAIBaseUrl: openAI.baseUrl,
    backend: (process.env.VECTOR_STORE_BACKEND as any) ?? undefined,
    postgresUrl: process.env.POSTGRES_URL,
  });

  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url ?? "/", `http://${req.headers.host ?? host}`);

      if (req.method === "GET" && !url.pathname.startsWith("/api/")) {
        const served = await serveStatic(req, res, webDir);
        if (served) return;
        return sendText(res, 404, "text/plain; charset=utf-8", "Not found");
      }

      if (req.method === "GET" && url.pathname === "/api/config") {
        
        return sendJson(res, 200, {
          adaline: {
            projectId: env.projectId,
            deploymentEnvironmentId: env.deploymentEnvironmentId,
            prompts: {
              planner: env.plannerPromptId
                ? { promptId: env.plannerPromptId, deploymentId: adaline.plannerDeployment?.id ?? null }
                : null,
              moderation: { promptId: env.moderationPromptId, deploymentId: adaline.moderationDeployment.id },
              explanation: { promptId: env.explanationPromptId, deploymentId: adaline.explanationDeployment.id },
            },
            loadedAt: envLoadedAt,
          },
          agentConfig: {
            ...agentConfig,
            publicApis: {
              perspectiveEnabled: Boolean(agentConfig.publicApis?.perspectiveApiKey),
              safeBrowsingEnabled: Boolean(agentConfig.publicApis?.safeBrowsingApiKey),
            },
          },
          vectorStore: { policies: vectorStore.getPolicies().length, cases: vectorStore.getCases().length },
        });
      }

      if (req.method === "GET" && url.pathname === "/api/history") {
        const limit = Math.max(1, Math.min(200, Number(url.searchParams.get("limit") ?? 50)));
        const items = await readHistory(limit);
        return sendJson(res, 200, { items });
      }

      if (req.method === "POST" && url.pathname === "/api/clear") {
        await clearHistory();
        return sendJson(res, 200, { ok: true });
      }

      if (req.method === "POST" && url.pathname === "/api/message") {
        const raw = await readBody(req);
        let body: any;
        try {
          body = JSON.parse(raw);
        } catch {
          return sendJson(res, 400, { error: "invalid_json" });
        }

        const content = typeof body?.content === "string" ? body.content : "";
        if (content.trim().length === 0) {
          return sendJson(res, 400, { error: "empty_content" });
        }

        const userId = typeof body?.userId === "string" && body.userId.trim().length > 0 ? body.userId.trim() : undefined;
        // UI does not send locale; we detect it so retrieval is locale-aware.
        const detected = detectLanguage(content);
        const locale = detected.language;
        const saveCases = typeof body?.saveCases === "boolean" ? body.saveCases : agentConfig.saveCases;

        const id = `web-${randomUUID()}`;
        const input: ModerationInput = { content, contentId: id, userId, locale };

        const result = await runModeration(input, {
          adaline,
          vectorStore,
          config: {
            openAI,
            topK: agentConfig.topK,
            confidenceThreshold: agentConfig.confidenceThreshold,
            streamModels: agentConfig.streamModels,
            streamChunkLimit: agentConfig.streamChunkLimit,
            saveCases,
            publicApis: agentConfig.publicApis,
          },
        });

        const record: ModerationMessageRecord = {
          id,
          createdAt: Date.now(),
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
        return sendJson(res, 200, { record });
      }

      if (req.method === "GET" && url.pathname === "/api/admin/escalations") {
        const limit = Math.max(1, Math.min(200, Number(url.searchParams.get("limit") ?? 100)));
        const all = await readAllHistory();
        const items = all
          .filter((r) => r.moderation?.decision === "ESCALATE" && !r.moderation?.humanReview)
          .sort((a, b) => (b.createdAt ?? 0) - (a.createdAt ?? 0))
          .slice(0, limit);
        return sendJson(res, 200, { items });
      }

      if (req.method === "POST" && url.pathname === "/api/admin/review") {
        const raw = await readBody(req);
        let body: any;
        try {
          body = JSON.parse(raw);
        } catch {
          return sendJson(res, 400, { error: "invalid_json" });
        }

        const id = typeof body?.id === "string" ? body.id.trim() : "";
        const decisionRaw = typeof body?.decision === "string" ? body.decision.trim().toUpperCase() : "";
        const decision = decisionRaw === "ALLOW" || decisionRaw === "BLOCK" ? (decisionRaw as "ALLOW" | "BLOCK") : null;
        if (!id || !decision) return sendJson(res, 400, { error: "invalid_request" });

        const all = await readAllHistory();
        const idx = all.findIndex((r) => r.id === id);
        if (idx === -1) return sendJson(res, 404, { error: "not_found" });

        const record = all[idx];
        const category = typeof body?.category === "string" && body.category.trim() ? body.category.trim() : (record.moderation?.category ?? "Human Review");
        const policyReferences = Array.isArray(body?.policyReferences) ? body.policyReferences.filter((x: any) => typeof x === "string") : (record.moderation?.policyReferences ?? []);
        const reviewReason = typeof body?.reviewReason === "string" && body.reviewReason.trim() ? body.reviewReason.trim() : undefined;

        const caseId = record.moderation?.persistedCaseId ?? `case_${randomUUID()}`;
        await vectorStore.addCase(
          {
            id: caseId,
            content: record.content,
            locale: record.locale,
            decision,
            category,
            policyReferences,
            source: "human_review",
            reviewedAt: Date.now(),
            ...(reviewReason ? { reviewReason } : {}),
          },
          { persist: true }
        );

        record.moderation = {
          decision,
          confidence: 1,
          category,
          policyReferences,
          explanation: `Human review decision: ${decision}.`,
          traceReferenceId: record.moderation?.traceReferenceId ?? "",
          traceId: record.moderation?.traceId,
          persistedCaseId: caseId,
          humanReview: { decision, reviewedAt: Date.now(), reviewer: "admin" },
          details: record.moderation?.details,
          metrics: record.moderation?.metrics,
        };

        all[idx] = record;
        await rewriteHistory(all);
        const pendingAfter = all.filter((r) => r.moderation?.decision === "ESCALATE" && !r.moderation?.humanReview).length;
        return sendJson(res, 200, {
          ok: true,
          caseId,
          pendingEscalations: pendingAfter,
          vectorStore: { policies: vectorStore.getPolicies().length, cases: vectorStore.getCases().length },
          record,
        });
      }

      return sendJson(res, 404, { error: "not_found" });
    } catch (error) {
      return sendJson(res, 500, { error: error instanceof Error ? error.message : String(error) });
    }
  });

  server.listen(port, host, () => {
    console.log(`Web demo running at http://${host}:${port}`);
    console.log(`Serving UI from: ${webDir}`);
  });
};

main().catch((error) => {
  console.error("Web server failed:", error instanceof Error ? error.message : error);
  process.exit(1);
});
