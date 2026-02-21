import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";
import { createHash } from "crypto";
import { createRequire } from "module";
import initSqlJs, { type Database } from "sql.js";
import type { CaseDoc, PolicyDoc, RetrievalResults, Scored } from "./types.js";

const DB_FILENAME = "vectorstore.sqlite";
const EMBEDDING_MODEL = "text-embedding-3-small";
const EMBEDDING_DIMENSIONS = 1536;

// OpenAI Embeddings API call
const createOpenAIEmbedding = async (
  text: string,
  apiKey: string,
  baseUrl = "https://api.openai.com/v1"
): Promise<{ embedding: number[]; usage: { promptTokens: number; totalTokens: number } }> => {
  const response = await fetch(`${baseUrl}/embeddings`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: EMBEDDING_MODEL,
      input: text,
    }),
  });

  if (!response.ok) {
    const error = await response.text();
    throw new Error(`OpenAI Embeddings API error: ${response.status} - ${error}`);
  }

  const data = (await response.json()) as {
    data: Array<{ embedding: number[] }>;
    usage: { prompt_tokens: number; total_tokens: number };
  };

  return {
    embedding: data.data[0].embedding,
    usage: {
      promptTokens: data.usage.prompt_tokens,
      totalTokens: data.usage.total_tokens,
    },
  };
};

// Batch embed multiple texts
const batchEmbed = async (
  texts: string[],
  apiKey: string,
  baseUrl = "https://api.openai.com/v1"
): Promise<{ embeddings: number[][]; totalTokens: number }> => {
  const response = await fetch(`${baseUrl}/embeddings`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: EMBEDDING_MODEL,
      input: texts,
    }),
  });

  if (!response.ok) {
    const error = await response.text();
    throw new Error(`OpenAI Embeddings API error: ${response.status} - ${error}`);
  }

  const data = (await response.json()) as {
    data: Array<{ embedding: number[]; index: number }>;
    usage: { prompt_tokens: number; total_tokens: number };
  };

  // Sort by index to maintain order
  const sorted = data.data.sort((a, b) => a.index - b.index);
  return {
    embeddings: sorted.map((d) => d.embedding),
    totalTokens: data.usage.total_tokens,
  };
};

// Fallback: deterministic hash-based embedding for when no API key is available
const hashString = (value: string): number => {
  let hash = 2166136261;
  for (let i = 0; i < value.length; i += 1) {
    hash ^= value.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
};

const createRng = (seed: number) => {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0xffffffff;
  };
};

const fallbackEmbed = (text: string, dimensions = EMBEDDING_DIMENSIONS): number[] => {
  const seed = hashString(text.toLowerCase());
  const rng = createRng(seed);
  return Array.from({ length: dimensions }, () => rng());
};

const cosineSimilarity = (a: number[], b: number[]): number => {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (normA === 0 || normB === 0) {
    return 0;
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
};

const scoreItems = <T extends { id: string }>(
  items: Array<T & { embedding: number[] }>,
  queryEmbedding: number[],
  topK: number
): Array<Scored<T>> => {
  return items
    .map((item) => ({
      ...item,
      score: cosineSimilarity(item.embedding, queryEmbedding),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map(({ embedding, ...rest }) => rest as Scored<T>);
};

const resolveDataDir = (dataDir?: string) => {
  if (dataDir) {
    return dataDir;
  }
  return path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "data");
};

const stableStringify = (value: unknown): string => {
  const seen = new WeakSet<object>();
  const stringify = (input: unknown): unknown => {
    if (input === null || input === undefined) return input;
    if (typeof input !== "object") return input;
    if (Array.isArray(input)) return input.map(stringify);
    if (seen.has(input as object)) return "[circular]";
    seen.add(input as object);
    const obj = input as Record<string, unknown>;
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(obj).sort()) {
      out[key] = stringify(obj[key]);
    }
    return out;
  };
  return JSON.stringify(stringify(value));
};

const sha256 = (text: string): string => createHash("sha256").update(text).digest("hex");

const loadJson = async <T>(filePath: string): Promise<T> => {
  const raw = await fs.readFile(filePath, "utf-8");
  return JSON.parse(raw) as T;
};

const ensureDatabase = async (dataDir: string): Promise<{ db: Database; dbPath: string }> => {
  const sql = await initSqlJs({
    locateFile: (file: string) => path.resolve(process.cwd(), "node_modules", "sql.js", "dist", file),
  });
  const dbPath = path.join(dataDir, DB_FILENAME);
  let db: Database;

  try {
    const buffer = await fs.readFile(dbPath);
    db = new sql.Database(new Uint8Array(buffer));
  } catch {
    db = new sql.Database();
  }

  // Create tables
  db.run(`
    CREATE TABLE IF NOT EXISTS vectors (
      id TEXT PRIMARY KEY,
      type TEXT NOT NULL,
      payload TEXT NOT NULL,
      embedding BLOB NOT NULL,
      embedding_model TEXT,
      created_at INTEGER
    )
  `);

  db.run(`
    CREATE TABLE IF NOT EXISTS metadata (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    )
  `);

  return { db, dbPath };
};

const persistDatabase = async (db: Database, dbPath: string) => {
  const data = db.export();
  await fs.writeFile(dbPath, Buffer.from(data));
};

export type VectorStoreConfig = {
  openAIApiKey?: string;
  openAIBaseUrl?: string;
  dataDir?: string;
  backend?: "sqljs" | "postgres";
  postgresUrl?: string;
};

export type EmbeddingSource = "openai" | "fallback";

export type EmbeddingStats = {
  totalQueries: number;
  totalTokens: number;
};

export class VectorStore {
  private policies: Array<PolicyDoc & { embedding: number[] }>;
  private cases: Array<CaseDoc & { embedding: number[] }>;
  private openAIApiKey?: string;
  private openAIBaseUrl: string;
  private dataDir: string;
  private stats: EmbeddingStats = { totalQueries: 0, totalTokens: 0 };

  constructor(
    policies: Array<PolicyDoc & { embedding: number[] }>,
    cases: Array<CaseDoc & { embedding: number[] }>,
    config?: VectorStoreConfig
  ) {
    this.policies = policies;
    this.cases = cases;
    this.openAIApiKey = config?.openAIApiKey;
    this.openAIBaseUrl = config?.openAIBaseUrl ?? "https://api.openai.com/v1";
    this.dataDir = resolveDataDir(config?.dataDir);
  }

  private normalizeEmbedding(embedding: number[], dimensions = EMBEDDING_DIMENSIONS): number[] {
    if (embedding.length === dimensions) return embedding;
    if (embedding.length > dimensions) return embedding.slice(0, dimensions);
    return embedding.concat(Array.from({ length: dimensions - embedding.length }, () => 0));
  }

  private policyMatchesLocale(policy: PolicyDoc, locale?: string): boolean {
    if (!locale) return true;
    if (!policy.locales || policy.locales.length === 0) return true;
    return policy.locales.includes(locale);
  }

  private async upsertVectorToDatabase(vector: {
    id: string;
    type: "policy" | "case";
    payload: string;
    embedding: number[];
    embeddingModel?: string;
    createdAt?: number;
  }): Promise<void> {
    const { db, dbPath } = await ensureDatabase(this.dataDir);
    try {
      const insert = db.prepare(
        "INSERT OR REPLACE INTO vectors (id, type, payload, embedding, embedding_model, created_at) VALUES (?, ?, ?, ?, ?, ?)"
      );
      const embeddingBuffer = new Float32Array(this.normalizeEmbedding(vector.embedding)).buffer;
      insert.run([
        vector.id,
        vector.type,
        vector.payload,
        new Uint8Array(embeddingBuffer),
        vector.embeddingModel ?? null,
        vector.createdAt ?? Date.now(),
      ]);
      insert.free();
      await persistDatabase(db, dbPath);
    } finally {
      db.close();
    }
  }

  async embedQuery(content: string): Promise<{
    embedding: number[];
    tokens: number;
    source: EmbeddingSource;
    model: string;
    fallbackUsed: boolean;
    error?: string;
  }> {
    if (this.openAIApiKey) {
      try {
        const result = await createOpenAIEmbedding(content, this.openAIApiKey, this.openAIBaseUrl);
        this.stats.totalQueries += 1;
        this.stats.totalTokens += result.usage.totalTokens;
        return {
          embedding: this.normalizeEmbedding(result.embedding),
          tokens: result.usage.totalTokens,
          source: "openai",
          model: EMBEDDING_MODEL,
          fallbackUsed: false,
        };
      } catch (error) {
        return {
          embedding: fallbackEmbed(content),
          tokens: 0,
          source: "fallback",
          model: "fallback-hash",
          fallbackUsed: true,
          error: error instanceof Error ? error.message : String(error),
        };
      }
    }
    // Fallback to deterministic hash-based embedding
    return { embedding: fallbackEmbed(content), tokens: 0, source: "fallback", model: "fallback-hash", fallbackUsed: false };
  }

  async search(
    content: string,
    topK: number,
    locale?: string
  ): Promise<
    RetrievalResults & {
      embeddingTokens: number;
      embeddingSource: EmbeddingSource;
      embeddingModel: string;
      embeddingFallbackUsed: boolean;
      embeddingError?: string;
    }
  > {
    const { embedding: queryEmbedding, tokens, source, model, fallbackUsed, error } = await this.embedQuery(content);
    const eligiblePolicies = this.policies.filter((p) => this.policyMatchesLocale(p, locale));
    return {
      policies: scoreItems(eligiblePolicies, queryEmbedding, topK),
      cases: scoreItems(this.cases, queryEmbedding, topK),
      embeddingTokens: tokens,
      embeddingSource: source,
      embeddingModel: model,
      embeddingFallbackUsed: fallbackUsed,
      ...(error ? { embeddingError: error } : {}),
    };
  }

  async searchWithEmbedding(embedding: number[], topK: number, locale?: string): Promise<RetrievalResults> {
    const queryEmbedding = this.normalizeEmbedding(embedding);
    const eligiblePolicies = this.policies.filter((p) => this.policyMatchesLocale(p, locale));
    return {
      policies: scoreItems(eligiblePolicies, queryEmbedding, topK),
      cases: scoreItems(this.cases, queryEmbedding, topK),
    };
  }

  // Backwards-compatible signature for the Postgres store (which can use raw content for exact-match retrieval).
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  async searchWithEmbeddingAndContent(embedding: number[], topK: number, locale?: string, _content?: string): Promise<RetrievalResults> {
    return this.searchWithEmbedding(embedding, topK, locale);
  }

  searchSync(content: string, topK: number, locale?: string): RetrievalResults {
    // Sync version using fallback embeddings (for backward compatibility)
    const queryEmbedding = fallbackEmbed(content);
    const eligiblePolicies = this.policies.filter((p) => this.policyMatchesLocale(p, locale));
    return {
      policies: scoreItems(eligiblePolicies, queryEmbedding, topK),
      cases: scoreItems(this.cases, queryEmbedding, topK),
    };
  }

  getBannedTerms(locale?: string): string[] {
    const terms = new Set<string>();
    for (const policy of this.policies) {
      if (!this.policyMatchesLocale(policy, locale)) continue;
      for (const term of policy.bannedTerms ?? []) {
        terms.add(term.toLowerCase());
      }
    }
    return Array.from(terms);
  }

  getPolicies(): PolicyDoc[] {
    return this.policies.map(({ embedding, ...rest }) => rest);
  }

  getCases(): CaseDoc[] {
    return this.cases.map(({ embedding, ...rest }) => rest);
  }

  getStats(): EmbeddingStats {
    return { ...this.stats };
  }

  // Add new policy to the store
  async addPolicy(policy: PolicyDoc, options?: { persist?: boolean }): Promise<void> {
    const textToEmbed = `${policy.title} ${policy.text}`;
    const { embedding, model } = await this.embedQuery(textToEmbed);
    const idx = this.policies.findIndex((p) => p.id === policy.id);
    const enriched = { ...policy, embedding: this.normalizeEmbedding(embedding) };
    if (idx >= 0) this.policies[idx] = enriched;
    else this.policies.push(enriched);
    if (options?.persist) {
      await this.upsertVectorToDatabase({
        id: policy.id,
        type: "policy",
        payload: JSON.stringify(policy),
        embedding,
        embeddingModel: model,
        createdAt: Date.now(),
      });
    }
  }

  // Add new case to the store
  async addCase(caseDoc: CaseDoc, options?: { persist?: boolean }): Promise<void> {
    const textToEmbed = `${caseDoc.content} ${caseDoc.category}`;
    const { embedding, model } = await this.embedQuery(textToEmbed);
    const idx = this.cases.findIndex((c) => c.id === caseDoc.id);
    const enriched = { ...caseDoc, embedding: this.normalizeEmbedding(embedding) };
    if (idx >= 0) this.cases[idx] = enriched;
    else this.cases.push(enriched);
    if (options?.persist) {
      await this.upsertVectorToDatabase({
        id: caseDoc.id,
        type: "case",
        payload: JSON.stringify(caseDoc),
        embedding,
        embeddingModel: model,
        createdAt: Date.now(),
      });
    }
  }
}

const seedDatabase = async (dataDir: string, config?: VectorStoreConfig) => {
  const policiesPath = path.join(dataDir, "policies.json");
  const casesPath = path.join(dataDir, "cases.json");
  const [policies, cases] = await Promise.all([
    loadJson<PolicyDoc[]>(policiesPath),
    loadJson<CaseDoc[]>(casesPath),
  ]);

  const { db, dbPath } = await ensureDatabase(dataDir);

  // Check if we need to re-embed (if model changed or no embeddings exist)
  const existingCount = db.exec("SELECT COUNT(*) FROM vectors");
  const count = existingCount[0]?.values[0]?.[0] as number | undefined;
  const needsReEmbed = !count || count === 0;

  if (needsReEmbed) {
    console.log("[VectorStore] Seeding database with embeddings...");

    // Prepare texts for embedding
    const policyTexts = policies.map((p) => `${p.title} ${p.text}`);
    const caseTexts = cases.map((c) => `${c.content} ${c.category}`);
    const allTexts = [...policyTexts, ...caseTexts];

    let embeddings: number[][];
    let model = "fallback-hash";
    if (config?.openAIApiKey) {
      console.log("[VectorStore] Using OpenAI embeddings...");
      try {
        const result = await batchEmbed(allTexts, config.openAIApiKey, config.openAIBaseUrl);
        embeddings = result.embeddings;
        model = EMBEDDING_MODEL;
        console.log(`[VectorStore] Generated embeddings using ${result.totalTokens} tokens`);
      } catch (error) {
        console.warn(
          `[VectorStore] OpenAI embeddings failed; falling back to hash embeddings. ${
            error instanceof Error ? error.message : String(error)
          }`,
        );
        embeddings = allTexts.map((text) => fallbackEmbed(text));
      }
    } else {
      console.log("[VectorStore] Using fallback hash-based embeddings (no API key)");
      embeddings = allTexts.map((text) => fallbackEmbed(text));
    }

    const insert = db.prepare(
      "INSERT OR REPLACE INTO vectors (id, type, payload, embedding, embedding_model, created_at) VALUES (?, ?, ?, ?, ?, ?)"
    );

    const now = Date.now();
    policies.forEach((policy, i) => {
      const embeddingBuffer = new Float32Array(embeddings[i]).buffer;
      insert.run([
        policy.id,
        "policy",
        JSON.stringify(policy),
        new Uint8Array(embeddingBuffer),
        model,
        now,
      ]);
    });

    cases.forEach((caseDoc, i) => {
      const embeddingBuffer = new Float32Array(embeddings[policies.length + i]).buffer;
      insert.run([
        caseDoc.id,
        "case",
        JSON.stringify(caseDoc),
        new Uint8Array(embeddingBuffer),
        model,
        now,
      ]);
    });

    insert.free();
    await persistDatabase(db, dbPath);
    console.log(`[VectorStore] Seeded ${policies.length} policies and ${cases.length} cases`);
  }

  db.close();
};

export type AnyVectorStore = VectorStore | PostgresVectorStore;

const loadFromDatabase = async (dataDir: string) => {
  const { db } = await ensureDatabase(dataDir);
  const result = db.exec("SELECT id, type, payload, embedding, embedding_model FROM vectors");

  const policies: Array<PolicyDoc & { embedding: number[]; payloadHash: string; embeddingModel?: string }> = [];
  const cases: Array<CaseDoc & { embedding: number[]; payloadHash: string; embeddingModel?: string }> = [];

  if (result.length > 0) {
    const rows = result[0].values;
    for (const row of rows) {
      const [, type, payload, embeddingBlob, embeddingModel] = row as [string, string, string, Uint8Array, string | null];
      const parsedPayload = JSON.parse(payload) as PolicyDoc | CaseDoc;
      const payloadHash = sha256(stableStringify(parsedPayload));

      // Convert blob back to number array
      let embedding: number[];
      if (embeddingBlob instanceof Uint8Array) {
        const float32 = new Float32Array(
          embeddingBlob.buffer,
          embeddingBlob.byteOffset,
          Math.floor(embeddingBlob.byteLength / Float32Array.BYTES_PER_ELEMENT),
        );
        embedding = Array.from(float32);
      } else {
        // Fallback for old JSON format
        embedding = JSON.parse(embeddingBlob as unknown as string) as number[];
      }

      if (type === "policy") {
        policies.push({ ...(parsedPayload as PolicyDoc), embedding, payloadHash, ...(embeddingModel ? { embeddingModel } : {}) });
      } else {
        cases.push({ ...(parsedPayload as CaseDoc), embedding, payloadHash, ...(embeddingModel ? { embeddingModel } : {}) });
      }
    }
  }

  db.close();
  return { policies, cases };
};

export const loadVectorStore = async (config?: VectorStoreConfig): Promise<AnyVectorStore> => {
  const backend =
    config?.backend ??
    (typeof process.env.VECTOR_STORE_BACKEND === "string" && process.env.VECTOR_STORE_BACKEND.trim()
      ? (process.env.VECTOR_STORE_BACKEND.trim() as "sqljs" | "postgres")
      : undefined) ??
    (config?.postgresUrl || process.env.POSTGRES_URL ? "postgres" : "sqljs");

  if (backend === "postgres") {
    const postgresUrl = config?.postgresUrl ?? process.env.POSTGRES_URL;
    if (!postgresUrl) {
      throw new Error("VECTOR_STORE_BACKEND=postgres requires POSTGRES_URL (or VectorStoreConfig.postgresUrl)");
    }
    return loadPostgresVectorStore(postgresUrl, config);
  }

  const baseDir = resolveDataDir(config?.dataDir);
  await seedDatabase(baseDir, config);
  const { policies: dbPolicies, cases: dbCases } = await loadFromDatabase(baseDir);

  const [jsonPolicies, jsonCases] = await Promise.all([
    loadJson<PolicyDoc[]>(path.join(baseDir, "policies.json")),
    loadJson<CaseDoc[]>(path.join(baseDir, "cases.json")),
  ]);

  const jsonPoliciesById = new Map(jsonPolicies.map((p) => [p.id, p] as const));
  const jsonCasesById = new Map(jsonCases.map((c) => [c.id, c] as const));

  const mergedPolicies = dbPolicies.map((p) => {
    const json = jsonPoliciesById.get(p.id);
    if (json) return { ...json, embedding: p.embedding };
    const { payloadHash, embeddingModel, ...rest } = p;
    return rest;
  });

  const mergedCases = dbCases.map((c) => {
    const json = jsonCasesById.get(c.id);
    if (json) return { ...json, embedding: c.embedding };
    const { payloadHash, embeddingModel, ...rest } = c;
    return rest;
  });

  const store = new VectorStore(mergedPolicies, mergedCases, config);

  const dbPolicyById = new Map(dbPolicies.map((p) => [p.id, p] as const));
  const dbCaseById = new Map(dbCases.map((c) => [c.id, c] as const));

  for (const policy of jsonPolicies) {
    const expectedHash = sha256(stableStringify(policy));
    const existing = dbPolicyById.get(policy.id);
    const changed = !existing || existing.payloadHash !== expectedHash;
    if (changed) {
      await store.addPolicy(policy, { persist: true });
    }
  }
  for (const caseDoc of jsonCases) {
    const expectedHash = sha256(stableStringify(caseDoc));
    const existing = dbCaseById.get(caseDoc.id);
    const changed = !existing || existing.payloadHash !== expectedHash;
    if (changed) {
      await store.addCase(caseDoc, { persist: true });
    }
  }

  return store;
};

// =========================
// Postgres + pgvector backend
// =========================

const normalizeContent = (text: string): string => text.toLowerCase().replace(/\s+/g, " ").trim();

const toPgVector = (embedding: number[]): string => `[${embedding.map((n) => (Number.isFinite(n) ? n : 0)).join(",")}]`;

type PgPool = {
  query: (sql: string, params?: unknown[]) => Promise<{ rows: any[] }>;
  end: () => Promise<void>;
};

const loadPgPool = (postgresUrl: string): PgPool => {
  const require = createRequire(import.meta.url);
  let Pool: any;
  try {
    ({ Pool } = require("pg"));
  } catch {
    throw new Error(
      "Postgres backend requires the 'pg' package. Run: pnpm -C content-moderation-control-plane add pg",
    );
  }
  return new Pool({ connectionString: postgresUrl, max: 5 });
};

const ensurePostgresSchema = async (pool: PgPool) => {
  // Keep the schema in sync with scripts/db/schema.sql
  await pool.query("CREATE EXTENSION IF NOT EXISTS vector");
  await pool.query(`
    CREATE TABLE IF NOT EXISTS policies (
      id TEXT PRIMARY KEY,
      payload JSONB NOT NULL,
      payload_hash TEXT NOT NULL,
      category TEXT,
      severity TEXT,
      locales TEXT[] NOT NULL DEFAULT '{}',
      policy_references TEXT[] NOT NULL DEFAULT '{}',
      banned_terms TEXT[] NOT NULL DEFAULT '{}',
      embedding_model TEXT NOT NULL,
      embedding vector(${EMBEDDING_DIMENSIONS}) NOT NULL,
      updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS cases (
      id TEXT PRIMARY KEY,
      payload JSONB NOT NULL,
      payload_hash TEXT NOT NULL,
      content TEXT NOT NULL,
      normalized_content TEXT NOT NULL,
      locale TEXT,
      decision TEXT NOT NULL,
      category TEXT NOT NULL,
      policy_references TEXT[] NOT NULL DEFAULT '{}',
      source TEXT NOT NULL DEFAULT 'seed',
      reviewed_at TIMESTAMPTZ,
      review_reason TEXT,
      embedding_model TEXT NOT NULL,
      embedding vector(${EMBEDDING_DIMENSIONS}) NOT NULL,
      normalized_embedding vector(${EMBEDDING_DIMENSIONS}) NOT NULL,
      updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
  `);
  await pool.query("CREATE INDEX IF NOT EXISTS cases_normalized_content_idx ON cases (normalized_content)");
};

const batchEmbedOrFallback = async (
  texts: string[],
  apiKey?: string,
  baseUrl?: string,
): Promise<{ embeddings: number[][]; model: string; totalTokens: number; fallbackUsed: boolean }> => {
  if (apiKey) {
    try {
      const { embeddings, totalTokens } = await batchEmbed(texts, apiKey, baseUrl);
      return { embeddings: embeddings.map((e) => e), model: EMBEDDING_MODEL, totalTokens, fallbackUsed: false };
    } catch {
      // fall through
    }
  }
  return {
    embeddings: texts.map((t) => fallbackEmbed(t)),
    model: "fallback-hash",
    totalTokens: 0,
    fallbackUsed: true,
  };
};

class PostgresVectorStore {
  readonly pool: PgPool;
  private openAIApiKey?: string;
  private openAIBaseUrl: string;
  private stats: EmbeddingStats = { totalQueries: 0, totalTokens: 0 };
  private policiesCache: PolicyDoc[] = [];
  private casesCache: CaseDoc[] = [];

  constructor(postgresUrl: string, config?: VectorStoreConfig) {
    this.pool = loadPgPool(postgresUrl);
    this.openAIApiKey = config?.openAIApiKey;
    this.openAIBaseUrl = config?.openAIBaseUrl ?? "https://api.openai.com/v1";
  }

  async init(): Promise<void> {
    await ensurePostgresSchema(this.pool);
    const [policies, cases] = await Promise.all([
      this.pool.query("SELECT payload FROM policies"),
      this.pool.query("SELECT payload FROM cases"),
    ]);
    this.policiesCache = policies.rows.map((r) => r.payload as PolicyDoc);
    this.casesCache = cases.rows.map((r) => r.payload as CaseDoc);
  }

  async close(): Promise<void> {
    await this.pool.end();
  }

  async embedQuery(content: string): Promise<{
    embedding: number[];
    tokens: number;
    source: EmbeddingSource;
    model: string;
    fallbackUsed: boolean;
    error?: string;
  }> {
    if (this.openAIApiKey) {
      try {
        const result = await createOpenAIEmbedding(content, this.openAIApiKey, this.openAIBaseUrl);
        this.stats.totalQueries += 1;
        this.stats.totalTokens += result.usage.totalTokens;
        return {
          embedding: result.embedding,
          tokens: result.usage.totalTokens,
          source: "openai",
          model: EMBEDDING_MODEL,
          fallbackUsed: false,
        };
      } catch (error) {
        return {
          embedding: fallbackEmbed(content),
          tokens: 0,
          source: "fallback",
          model: "fallback-hash",
          fallbackUsed: true,
          error: error instanceof Error ? error.message : String(error),
        };
      }
    }
    return { embedding: fallbackEmbed(content), tokens: 0, source: "fallback", model: "fallback-hash", fallbackUsed: false };
  }

  async searchWithEmbeddingAndContent(embedding: number[], topK: number, locale?: string, content?: string): Promise<RetrievalResults> {
    const vec = toPgVector(embedding);
    const loc = typeof locale === "string" && locale.trim() ? locale.trim() : null;
    const norm = typeof content === "string" && content.trim() ? normalizeContent(content) : null;

    // 1) exact match (human_review) first
    const exactRows = norm
      ? await this.pool.query(
          `
          SELECT payload, 1.0::double precision AS score
          FROM cases
          WHERE source = 'human_review' AND normalized_content = $1
          LIMIT 5
        `,
          [norm],
        )
      : { rows: [] as any[] };

    // 2) similarity search
    const casesRows = await this.pool.query(
      `
      SELECT payload, (1.0 / (1.0 + (embedding <=> $1::vector)))::double precision AS score
      FROM cases
      WHERE ($2::text IS NULL OR locale IS NULL OR locale = $2)
      ORDER BY embedding <=> $1::vector
      LIMIT $3
    `,
      [vec, loc, Math.max(1, Math.min(50, topK))],
    );

    const policyRows = await this.pool.query(
      `
      SELECT payload, (1.0 / (1.0 + (embedding <=> $1::vector)))::double precision AS score
      FROM policies
      WHERE ($2::text IS NULL OR array_length(locales, 1) IS NULL OR array_length(locales, 1) = 0 OR $2 = ANY(locales))
      ORDER BY embedding <=> $1::vector
      LIMIT $3
    `,
      [vec, loc, Math.max(1, Math.min(50, topK))],
    );

    const policies = policyRows.rows
      .map((r) => ({ ...(r.payload as PolicyDoc), score: Number(r.score) }))
      .slice(0, topK);

    const seen = new Set<string>();
    const mergedCases = [...exactRows.rows, ...casesRows.rows]
      .map((r) => ({ ...(r.payload as CaseDoc), score: Number(r.score) }))
      .filter((c) => {
        if (!c.id) return false;
        if (seen.has(c.id)) return false;
        seen.add(c.id);
        return true;
      })
      .slice(0, topK);

    return { policies, cases: mergedCases };
  }

  async searchWithEmbedding(embedding: number[], topK: number, locale?: string): Promise<RetrievalResults> {
    return this.searchWithEmbeddingAndContent(embedding, topK, locale, undefined);
  }

  private policyMatchesLocale(policy: PolicyDoc, locale?: string): boolean {
    if (!locale) return true;
    if (!policy.locales || policy.locales.length === 0) return true;
    return policy.locales.includes(locale);
  }

  getBannedTerms(locale?: string): string[] {
    const terms = new Set<string>();
    for (const policy of this.policiesCache) {
      if (!this.policyMatchesLocale(policy, locale)) continue;
      for (const term of policy.bannedTerms ?? []) terms.add(term.toLowerCase());
    }
    return Array.from(terms);
  }

  getPolicies(): PolicyDoc[] {
    return [...this.policiesCache];
  }

  getCases(): CaseDoc[] {
    return [...this.casesCache];
  }

  getStats(): EmbeddingStats {
    return { ...this.stats };
  }

  async addPolicy(policy: PolicyDoc, options?: { persist?: boolean }): Promise<void> {
    if (!options?.persist) return;
    const textToEmbed = `${policy.title} ${policy.text}`;
    const payloadHash = sha256(stableStringify(policy));
    const embedRes = await batchEmbedOrFallback([textToEmbed], this.openAIApiKey, this.openAIBaseUrl);
    const embedding = embedRes.embeddings[0];
    await this.pool.query(
      `
      INSERT INTO policies (id, payload, payload_hash, category, severity, locales, policy_references, banned_terms, embedding_model, embedding, updated_at)
      VALUES ($1, $2::jsonb, $3, $4, $5, $6::text[], $7::text[], $8::text[], $9, $10::vector, now())
      ON CONFLICT (id) DO UPDATE SET
        payload = excluded.payload,
        payload_hash = excluded.payload_hash,
        category = excluded.category,
        severity = excluded.severity,
        locales = excluded.locales,
        policy_references = excluded.policy_references,
        banned_terms = excluded.banned_terms,
        embedding_model = excluded.embedding_model,
        embedding = excluded.embedding,
        updated_at = now()
    `,
      [
        policy.id,
        JSON.stringify(policy),
        payloadHash,
        policy.category ?? null,
        policy.severity ?? null,
        policy.locales ?? [],
        policy.references ?? [],
        policy.bannedTerms ?? [],
        embedRes.model,
        toPgVector(embedding),
      ],
    );

    const idx = this.policiesCache.findIndex((p) => p.id === policy.id);
    if (idx >= 0) this.policiesCache[idx] = policy;
    else this.policiesCache.push(policy);
  }

  async addCase(caseDoc: CaseDoc, options?: { persist?: boolean }): Promise<void> {
    if (!options?.persist) return;
    const payloadHash = sha256(stableStringify(caseDoc));
    const normalized = normalizeContent(caseDoc.content);
    const embedRes = await batchEmbedOrFallback([caseDoc.content, normalized], this.openAIApiKey, this.openAIBaseUrl);
    const raw = embedRes.embeddings[0];
    const norm = embedRes.embeddings[1];

    await this.pool.query(
      `
      INSERT INTO cases (
        id, payload, payload_hash, content, normalized_content, locale, decision, category, policy_references,
        source, reviewed_at, review_reason, embedding_model, embedding, normalized_embedding, updated_at
      )
      VALUES (
        $1, $2::jsonb, $3, $4, $5, $6, $7, $8, $9::text[],
        $10, $11, $12, $13, $14::vector, $15::vector, now()
      )
      ON CONFLICT (id) DO UPDATE SET
        payload = excluded.payload,
        payload_hash = excluded.payload_hash,
        content = excluded.content,
        normalized_content = excluded.normalized_content,
        locale = excluded.locale,
        decision = excluded.decision,
        category = excluded.category,
        policy_references = excluded.policy_references,
        source = excluded.source,
        reviewed_at = excluded.reviewed_at,
        review_reason = excluded.review_reason,
        embedding_model = excluded.embedding_model,
        embedding = excluded.embedding,
        normalized_embedding = excluded.normalized_embedding,
        updated_at = now()
    `,
      [
        caseDoc.id,
        JSON.stringify(caseDoc),
        payloadHash,
        caseDoc.content,
        normalized,
        caseDoc.locale ?? null,
        caseDoc.decision,
        caseDoc.category,
        caseDoc.policyReferences ?? [],
        caseDoc.source ?? "seed",
        caseDoc.reviewedAt ? new Date(caseDoc.reviewedAt) : null,
        (caseDoc as any).reviewReason ?? null,
        embedRes.model,
        toPgVector(raw),
        toPgVector(norm),
      ],
    );

    const idx = this.casesCache.findIndex((c) => c.id === caseDoc.id);
    if (idx >= 0) this.casesCache[idx] = caseDoc;
    else this.casesCache.push(caseDoc);
  }
}

const loadPostgresVectorStore = async (postgresUrl: string, config?: VectorStoreConfig): Promise<PostgresVectorStore> => {
  const store = new PostgresVectorStore(postgresUrl, config);
  await store.init();

  // Seed from JSON (idempotent based on payload hash)
  const baseDir = resolveDataDir(config?.dataDir);
  const [jsonPolicies, jsonCases] = await Promise.all([
    loadJson<PolicyDoc[]>(path.join(baseDir, "policies.json")),
    loadJson<CaseDoc[]>(path.join(baseDir, "cases.json")),
  ]);

  const existingPolicies = await store.pool.query("SELECT id, payload_hash FROM policies");
  const existingCases = await store.pool.query("SELECT id, payload_hash FROM cases");
  const policyHashById = new Map(existingPolicies.rows.map((r) => [String(r.id), String(r.payload_hash)] as const));
  const caseHashById = new Map(existingCases.rows.map((r) => [String(r.id), String(r.payload_hash)] as const));

  for (const p of jsonPolicies) {
    const h = sha256(stableStringify(p));
    if (policyHashById.get(p.id) !== h) await store.addPolicy(p, { persist: true });
  }
  for (const c of jsonCases) {
    const h = sha256(stableStringify(c));
    if (caseHashById.get(c.id) !== h) await store.addCase(c, { persist: true });
  }

  return store;
};

// Utility to re-seed the database with fresh embeddings
export const reseedVectorStore = async (config?: VectorStoreConfig): Promise<void> => {
  const baseDir = resolveDataDir(config?.dataDir);
  const { db, dbPath } = await ensureDatabase(baseDir);
  db.run("DELETE FROM vectors");
  await persistDatabase(db, dbPath);
  db.close();
  await seedDatabase(baseDir, config);
};
