import dotenv from "dotenv";
import { initVectorStore } from "./agent.js";

dotenv.config();

const main = async () => {
  const openAIApiKey = process.env.OPENAI_API_KEY;
  const openAIBaseUrl = process.env.OPENAI_BASE_URL;

  const store = await initVectorStore({
    openAIApiKey,
    openAIBaseUrl,
    backend: (process.env.VECTOR_STORE_BACKEND as any) ?? undefined,
    postgresUrl: process.env.POSTGRES_URL,
  });

  // These are cached for the Postgres backend and in-memory for the sqlite backend.
  const policies = store.getPolicies().length;
  const cases = store.getCases().length;
  console.log(`[dbSeed] Vector store ready. policies=${policies} cases=${cases}`);
};

main().catch((err) => {
  console.error("[dbSeed] Failed:", err instanceof Error ? err.message : err);
  process.exit(1);
});

