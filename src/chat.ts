import dotenv from "dotenv";
import { createInterface } from "readline/promises";
import { stdin as input, stdout as output } from "process";
import { initAdaline, loadAdalineEnv } from "./adaline.js";
import { initVectorStore, runModeration } from "./agent.js";

dotenv.config();

const loadOpenAIConfig = () => {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) {
    throw new Error("Missing required env var: OPENAI_API_KEY");
  }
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

const help = () => {
  console.log("\nCommands:");
  console.log("  :help              Show help");
  console.log("  :locale <code>     Set locale (default: en)");
  console.log("                    Examples: en, es, hi, hinglish, bn, ta, te, kn, ml, gu, pa, mr");
  console.log("  :user <id>         Set userId (default: user-chat)");
  console.log("  exit               Quit\n");
};

const main = async () => {
  const env = loadAdalineEnv();
  const openAI = loadOpenAIConfig();
  const agentConfig = loadAgentConfig();

  console.log("Content Moderation Agent - Chat");
  console.log(`Adaline: ${env.baseUrl}`);
  console.log(`Env: ${env.deploymentEnvironmentId}`);
  console.log(`saveCases=${agentConfig.saveCases}, topK=${agentConfig.topK}, threshold=${agentConfig.confidenceThreshold}`);
  help();

  const adaline = await initAdaline(env);
  const vectorStore = await initVectorStore({
    openAIApiKey: openAI.apiKey,
    openAIBaseUrl: openAI.baseUrl,
  });

  const rl = createInterface({ input, output });
  let locale = "en";
  let userId = "user-chat";
  let i = 1;

  try {
    while (true) {
      const line = (await rl.question("> ")).trim();
      if (!line) continue;
      if (line === "exit") break;
      if (line === ":help") {
        help();
        continue;
      }
      if (line.startsWith(":locale ")) {
        const next = line.replace(":locale ", "").trim();
        locale = next || locale;
        console.log(`locale=${locale}`);
        continue;
      }
      if (line.startsWith(":user ")) {
        userId = line.replace(":user ", "").trim() || userId;
        console.log(`userId=${userId}`);
        continue;
      }

      const result = await runModeration(
        { content: line, contentId: `chat-${i}`, userId, locale },
        {
          adaline,
          vectorStore,
          config: {
            openAI,
            topK: agentConfig.topK,
            confidenceThreshold: agentConfig.confidenceThreshold,
            streamModels: agentConfig.streamModels,
            streamChunkLimit: agentConfig.streamChunkLimit,
            saveCases: agentConfig.saveCases,
            publicApis: agentConfig.publicApis,
          },
        }
      );
      i += 1;

      console.log(`${result.output.decision} (${Math.round(result.output.confidence * 100)}%) - ${result.output.category}`);
      console.log(`Policies: ${result.output.policyReferences.join(", ") || "none"}`);
      console.log(`Explanation: ${result.output.explanation}`);
      console.log(`TraceRef: ${result.traceReferenceId} TraceId: ${result.traceId ?? "pending"}`);
    }
  } finally {
    rl.close();
  }
};

main().catch((error) => {
  console.error("Chat failed:", error instanceof Error ? error.message : error);
  process.exit(1);
});
