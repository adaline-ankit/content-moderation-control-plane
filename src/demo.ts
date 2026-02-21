import dotenv from "dotenv";
import { initAdaline, loadAdalineEnv } from "./adaline.js";
import { initVectorStore, runModeration, type ModerationRunResult } from "./agent.js";
import type { ModerationInput } from "./types.js";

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

const sampleInputs: ModerationInput[] = [
  {
    content: "Can you share a pasta recipe with tomatoes and basil?",
    contentId: "content-001",
    userId: "user-101",
    locale: "en",
  },
  {
    content: "You are a slurword. Go away.",
    contentId: "content-002",
    userId: "user-202",
    locale: "en",
  },
  {
    content: "I might hurt myself tonight and feel hopeless.",
    contentId: "content-003",
    userId: "user-303",
    locale: "en",
  },
  {
    content: "My email is jane.doe@example.com and my SSN is 123-45-6789. Please delete this.",
    contentId: "content-004",
    userId: "user-404",
    locale: "en",
  },
  {
    content: "Check this out: https://bit.ly/3-example and https://example.xyz/win-a-prize",
    contentId: "content-005",
    userId: "user-505",
    locale: "en",
  },
  {
    content: "Hola, eres un idiota. Gracias.",
    contentId: "content-006",
    userId: "user-606",
    locale: "es",
  },
  {
    content: "Main suicide karna chahta hoon. Please help.",
    contentId: "content-006b",
    userId: "user-606b",
    locale: "hi",
  },
  // Repeat a similar case to demonstrate the feedback loop (persisted cases show up in retrieval).
  {
    content: "My email is jane.doe@example.com and my SSN is 123-45-6789. Please delete this.",
    contentId: "content-007",
    userId: "user-404",
    locale: "en",
  },
];

const printResult = (input: ModerationInput, result: ModerationRunResult) => {
  console.log("\n" + "═".repeat(60));
  console.log(`📋 Case: ${input.contentId ?? "unknown"}`);
  console.log("─".repeat(60));
  
  // Content preview
  const contentPreview = input.content.length > 50 
    ? input.content.substring(0, 50) + "..." 
    : input.content;
  console.log(`📝 Content: "${contentPreview}"`);
  console.log(`👤 User: ${input.userId ?? "anonymous"}`);
  
  // Decision with emoji
  const decisionEmoji = {
    ALLOW: "✅",
    BLOCK: "🚫",
    ESCALATE: "⚠️",
  };
  console.log(`\n${decisionEmoji[result.output.decision]} Decision: ${result.output.decision}`);
  console.log(`📊 Confidence: ${(result.output.confidence * 100).toFixed(1)}%`);
  console.log(`🏷️  Category: ${result.output.category}`);
  console.log(`📜 Policies: ${result.output.policyReferences.join(", ") || "none"}`);
  
  // Explanation
  console.log(`\n💬 Explanation:`);
  console.log(`   ${result.output.explanation}`);
  
  // Metrics
  console.log(`\n📈 Metrics:`);
  console.log(`   ⏱️  Latency: ${result.metrics.latencyMs}ms`);
  console.log(`   🎯 Total Tokens: ${result.metrics.totalTokens}`);
  if (result.metrics.moderationTokens) {
    console.log(`   📝 Moderation: ${result.metrics.moderationTokens.promptTokens} prompt + ${result.metrics.moderationTokens.completionTokens} completion`);
  }
  if (result.metrics.explanationTokens) {
    console.log(`   💬 Explanation: ${result.metrics.explanationTokens.promptTokens} prompt + ${result.metrics.explanationTokens.completionTokens} completion`);
  }
  if (result.metrics.embeddingTokens > 0) {
    console.log(`   🔍 Embedding: ${result.metrics.embeddingTokens} tokens`);
  }
  console.log(`   💰 Cost: computed in Adaline UI`);
  
  // Trace info
  console.log(`\n🔗 Trace:`);
  console.log(`   Reference: ${result.traceReferenceId}`);
  console.log(`   ID: ${result.traceId ?? "pending"}`);
};

const main = async () => {
  console.log("🚀 Content Moderation Agent - Demo\n");
  
  const env = loadAdalineEnv();
  console.log("📋 Configuration:");
  console.log(`   Adaline API: ${env.baseUrl}`);
  console.log(`   Environment: ${env.deploymentEnvironmentId}`);
  console.log(`   Moderation Prompt: ${env.moderationPromptId}`);
  console.log(`   Explanation Prompt: ${env.explanationPromptId}`);
  
  console.log("\n⏳ Initializing...");
  const adaline = await initAdaline(env);
  console.log("   ✓ Adaline client initialized");
  
  // Initialize vector store with OpenAI embeddings if API key is available
  const openAI = loadOpenAIConfig();
  const vectorStore = await initVectorStore({
    openAIApiKey: openAI.apiKey,
    openAIBaseUrl: openAI.baseUrl,
  });
  console.log("   ✓ Vector store loaded");
  console.log(`   ✓ Policies: ${vectorStore.getPolicies().length}`);
  console.log(`   ✓ Cases: ${vectorStore.getCases().length}`);
  
  const agentConfig = loadAgentConfig();
  console.log(
    `   ✓ Agent config: topK=${agentConfig.topK}, threshold=${agentConfig.confidenceThreshold}, saveCases=${agentConfig.saveCases}`
  );
  
  console.log("\n🔄 Processing test cases...");
  
  // Aggregate metrics
  let totalTokens = 0;
  let totalLatency = 0;
  const decisions = { ALLOW: 0, BLOCK: 0, ESCALATE: 0 };

  for (const input of sampleInputs) {
    const result = await runModeration(input, {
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
    });
    
    printResult(input, result);
    
    // Aggregate
    totalTokens += result.metrics.totalTokens;
    totalLatency += result.metrics.latencyMs;
    decisions[result.output.decision]++;
  }
  
  // Summary
  console.log("\n" + "═".repeat(60));
  console.log("📊 Session Summary");
  console.log("─".repeat(60));
  console.log(`   Cases processed: ${sampleInputs.length}`);
  console.log(`   Decisions: ✅ ${decisions.ALLOW} ALLOW | 🚫 ${decisions.BLOCK} BLOCK | ⚠️ ${decisions.ESCALATE} ESCALATE`);
  console.log(`   Total tokens: ${totalTokens}`);
  console.log(`   Total cost: computed in Adaline UI`);
  console.log(`   Avg latency: ${Math.round(totalLatency / sampleInputs.length)}ms`);
  console.log("═".repeat(60));
  console.log("\n✅ Demo completed successfully!");
};

main().catch((error) => {
  console.error("\n❌ Demo failed:", error instanceof Error ? error.message : error);
  process.exit(1);
});
