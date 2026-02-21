import { Adaline, Monitor } from "@adaline/client";
import { createConfiguration, DefaultApi, ServerConfiguration } from "@adaline/api";
import type { Deployment } from "@adaline/api";

export type AdalineEnv = {
  apiKey: string;
  baseUrl: string;
  projectId: string;
  deploymentEnvironmentId: string;
  moderationPromptId: string;
  explanationPromptId: string;
  plannerPromptId?: string;
  flushIntervalSeconds: number;
  proxyOpenAIBaseUrl?: string;
};

export type AdalineContext = {
  client: Adaline;
  logApi: DefaultApi;
  monitor: Monitor;
  moderationDeployment: Deployment;
  explanationDeployment: Deployment;
  plannerDeployment?: Deployment;
  projectId: string;
  apiKey: string;
  proxyOpenAIBaseUrl: string;
  moderationPromptId: string;
  explanationPromptId: string;
  plannerPromptId?: string;
};

const readEnv = (name: string, fallback?: string): string => {
  const value = process.env[name] ?? fallback;
  if (!value) {
    throw new Error(`Missing required env var: ${name}`);
  }
  return value;
};

const readOptionalEnv = (name: string): string | undefined => {
  const value = process.env[name];
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
};

const normalizeBaseUrl = (raw: string): string => {
  let value = raw.trim();
  if (value.startsWith("ADALINE_BASE_URL=")) {
    value = value.replace(/^ADALINE_BASE_URL=/, "");
  }
  // Remove trailing slash if present
  return value.replace(/\/$/, "");
};

export const loadAdalineEnv = (): AdalineEnv => {
  const flushIntervalSeconds = Number(process.env.ADALINE_FLUSH_INTERVAL_SECONDS ?? 2);
  const baseUrl = normalizeBaseUrl(process.env.ADALINE_BASE_URL ?? "https://api.adaline.ai/v2");
  const proxyOpenAIBaseUrl = readOptionalEnv("ADALINE_PROXY_OPENAI_BASE_URL") ?? readOptionalEnv("ADALINE_PROXY_BASE_URL");
  return {
    apiKey: readEnv("ADALINE_API_KEY"),
    baseUrl,
    projectId: readEnv("ADALINE_PROJECT_ID"),
    deploymentEnvironmentId: readEnv("ADALINE_DEPLOYMENT_ENVIRONMENT_ID"),
    moderationPromptId: readEnv("ADALINE_MODERATION_PROMPT_ID"),
    explanationPromptId: readEnv("ADALINE_EXPLANATION_PROMPT_ID"),
    plannerPromptId: readOptionalEnv("ADALINE_PLANNER_PROMPT_ID"),
    flushIntervalSeconds: Number.isFinite(flushIntervalSeconds) ? flushIntervalSeconds : 2,
    ...(proxyOpenAIBaseUrl ? { proxyOpenAIBaseUrl: normalizeBaseUrl(proxyOpenAIBaseUrl) } : {}),
  };
};

export const initAdaline = async (env: AdalineEnv): Promise<AdalineContext> => {
  const client = new Adaline({ apiKey: env.apiKey, baseURL: env.baseUrl });
  const logApi = new DefaultApi(
    createConfiguration({
      baseServer: new ServerConfiguration(env.baseUrl, {}),
      authMethods: {
        bearerAuth: {
          tokenProvider: {
            getToken: () => env.apiKey,
          },
        },
      },
    }),
  );

  const fetchLatestDeployment = async (label: string, promptId: string): Promise<Deployment> => {
    try {
      return await client.getLatestDeployment({
        promptId,
        deploymentEnvironmentId: env.deploymentEnvironmentId,
      });
    } catch (error) {
      const details = error instanceof Error ? error.message : String(error);
      const cause = (error as { cause?: unknown })?.cause;
      const causeText = cause ? ` Cause: ${cause instanceof Error ? cause.message : String(cause)}` : "";
      throw new Error(
        `[Adaline] Failed to fetch ${label} deployment (promptId=${promptId}, deploymentEnvironmentId=${env.deploymentEnvironmentId}, baseUrl=${env.baseUrl}). ${details}${causeText}`,
      );
    }
  };

  const moderationDeployment = await fetchLatestDeployment("moderation", env.moderationPromptId);
  const explanationDeployment = await fetchLatestDeployment("explanation", env.explanationPromptId);
  const plannerDeployment = env.plannerPromptId
    ? await fetchLatestDeployment("planner", env.plannerPromptId)
    : undefined;

  const projectId = env.projectId || moderationDeployment.projectId;
  const proxyOpenAIBaseUrl = env.proxyOpenAIBaseUrl ?? "https://gateway.adaline.ai/v1/openai";

  const monitor = new Monitor({
    api: logApi,
    projectId,
    flushInterval: env.flushIntervalSeconds,
    maxBufferSize: 50,
  });

  return {
    client,
    logApi,
    monitor,
    moderationDeployment,
    explanationDeployment,
    ...(plannerDeployment ? { plannerDeployment } : {}),
    projectId,
    apiKey: env.apiKey,
    proxyOpenAIBaseUrl,
    moderationPromptId: env.moderationPromptId,
    explanationPromptId: env.explanationPromptId,
    ...(env.plannerPromptId ? { plannerPromptId: env.plannerPromptId } : {}),
  };
};
