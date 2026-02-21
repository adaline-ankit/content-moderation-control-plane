import type { Deployment } from "@adaline/api";

export type RenderedMessage = { role: string; content: string };

export type OpenAIConfig = {
  apiKey: string;
  baseUrl: string;
};

export type TokenUsage = {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
};

export type StreamChunk = {
  tMs: number;
  delta: string;
};


/**
 * Normalizes OpenAI model names by removing date suffixes.
 * Handles variants like "gpt-5.2-2025-12-11" -> "gpt-5.2" or "gpt-4o-2024-08-06" -> "gpt-4o"
 * This ensures consistency with the base model names used in pricing and model registration.
 * 
 * @param modelName - The model name to normalize (may include date suffix)
 * @returns The normalized base model name
 */
export const normalizeOpenAIModelName = (modelName: string): string => {
  // Pattern to match date suffixes like -2025-12-11 or -20240806
  const dateSuffixPattern = /-(\d{4}-\d{2}-\d{2}|\d{8})$/;
  
  // Remove date suffixes iteratively (in case there are multiple)
  let normalized = modelName;
  while (dateSuffixPattern.test(normalized)) {
    normalized = normalized.replace(dateSuffixPattern, "");
  }
  
  return normalized;
};

const coerceFiniteNumber = (value: unknown): number | undefined => {
  if (typeof value === "number") return Number.isFinite(value) ? value : undefined;
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (!trimmed) return undefined;
    const n = Number(trimmed);
    return Number.isFinite(n) ? n : undefined;
  }
  return undefined;
};

const getNumberSetting = (settings: Record<string, unknown> | undefined, key: string): number | undefined =>
  settings && typeof settings === "object" ? coerceFiniteNumber((settings as Record<string, unknown>)[key]) : undefined;

const getPositiveIntSetting = (settings: Record<string, unknown> | undefined, key: string): number | undefined => {
  const n = getNumberSetting(settings, key);
  if (n === undefined) return undefined;
  const i = Math.trunc(n);
  return i > 0 ? i : undefined;
};

const replaceVariables = (text: string, variables: Record<string, string>) => {
  let result = text;
  for (const [key, value] of Object.entries(variables)) {
    result = result.split(`{{${key}}}`).join(value);
  }
  return result;
};

const contentToText = (content: unknown, variables: Record<string, string>): string => {
  if (typeof content === "string") {
    return replaceVariables(content, variables);
  }

  if (Array.isArray(content)) {
    return content
      .map((item) => {
        if (typeof item === "string") {
          return replaceVariables(item, variables);
        }
        if (item && typeof item === "object" && "value" in item) {
          const raw = String((item as { value: string }).value);
          return replaceVariables(raw, variables);
        }
        return "";
      })
      .filter(Boolean)
      .join("\n");
  }

  if (content && typeof content === "object" && "value" in content) {
    return replaceVariables(String((content as { value: string }).value), variables);
  }

  return "";
};

export const renderPromptMessages = (
  deployment: Deployment,
  variables: Record<string, string>
): RenderedMessage[] => {
  const prompt = deployment.prompt as { messages?: Array<{ role: string; content: unknown }> };
  const messages = prompt.messages ?? [];
  return messages.map((message) => ({
    role: message.role,
    content: contentToText(message.content, variables),
  }));
};

export type OpenAIResponse = {
  id?: string;
  object?: string;
  created?: number;
  model?: string;
  choices?: Array<{
    index: number;
    // content can be string OR parsed object (when using json_schema response_format)
    message?: { role: string; content?: string | Record<string, unknown> | null; refusal?: string | null };
    finish_reason?: string;
  }>;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    prompt_tokens_details?: {
      cached_tokens?: number;
      audio_tokens?: number;
    };
    completion_tokens_details?: {
      reasoning_tokens?: number;
      audio_tokens?: number;
      accepted_prediction_tokens?: number;
      rejected_prediction_tokens?: number;
    };
  };
  error?: { message?: string; type?: string; code?: string };
};

export type PromptResult = {
  rawResponse: OpenAIResponse;
  requestBody?: Record<string, unknown>;
  adalineOutput: AdalineNativeOutput;
  content: string;
  tokenUsage?: TokenUsage;
  model?: string;
  latencyMs: number;
  error?: string;
};

// Adaline's native output format that the parser can understand
// This is the AdxLogSpanContentOutput format that parseAdxLogSpanContentModelOutput expects
export type AdalineNativeOutput = {
  messages: Array<{
    role: string;
    content: Array<{ modality: "text"; value: string }>;
  }>;
  tokenUsage?: {
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
  };
};

// Transform OpenAI response to Adaline's native format for proper token tracking
// The parseAdxLogSpanContentModelOutput function expects this format
const toAdalineNativeOutput = (response: OpenAIResponse): AdalineNativeOutput => {
  const messages: AdalineNativeOutput["messages"] = [];

  if (response.choices) {
    for (const choice of response.choices) {
      if (choice.message) {
        let textContent: string;
        const content = choice.message.content;
        const refusal = choice.message.refusal;

        if (content === null || content === undefined) {
          textContent = typeof refusal === "string" ? refusal : "";
        } else if (typeof content === "object") {
          textContent = JSON.stringify(content);
        } else {
          textContent = content;
        }

        messages.push({
          role: choice.message.role,
          content: [{ modality: "text", value: textContent }],
        });
      }
    }
  }

  return {
    messages,
    tokenUsage: response.usage ? {
      promptTokens: response.usage.prompt_tokens,
      completionTokens: response.usage.completion_tokens,
      totalTokens: response.usage.total_tokens,
    } : undefined,
  };
};

/**
 * Strip JSON Schema keywords that OpenAI's strict structured outputs doesn't support.
 * OpenAI only allows structural keywords; validation-only constraints cause 400 errors.
 */
const sanitizeSchemaForOpenAI = (schema: unknown): unknown => {
  if (schema === null || schema === undefined || typeof schema !== "object") return schema;
  if (Array.isArray(schema)) return schema.map(sanitizeSchemaForOpenAI);

  const UNSUPPORTED_KEYS = new Set([
    "uniqueItems", "minItems", "maxItems",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "pattern", "format",
    "minProperties", "maxProperties",
  ]);

  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(schema as Record<string, unknown>)) {
    if (UNSUPPORTED_KEYS.has(key)) continue;
    out[key] = sanitizeSchemaForOpenAI(value);
  }
  return out;
};

const callOpenAIChat = async (
  config: OpenAIConfig,
  model: string,
  messages: RenderedMessage[],
  settings?: Record<string, unknown>,
  options?: { ignoreResponseFormat?: boolean; extraHeaders?: Record<string, string> }
): Promise<PromptResult> => {
  const startTime = Date.now();

  const body: Record<string, unknown> = {
    model,
    messages: messages.map((message) => ({ role: message.role, content: message.content })),
  };

  if (settings && typeof settings === "object") {
    const temperature = getNumberSetting(settings, "temperature");
    if (temperature !== undefined) body.temperature = temperature;

    const maxTokens = getPositiveIntSetting(settings, "maxTokens");
    if (maxTokens !== undefined) {
      // GPT-5.x models require max_completion_tokens instead of max_tokens
      const isNewModel = model.startsWith("gpt-5") || model.startsWith("o1") || model.startsWith("o3");
      if (isNewModel) {
        body.max_completion_tokens = maxTokens;
      } else {
        body.max_tokens = maxTokens;
      }
    }
    if (settings.responseFormat === "json_schema" && settings.responseSchema) {
      if (!options?.ignoreResponseFormat) {
        body.response_format = {
          type: "json_schema",
          json_schema: sanitizeSchemaForOpenAI(settings.responseSchema),
        };
      }
    }
  }

  let response: Response;
  try {
    response = await fetch(`${config.baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${config.apiKey}`,
        "Content-Type": "application/json",
        ...(options?.extraHeaders ?? {}),
      },
      body: JSON.stringify(body),
    });
  } catch (error) {
    const latencyMs = Date.now() - startTime;
    const errorResponse = { error: { message: "fetch_failed", type: String(error) } };
    return {
      rawResponse: errorResponse,
      adalineOutput: { messages: [] },
      content: "",
      latencyMs,
      error: `OpenAI fetch failed: ${error instanceof Error ? error.message : String(error)}`,
    };
  }

  const latencyMs = Date.now() - startTime;
  const rawText = await response.text().catch(() => "");
  let rawResponse: OpenAIResponse;
  try {
    rawResponse = rawText ? (JSON.parse(rawText) as OpenAIResponse) : ({ error: { message: "empty_response" } } as OpenAIResponse);
  } catch (error) {
    return {
      rawResponse: { error: { message: "invalid_json_response", type: error instanceof Error ? error.message : String(error) } },
      adalineOutput: {
        messages: [
          {
            role: "assistant",
            content: [{ modality: "text", value: rawText || "OpenAI returned non-JSON response." }],
          },
        ],
      },
      content: "",
      latencyMs,
      error: `OpenAI returned invalid JSON (status=${response.status}).`,
    };
  }

  if (!response.ok) {
    return {
      rawResponse,
      adalineOutput: {
        messages: [
          {
            role: "assistant",
            content: [
              {
                modality: "text",
                value: rawResponse.error?.message ?? `OpenAI request failed (status=${response.status})`,
              },
            ],
          },
        ],
      },
      content: "",
      latencyMs,
      error: rawResponse.error?.message ?? "OpenAI request failed",
    };
  }

  // Transform to Adaline's native format for proper token tracking
  const adalineOutput = toAdalineNativeOutput(rawResponse);

  // Extract content as string (could be object for structured outputs)
  const firstMessage = rawResponse.choices?.[0]?.message;
  const contentRaw = firstMessage?.content;
  const refusalRaw = firstMessage?.refusal;
  const content =
    typeof contentRaw === "string"
      ? contentRaw
      : contentRaw !== null && typeof contentRaw === "object"
        ? JSON.stringify(contentRaw)
        : typeof refusalRaw === "string"
          ? refusalRaw
          : "";

  // If we got a 200 OK but there's no assistant content, treat it as an error for better debuggability.
  if (!content.trim() && (!rawResponse.choices || rawResponse.choices.length === 0)) {
    return {
      rawResponse,
      adalineOutput: {
        messages: [
          {
            role: "assistant",
            content: [{ modality: "text", value: JSON.stringify(rawResponse) }],
          },
        ],
      },
      content: "",
      latencyMs,
      error: "OpenAI response missing choices/content",
    };
  }
  
  // Normalize model name: OpenAI may return model names with date suffixes (e.g., gpt-5.2-2025-12-11)
  // but we should use the base model name that was actually requested (e.g., gpt-5.2)
  // This ensures consistency and proper cost calculation
  const responseModel = rawResponse.model ?? model;
  // Normalize the response model to remove date suffixes, then use the requested model if they match
  const normalizedResponseModel = normalizeOpenAIModelName(responseModel);
  // Use the requested model (which is already normalized) if the response model normalizes to it
  // Otherwise, use the normalized response model
  const actualModel = normalizedResponseModel === model ? model : normalizedResponseModel;

  // Extract token usage
  let tokenUsage: TokenUsage | undefined;
  // Let Adaline calculate cost automatically - don't calculate it here
  if (rawResponse.usage) {
    tokenUsage = {
      promptTokens: rawResponse.usage.prompt_tokens,
      completionTokens: rawResponse.usage.completion_tokens,
      totalTokens: rawResponse.usage.total_tokens,
    };
  }

  return {
    rawResponse,
    requestBody: body,
    adalineOutput,
    content,
    tokenUsage,
    model: actualModel,
    latencyMs,
  };
};

const toAdalineNativeOutputFromText = (role: string, textContent: string, usage?: TokenUsage): AdalineNativeOutput => {
  return {
    messages: [
      {
        role,
        content: [{ modality: "text", value: textContent }],
      },
    ],
    tokenUsage: usage
      ? { promptTokens: usage.promptTokens, completionTokens: usage.completionTokens, totalTokens: usage.totalTokens }
      : undefined,
  };
};

const parseSseEvents = (buffer: string): { events: string[]; rest: string } => {
  // SSE events are separated by blank lines. Handle both \n\n and \r\n\r\n.
  const events: string[] = [];
  let remaining = buffer;
  while (true) {
    const idx = remaining.indexOf("\n\n");
    const idxCr = remaining.indexOf("\r\n\r\n");
    const sepIdx =
      idx === -1 ? idxCr : idxCr === -1 ? idx : Math.min(idx, idxCr);
    if (sepIdx === -1) break;
    const sepLen = remaining.startsWith("\r\n\r\n", sepIdx) ? 4 : 2;
    events.push(remaining.slice(0, sepIdx));
    remaining = remaining.slice(sepIdx + sepLen);
  }
  return { events, rest: remaining };
};

const callOpenAIChatStream = async (
  config: OpenAIConfig,
  model: string,
  messages: RenderedMessage[],
  settings?: Record<string, unknown>,
  options?: { chunkLimit?: number; timeoutMs?: number; ignoreResponseFormat?: boolean; extraHeaders?: Record<string, string> }
): Promise<{
  rawResponse: OpenAIResponse;
  requestBody?: Record<string, unknown>;
  adalineOutput: AdalineNativeOutput;
  content: string;
  tokenUsage?: TokenUsage;
  model?: string;
  latencyMs: number;
  error?: string;
  stream: { chunks: StreamChunk[]; aggregateText: string };
}> => {
  const startTime = Date.now();
  const timeoutMs = options?.timeoutMs ?? 20_000;
  const chunkLimit = options?.chunkLimit ?? 500;

  const body: Record<string, unknown> = {
    model,
    stream: true,
    stream_options: { include_usage: true },
    messages: messages.map((message) => ({ role: message.role, content: message.content })),
  };

  if (settings && typeof settings === "object") {
    const temperature = getNumberSetting(settings, "temperature");
    if (temperature !== undefined) body.temperature = temperature;

    const maxTokens = getPositiveIntSetting(settings, "maxTokens");
    if (maxTokens !== undefined) {
      const isNewModel = model.startsWith("gpt-5") || model.startsWith("o1") || model.startsWith("o3");
      if (isNewModel) {
        body.max_completion_tokens = maxTokens;
      } else {
        body.max_tokens = maxTokens;
      }
    }
    if (settings.responseFormat === "json_schema" && settings.responseSchema) {
      if (!options?.ignoreResponseFormat) {
        body.response_format = {
          type: "json_schema",
          json_schema: sanitizeSchemaForOpenAI(settings.responseSchema),
        };
      }
    }
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  let response: Response;
  try {
    response = await fetch(`${config.baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${config.apiKey}`,
        "Content-Type": "application/json",
        ...(options?.extraHeaders ?? {}),
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
  } catch (error) {
    clearTimeout(timer);
    const latencyMs = Date.now() - startTime;
    const errorResponse = { error: { message: "fetch_failed", type: String(error) } };
    return {
      rawResponse: errorResponse,
      adalineOutput: { messages: [] },
      content: "",
      latencyMs,
      error: `OpenAI streaming fetch failed: ${error instanceof Error ? error.message : String(error)}`,
      stream: { chunks: [], aggregateText: "" },
    };
  }

  if (!response.ok || !response.body) {
    clearTimeout(timer);
    const latencyMs = Date.now() - startTime;
    const rawText = await response.text().catch(() => "");
    const errorResponse = { error: { message: rawText || "OpenAI request failed", type: String(response.status) } };
    return {
      rawResponse: errorResponse,
      adalineOutput: { messages: [] },
      content: "",
      latencyMs,
      error: rawText || `OpenAI request failed: ${response.status}`,
      stream: { chunks: [], aggregateText: "" },
    };
  }

  const decoder = new TextDecoder();
  const reader = response.body.getReader();

  const chunks: StreamChunk[] = [];
  let buffer = "";
  let aggregateText = "";
  let usage: TokenUsage | undefined;
  let actualModel = model;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const { events, rest } = parseSseEvents(buffer);
      buffer = rest;

      for (const event of events) {
        const lines = event.split(/\r?\n/);
        for (const line of lines) {
          if (!line.startsWith("data:")) continue;
          const data = line.replace(/^data:\s?/, "").trim();
          if (!data) continue;
          if (data === "[DONE]") {
            break;
          }
          let parsed: any;
          try {
            parsed = JSON.parse(data);
          } catch {
            continue;
          }
          if (typeof parsed?.model === "string") {
            // Normalize model name: OpenAI may return model names with date suffixes (e.g., gpt-5.2-2025-12-11)
            // but we should use the base model name that was actually requested (e.g., gpt-5.2)
            const responseModel = parsed.model;
            const normalizedResponseModel = normalizeOpenAIModelName(responseModel);
            // Use the requested model (which is already normalized) if the response model normalizes to it
            actualModel = normalizedResponseModel === model ? model : normalizedResponseModel;
          }
          const delta = parsed?.choices?.[0]?.delta?.content;
          if (typeof delta === "string" && delta.length > 0) {
            const tMs = Date.now() - startTime;
            aggregateText += delta;
            if (chunks.length < chunkLimit) {
              chunks.push({ tMs, delta });
            }
          }
          const maybeUsage = parsed?.usage;
          if (maybeUsage && typeof maybeUsage === "object") {
            if (
              typeof maybeUsage.prompt_tokens === "number" &&
              typeof maybeUsage.completion_tokens === "number" &&
              typeof maybeUsage.total_tokens === "number"
            ) {
              usage = {
                promptTokens: maybeUsage.prompt_tokens,
                completionTokens: maybeUsage.completion_tokens,
                totalTokens: maybeUsage.total_tokens,
              };
            }
          }
        }
      }
    }
  } finally {
    clearTimeout(timer);
    try {
      await reader.cancel();
    } catch {
      // ignore
    }
  }

  const latencyMs = Date.now() - startTime;
  // Let Adaline calculate cost automatically - don't calculate it here
  const adalineOutput = toAdalineNativeOutputFromText("assistant", aggregateText, usage);

  const rawResponse: OpenAIResponse = {
    model: actualModel,
    choices: [{ index: 0, message: { role: "assistant", content: aggregateText } }],
    usage: usage
      ? {
          prompt_tokens: usage.promptTokens,
          completion_tokens: usage.completionTokens,
          total_tokens: usage.totalTokens,
        }
      : undefined,
  };

  return {
    rawResponse,
    requestBody: body,
    adalineOutput,
    content: aggregateText,
    tokenUsage: usage,
    model: actualModel,
    latencyMs,
    stream: { chunks, aggregateText },
  };
};

export type DeploymentPromptResult = {
  renderedMessages: RenderedMessage[];
  rawResponse: OpenAIResponse;
  requestBody?: Record<string, unknown>;
  adalineOutput: AdalineNativeOutput;
  content: string;
  tokenUsage?: TokenUsage;
  model?: string;
  latencyMs: number;
  error?: string;
  stream?: { chunks: StreamChunk[]; aggregateText: string };
};

export const runDeploymentPrompt = async (
  deployment: Deployment,
  variables: Record<string, string>,
  openAIConfig: OpenAIConfig,
  options?: {
    stream?: boolean;
    streamChunkLimit?: number;
    timeoutMs?: number;
    ignoreResponseFormat?: boolean;
    extraHeaders?: Record<string, string>;
  }
): Promise<DeploymentPromptResult> => {
  const prompt = deployment.prompt as {
    config?: { providerName?: string; model?: string; settings?: Record<string, unknown> };
  };

  const providerName = prompt.config?.providerName ?? "openai";
  if (providerName !== "openai") {
    throw new Error(`Unsupported provider: ${providerName}`);
  }

  // Normalize the model name from deployment config to remove any date suffixes
  // This ensures we use the base model name (e.g., "gpt-5.2" instead of "gpt-5.2-2025-12-11")
  // which matches what's registered in Adaline's pricing and model registry
  const configModel = prompt.config?.model ?? "gpt-4o-mini";
  const model = normalizeOpenAIModelName(configModel);
  
  const renderedMessages = renderPromptMessages(deployment, variables);
  const result = options?.stream
    ? await callOpenAIChatStream(openAIConfig, model, renderedMessages, prompt.config?.settings, {
        chunkLimit: options?.streamChunkLimit,
        timeoutMs: options?.timeoutMs,
        ignoreResponseFormat: options?.ignoreResponseFormat,
        extraHeaders: options?.extraHeaders,
      })
    : await callOpenAIChat(openAIConfig, model, renderedMessages, prompt.config?.settings, {
        ignoreResponseFormat: options?.ignoreResponseFormat,
        extraHeaders: options?.extraHeaders,
      });

  const stream = options?.stream ? (result as Awaited<ReturnType<typeof callOpenAIChatStream>>).stream : undefined;

  return {
    renderedMessages,
    rawResponse: result.rawResponse,
    requestBody: result.requestBody,
    adalineOutput: result.adalineOutput,
    content: result.content,
    tokenUsage: result.tokenUsage,
    model: result.model,
    latencyMs: result.latencyMs,
    error: result.error,
    stream,
  };
};
