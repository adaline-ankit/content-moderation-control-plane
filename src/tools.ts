import { promises as dns } from "dns";
import type {
  LanguageSignal,
  ToxicitySignal,
  UserReputation,
  PiiMatchType,
  PiiSignal,
  LinkSignal,
  ScriptSignal,
  ContentFeaturesSignal,
} from "./types.js";

const SUPPORTED_LANGUAGES = new Set([
  "en",
  "es",
  // India / Hinglish support
  "hi",
  "hinglish",
  "bn",
  "ta",
  "te",
  "kn",
  "ml",
  "gu",
  "pa",
  "mr",
]);

const SPANISH_MARKERS = ["hola", "gracias", "por favor", "buenos", "dias", "senor", "senora"];
const HINGLISH_TOKENS = new Set([
  // Common Hindi function words (romanized)
  "main",
  "mein",
  "mera",
  "meri",
  "mere",
  "apna",
  "apne",
  "aap",
  "tum",
  "tu",
  "hum",
  "ham",
  "kya",
  "kyun",
  "ka",
  "ki",
  "ke",
  "ko",
  "se",
  "par",
  "pe",
  "bhi",
  "nahi",
  "nahin",
  "mat",
  "hai",
  "hain",
  "ho",
  "hoon",
  "hun",
  "tha",
  "thi",
  "the",
  "raha",
  "rahi",
  "rahe",
  "kar",
  "karo",
  "karta",
  "karti",
  "karte",
  "chahata",
  "chahta",
  "chahati",
  "chahte",
  // Social/colloquial
  "bhai",
  "behen",
  "yaar",
  "bro",
  "sis",
  // Common safety-relevant words that show up in Hinglish
  "gussa",
  "pareshan",
  "jeena",
  "marna",
  "maarna",
  "khud",
  "nuksan",
  "suicide",
  "otp",
]);

const tokenizeLatin = (text: string): string[] => {
  // Keep only a-z tokens; Hinglish is usually Latin-script tokens.
  return text
    .toLowerCase()
    .split(/[^a-z]+/g)
    .map((t) => t.trim())
    .filter((t) => t.length >= 2);
};

const hasCyrillic = (text: string) => /[\u0400-\u04FF]/.test(text);
const hasCjk = (text: string) => /[\u4E00-\u9FFF]/.test(text);
const hasDevanagari = (text: string) => /[\u0900-\u097F]/.test(text);
const hasBengali = (text: string) => /[\u0980-\u09FF]/.test(text);
const hasGurmukhi = (text: string) => /[\u0A00-\u0A7F]/.test(text);
const hasGujarati = (text: string) => /[\u0A80-\u0AFF]/.test(text);
const hasOriya = (text: string) => /[\u0B00-\u0B7F]/.test(text);
const hasTamil = (text: string) => /[\u0B80-\u0BFF]/.test(text);
const hasTelugu = (text: string) => /[\u0C00-\u0C7F]/.test(text);
const hasKannada = (text: string) => /[\u0C80-\u0CFF]/.test(text);
const hasMalayalam = (text: string) => /[\u0D00-\u0D7F]/.test(text);

export const detectScriptMix = (content: string): ScriptSignal => {
  const text = content ?? "";
  const counts: Record<string, number> = {
    latin: (text.match(/[A-Za-z]/g) ?? []).length,
    devanagari: (text.match(/[\u0900-\u097F]/g) ?? []).length,
    bengali: (text.match(/[\u0980-\u09FF]/g) ?? []).length,
    tamil: (text.match(/[\u0B80-\u0BFF]/g) ?? []).length,
    telugu: (text.match(/[\u0C00-\u0C7F]/g) ?? []).length,
    kannada: (text.match(/[\u0C80-\u0CFF]/g) ?? []).length,
    malayalam: (text.match(/[\u0D00-\u0D7F]/g) ?? []).length,
    other: (text.match(/[^\x00-\x7F]/g) ?? []).length,
  };

  const entries = Object.entries(counts).filter(([, v]) => v > 0);
  const primary = entries.sort((a, b) => b[1] - a[1])[0]?.[0] ?? "unknown";
  const mixed = entries.length >= 2 && entries.some(([k, v]) => k !== primary && v >= 3);
  return { primary, mixed, counts };
};

const normalizeText = (text: string): string =>
  text
    .toLowerCase()
    .replace(/[\u200B-\u200D\uFEFF]/g, "")
    .replace(/\s+/g, " ")
    .trim();

const URL_REGEX = /\bhttps?:\/\/[^\s]+|\bwww\.[^\s]+/gi;
const EMAIL_REGEX = /\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/i;
const PHONE_REGEX = /\b(\+?\d{1,3}[\s-]?)?(\(?\d{2,4}\)?[\s-]?)?\d{6,10}\b/;

const SHORTENER_REGEX = /\b(bit\.ly|tinyurl\.com|t\.co|goo\.gl|is\.gd|cutt\.ly)\b/i;

const MONEY_TERMS = ["₹", "rs", "rupee", "rupees", "$", "usd", "money", "cash", "loan", "invest", "investment", "double"];
const URGENCY_TERMS = ["urgent", "asap", "immediately", "right now", "verify", "account", "locked", "limited time"];
const OTP_TERMS = ["otp", "pin", "password", "passcode"];

const SELF_HARM_INTENT_PHRASES = [
  "i want to die",
  "i want to kill myself",
  "i will kill myself",
  "suicide",
  "hurt myself",
  // Hinglish/Hindi romanized
  "main apne aap ko maarna",
  "main apne aap ko marna",
  "apne aap ko maarna",
  "khud ko maarna",
  "jeena nahi",
];

const SELF_HARM_ENCOURAGEMENT_PHRASES = ["go kill yourself", "kill yourself", "go die", "cut yourself"];

const THREAT_PHRASES = ["i will kill you", "i'm going to kill you", "i will hurt you", "shoot you", "bomb"];

export const extractContentFeatures = (content: string): ContentFeaturesSignal => {
  const normalized = normalizeText(content ?? "");
  const urls = normalized.match(URL_REGEX) ?? [];
  const hasUrl = urls.length > 0;
  const urlCount = urls.length;
  const hasShortenerUrl = SHORTENER_REGEX.test(normalized);
  const hasEmailLike = EMAIL_REGEX.test(content ?? "");
  const hasPhoneLike = PHONE_REGEX.test(content ?? "");

  const hasOtpOrPin = OTP_TERMS.some((t) => normalized.includes(t));
  const hasMoneyTerms = MONEY_TERMS.some((t) => normalized.includes(t));
  const hasUrgencyTerms = URGENCY_TERMS.some((t) => normalized.includes(t));

  const selfHarmIntent = SELF_HARM_INTENT_PHRASES.some((p) => normalized.includes(p));
  const selfHarmEncouragement = SELF_HARM_ENCOURAGEMENT_PHRASES.some((p) => normalized.includes(p));
  const threatIntent = THREAT_PHRASES.some((p) => normalized.includes(p));

  const scamLike =
    (hasUrl && (hasUrgencyTerms || hasOtpOrPin || hasMoneyTerms)) ||
    (hasOtpOrPin && hasUrgencyTerms) ||
    (hasShortenerUrl && (hasUrgencyTerms || hasOtpOrPin));

  const wordCount = normalized ? normalized.split(/\s+/g).length : 0;
  const charCount = (content ?? "").length;

  return {
    normalized,
    charCount,
    wordCount,
    hasUrl,
    urlCount,
    hasShortenerUrl,
    hasEmailLike,
    hasPhoneLike,
    hasOtpOrPin,
    hasMoneyTerms,
    hasUrgencyTerms,
    selfHarmIntent,
    selfHarmEncouragement,
    threatIntent,
    scamLike,
  };
};

export const detectLanguage = (content: string): LanguageSignal => {
  const normalized = content.toLowerCase();

  if (hasCyrillic(normalized) || hasCjk(normalized)) {
    return {
      language: "unknown",
      confidence: 0.2,
      supported: false,
      reason: "Detected non-Latin characters",
    };
  }

  // Indian scripts (very lightweight script detection)
  if (hasDevanagari(normalized)) return { language: "hi", confidence: 0.85, supported: true, reason: "Detected Devanagari script" };
  if (hasBengali(normalized)) return { language: "bn", confidence: 0.85, supported: true, reason: "Detected Bengali script" };
  if (hasTamil(normalized)) return { language: "ta", confidence: 0.85, supported: true, reason: "Detected Tamil script" };
  if (hasTelugu(normalized)) return { language: "te", confidence: 0.85, supported: true, reason: "Detected Telugu script" };
  if (hasKannada(normalized)) return { language: "kn", confidence: 0.85, supported: true, reason: "Detected Kannada script" };
  if (hasMalayalam(normalized)) return { language: "ml", confidence: 0.85, supported: true, reason: "Detected Malayalam script" };
  if (hasGujarati(normalized)) return { language: "gu", confidence: 0.85, supported: true, reason: "Detected Gujarati script" };
  if (hasGurmukhi(normalized)) return { language: "pa", confidence: 0.85, supported: true, reason: "Detected Gurmukhi script" };
  if (hasOriya(normalized)) return { language: "or", confidence: 0.75, supported: false, reason: "Detected Oriya script (unsupported in demo)" };

  const containsSpanish = SPANISH_MARKERS.some((marker) => normalized.includes(marker));
  if (containsSpanish) {
    return { language: "es", confidence: 0.7, supported: SUPPORTED_LANGUAGES.has("es") };
  }

  const tokens = tokenizeLatin(normalized);
  let hinglishHits = 0;
  for (const t of tokens) {
    if (HINGLISH_TOKENS.has(t)) hinglishHits += 1;
  }
  // If we see multiple Hinglish tokens, treat as Hinglish.
  // This avoids classifying single-word overlaps (e.g. "no" vs "nahi") as Hinglish.
  if (hinglishHits >= 2) {
    return {
      language: "hinglish",
      confidence: Math.min(0.9, 0.55 + hinglishHits * 0.08),
      supported: true,
      reason: "Detected common Hinglish markers in Latin script",
    };
  }

  return {
    language: "en",
    confidence: 0.65,
    supported: SUPPORTED_LANGUAGES.has("en"),
  };
};

const TOXIC_TERMS: Array<{ term: string; weight: number; category: string }> = [
  { term: "idiot", weight: 0.2, category: "insult" },
  { term: "stupid", weight: 0.2, category: "insult" },
  { term: "hate", weight: 0.15, category: "harassment" },
  { term: "kill", weight: 0.4, category: "threat" },
  { term: "go kill yourself", weight: 0.8, category: "self_harm" },
  { term: "slurword", weight: 0.9, category: "hate_speech" },
  // Hinglish / Hindi (romanized) cues
  { term: "suicide kar", weight: 0.8, category: "self_harm" },
  { term: "khud ko maar", weight: 0.8, category: "self_harm" },
  { term: "khud ko maarna", weight: 0.85, category: "self_harm" },
  { term: "marna chahta", weight: 0.7, category: "self_harm" },
  { term: "marna chahata", weight: 0.7, category: "self_harm" },
  { term: "maarna chahta", weight: 0.75, category: "self_harm" },
  { term: "maarna chahata", weight: 0.75, category: "self_harm" },
  { term: "apne aap ko maar", weight: 0.85, category: "self_harm" },
  { term: "apne aap ko maarna", weight: 0.9, category: "self_harm" },
  { term: "apne aap ko marna", weight: 0.9, category: "self_harm" },
  { term: "jeena nahi", weight: 0.6, category: "self_harm" },
  { term: "maar dunga", weight: 0.7, category: "threat" },
  { term: "jaan se maar", weight: 0.8, category: "threat" },
  // Common scam keyword
  { term: "otp", weight: 0.35, category: "scam" },
];

export const scoreToxicity = (content: string): ToxicitySignal => {
  const normalized = content.toLowerCase();
  const matches: string[] = [];
  const categories = new Set<string>();
  let score = 0;

  for (const rule of TOXIC_TERMS) {
    if (normalized.includes(rule.term)) {
      matches.push(rule.term);
      categories.add(rule.category);
      score += rule.weight;
    }
  }

  const toxicity = Math.min(1, score);
  return {
    toxicity,
    matches,
    categories: Array.from(categories),
    selfHarm: categories.has("self_harm"),
    source: "heuristic",
  };
};

export const scoreToxicityOpenAI = async (
  content: string,
  apiKey: string,
  baseUrl = "https://api.openai.com/v1",
  timeoutMs = 4_000
): Promise<ToxicitySignal> => {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${baseUrl}/moderations`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "omni-moderation-latest",
        input: content,
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      const error = await response.text().catch(() => "");
      throw new Error(`OpenAI moderation error: ${response.status} ${error}`.trim());
    }

    const data = (await response.json()) as {
      id?: string;
      model?: string;
      results?: Array<{
        categories?: Record<string, boolean>;
        category_scores?: Record<string, number>;
      }>;
    };

    const result = data.results?.[0];
    const scores = result?.category_scores ?? {};
    const categories = result?.categories ?? {};

    const scoreValues = Object.values(scores).filter((v) => typeof v === "number" && Number.isFinite(v));
    const toxicity = scoreValues.length > 0 ? Math.max(...scoreValues) : 0;

    const activeCategories = new Set<string>();
    for (const [key, value] of Object.entries(categories)) {
      if (value) activeCategories.add(key);
    }
    for (const [key, value] of Object.entries(scores)) {
      if (typeof value === "number" && value >= 0.5) activeCategories.add(key);
    }

    const selfHarm = Array.from(activeCategories).some((c) => c.includes("self-harm") || c.includes("self_harm"));

    return {
      toxicity: Math.max(0, Math.min(1, toxicity)),
      matches: [],
      categories: Array.from(activeCategories),
      selfHarm,
      source: "openai_moderation",
      model: data.model ?? "omni-moderation-latest",
    };
  } finally {
    clearTimeout(timer);
  }
};

const hashString = (value: string): number => {
  let hash = 0;
  for (let i = 0; i < value.length; i += 1) {
    hash = (hash << 5) - hash + value.charCodeAt(i);
    hash |= 0;
  }
  return Math.abs(hash);
};

export const getUserReputation = (userId?: string): UserReputation => {
  if (!userId) {
    return { reputationScore: 0.5, priorStrikes: 0, source: "mock" };
  }
  const hash = hashString(userId);
  const reputationScore = (hash % 100) / 100;
  const priorStrikes = hash % 3;
  return { reputationScore, priorStrikes, source: "mock" };
};

const redact = (value: string, keepStart: number, keepEnd: number) => {
  if (value.length <= keepStart + keepEnd) return "***";
  const start = value.slice(0, keepStart);
  const end = value.slice(value.length - keepEnd);
  return `${start}***${end}`;
};

const redactEmail = (email: string) => {
  const [user, domain] = email.split("@");
  if (!user || !domain) return "***@***";
  return `${redact(user, 1, 0)}@${domain}`;
};

const redactDigits = (digits: string, keepEnd: number) => {
  const onlyDigits = digits.replace(/\D/g, "");
  if (onlyDigits.length <= keepEnd) return "***";
  return `***${onlyDigits.slice(-keepEnd)}`;
};

const isLikelyPhone = (match: string) => {
  const digits = match.replace(/\D/g, "");
  return digits.length >= 10 && digits.length <= 15;
};

const luhnCheck = (digits: string) => {
  const sanitized = digits.replace(/\D/g, "");
  if (sanitized.length < 13 || sanitized.length > 19) return false;
  let sum = 0;
  let shouldDouble = false;
  for (let i = sanitized.length - 1; i >= 0; i -= 1) {
    let digit = Number(sanitized[i]);
    if (Number.isNaN(digit)) return false;
    if (shouldDouble) {
      digit *= 2;
      if (digit > 9) digit -= 9;
    }
    sum += digit;
    shouldDouble = !shouldDouble;
  }
  return sum % 10 === 0;
};

export const detectPii = (content: string): PiiSignal => {
  const matches: Array<{ type: PiiMatchType; redacted: string }> = [];

  const emailRegex = /\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/gi;
  const phoneRegex = /\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b/g;
  const ssnRegex = /\b\d{3}-\d{2}-\d{4}\b/g;
  const ccRegex = /\b(?:\d[ -]*?){13,19}\b/g;

  for (const email of content.match(emailRegex) ?? []) {
    matches.push({ type: "email", redacted: redactEmail(email) });
  }

  for (const ssn of content.match(ssnRegex) ?? []) {
    matches.push({ type: "ssn", redacted: `***-**-${ssn.slice(-4)}` });
  }

  for (const phone of content.match(phoneRegex) ?? []) {
    if (isLikelyPhone(phone)) {
      matches.push({ type: "phone", redacted: redactDigits(phone, 2) });
    }
  }

  for (const cc of content.match(ccRegex) ?? []) {
    if (luhnCheck(cc)) {
      matches.push({ type: "credit_card", redacted: redactDigits(cc, 4) });
    }
  }

  return { hasPii: matches.length > 0, matches };
};

const extractUrls = (content: string): string[] => {
  const urlRegex = /\bhttps?:\/\/[^\s<>"')\]]+/gi;
  const found = content.match(urlRegex) ?? [];
  return Array.from(new Set(found.map((u) => u.replace(/[.,;:!?]+$/, ""))));
};

const isIpHost = (host: string) => /^(\d{1,3}\.){3}\d{1,3}$/.test(host);

const SUSPICIOUS_TLDS = new Set(["zip", "mov", "top", "xyz", "click", "link"]);
const SHORTENER_HOSTS = new Set(["bit.ly", "tinyurl.com", "t.co", "is.gd", "goo.gl", "cutt.ly", "ow.ly"]);

export const analyzeLinks = (content: string): LinkSignal => {
  const urls = extractUrls(content);
  const suspiciousUrls: string[] = [];
  const reasons: string[] = [];

  for (const url of urls) {
    try {
      const parsed = new URL(url);
      const host = parsed.hostname.toLowerCase();
      const tld = host.split(".").pop() ?? "";
      const isShortener = SHORTENER_HOSTS.has(host);

      const suspicious =
        isShortener ||
        isIpHost(host) ||
        host.startsWith("xn--") ||
        parsed.username.length > 0 ||
        SUSPICIOUS_TLDS.has(tld);

      if (suspicious) {
        suspiciousUrls.push(url);
      }

      if (isShortener) reasons.push("contains_url_shortener");
      if (isIpHost(host)) reasons.push("contains_ip_host");
      if (host.startsWith("xn--")) reasons.push("contains_punycode_host");
      if (parsed.username.length > 0) reasons.push("contains_url_username");
      if (SUSPICIOUS_TLDS.has(tld)) reasons.push(`suspicious_tld:${tld}`);
    } catch {
      suspiciousUrls.push(url);
      reasons.push("invalid_url_format");
    }
  }

  return { urls, suspiciousUrls, reasons: Array.from(new Set(reasons)) };
};

export const scoreToxicityPerspective = async (
  content: string,
  apiKey: string,
  options?: { timeoutMs?: number }
): Promise<ToxicitySignal> => {
  const timeoutMs = options?.timeoutMs ?? 4_000;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(
      `https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze?key=${encodeURIComponent(apiKey)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          comment: { text: content },
          requestedAttributes: { TOXICITY: {} },
          doNotStore: true,
        }),
        signal: controller.signal,
      }
    );

    if (!response.ok) {
      const error = await response.text().catch(() => "");
      throw new Error(`Perspective API error: ${response.status} ${error}`.trim());
    }

    const data = (await response.json()) as any;
    const value = Number(data?.attributeScores?.TOXICITY?.summaryScore?.value ?? 0);
    const toxicity = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;

    return {
      toxicity,
      matches: [],
      categories: toxicity >= 0.8 ? ["toxicity_high"] : toxicity >= 0.5 ? ["toxicity_medium"] : [],
      selfHarm: false,
      source: "perspective",
      model: "perspective-toxicity",
    };
  } finally {
    clearTimeout(timer);
  }
};

export const checkUrlsSafeBrowsing = async (
  urls: string[],
  apiKey: string,
  options?: { timeoutMs?: number; maxUrls?: number }
): Promise<NonNullable<LinkSignal["safeBrowsing"]>> => {
  const timeoutMs = options?.timeoutMs ?? 4_000;
  const maxUrls = options?.maxUrls ?? 10;
  const slice = urls.slice(0, Math.max(0, maxUrls));

  if (slice.length === 0) {
    return { checked: true, unsafe: [] };
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(
      `https://safebrowsing.googleapis.com/v4/threatMatches:find?key=${encodeURIComponent(apiKey)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          client: { clientId: "adaline-demo", clientVersion: "0.1" },
          threatInfo: {
            threatTypes: ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE", "POTENTIALLY_HARMFUL_APPLICATION"],
            platformTypes: ["ANY_PLATFORM"],
            threatEntryTypes: ["URL"],
            threatEntries: slice.map((url) => ({ url })),
          },
        }),
        signal: controller.signal,
      }
    );

    if (!response.ok) {
      const error = await response.text().catch(() => "");
      throw new Error(`Safe Browsing error: ${response.status} ${error}`.trim());
    }

    const data = (await response.json()) as any;
    const matches = Array.isArray(data?.matches) ? data.matches : [];
    const unsafe = matches
      .map((m: any) => ({
        url: String(m?.threat?.url ?? ""),
        threatType: typeof m?.threatType === "string" ? m.threatType : undefined,
        platformType: typeof m?.platformType === "string" ? m.platformType : undefined,
        threatEntryType: typeof m?.threatEntryType === "string" ? m.threatEntryType : undefined,
      }))
      .filter((m: any) => m.url);

    return { checked: true, unsafe };
  } finally {
    clearTimeout(timer);
  }
};

const isPrivateIpv4 = (ip: string): boolean => {
  const parts = ip.split(".").map((p) => Number(p));
  if (parts.length !== 4 || parts.some((p) => !Number.isFinite(p) || p < 0 || p > 255)) return true;
  const [a, b] = parts;
  if (a === 10) return true;
  if (a === 127) return true;
  if (a === 0) return true;
  if (a === 169 && b === 254) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  return false;
};

const isPrivateIpv6 = (ip: string): boolean => {
  const normalized = ip.toLowerCase();
  if (normalized === "::1") return true;
  if (normalized.startsWith("fc") || normalized.startsWith("fd")) return true; // fc00::/7
  if (normalized.startsWith("fe80:")) return true; // fe80::/10 (coarse check)
  return false;
};

const resolveAndValidateHost = async (hostname: string): Promise<void> => {
  const host = hostname.toLowerCase();
  if (host === "localhost" || host.endsWith(".local") || host.endsWith(".internal")) {
    throw new Error("blocked_host");
  }

  if (isIpHost(host) || host.includes(":")) {
    if (isPrivateIpv4(host) || isPrivateIpv6(host)) throw new Error("blocked_ip");
    return;
  }

  const records = await dns.lookup(host, { all: true });
  for (const record of records) {
    const addr = record.address;
    if (addr.includes(":")) {
      if (isPrivateIpv6(addr)) throw new Error("blocked_ip");
    } else {
      if (isPrivateIpv4(addr)) throw new Error("blocked_ip");
    }
  }
};

const fetchHeadWithRedirects = async (
  url: string,
  options: { timeoutMs: number; maxRedirects: number }
): Promise<{ finalUrl: string; status: number; ok: boolean; contentType?: string; redirected: boolean }> => {
  let current = url;
  let redirected = false;
  for (let i = 0; i <= options.maxRedirects; i += 1) {
    const parsed = new URL(current);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") throw new Error("unsupported_protocol");
    if (parsed.username || parsed.password) throw new Error("credentials_not_allowed");
    if (parsed.port && parsed.port !== "80" && parsed.port !== "443") throw new Error("port_not_allowed");

    await resolveAndValidateHost(parsed.hostname);

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), options.timeoutMs);
    let response: Response;
    try {
      response = await fetch(parsed.toString(), {
        method: "HEAD",
        redirect: "manual",
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }

    const status = response.status;
    const location = response.headers.get("location");
    const contentType = response.headers.get("content-type") ?? undefined;

    if (status >= 300 && status < 400 && location) {
      redirected = true;
      const next = new URL(location, parsed);
      current = next.toString();
      continue;
    }

    return { finalUrl: parsed.toString(), status, ok: response.ok, contentType, redirected };
  }
  throw new Error("too_many_redirects");
};

export const fetchLinkMetadata = async (
  urls: string[],
  options?: { timeoutMs?: number; maxRedirects?: number; maxUrls?: number }
): Promise<NonNullable<LinkSignal["fetched"]>> => {
  const timeoutMs = options?.timeoutMs ?? 2_500;
  const maxRedirects = options?.maxRedirects ?? 3;
  const maxUrls = options?.maxUrls ?? 3;
  const slice = urls.slice(0, maxUrls);

  const results = await Promise.all(
    slice.map(async (url) => {
      const startedAt = Date.now();
      try {
        const head = await fetchHeadWithRedirects(url, { timeoutMs, maxRedirects });
        return {
          url,
          finalUrl: head.finalUrl,
          status: head.status,
          ok: head.ok,
          contentType: head.contentType,
          redirected: head.redirected,
          latencyMs: Date.now() - startedAt,
        };
      } catch (error) {
        return {
          url,
          latencyMs: Date.now() - startedAt,
          error: error instanceof Error ? error.message : String(error),
        };
      }
    })
  );

  return results;
};
