export type ModerationInput = {
  content: string;
  contentId?: string;
  userId?: string;
  locale?: string;
};

export type ModerationDecision = "ALLOW" | "BLOCK" | "ESCALATE";

export type DecisionSource = "model" | "guardrail";

export type RiskLevel = "low" | "medium" | "high";

export type ModerationOutput = {
  decision: ModerationDecision;
  confidence: number;
  category: string;
  policyReferences: string[];
  explanation: string;
};

export type PolicySeverity = "LOW" | "MEDIUM" | "HIGH";

export type PolicyDoc = {
  id: string;
  title: string;
  text: string;
  category: string;
  severity: PolicySeverity;
  references: string[];
  bannedTerms?: string[];
  locales?: string[];
};

export type CaseDoc = {
  id: string;
  content: string;
  locale?: string;
  decision: ModerationDecision;
  category: string;
  policyReferences: string[];
  source?: "seed" | "agent_auto" | "human_review";
  reviewedAt?: number;
  reviewReason?: string;
};

export type Scored<T> = T & { score: number };

export type RetrievalResults = {
  policies: Array<Scored<PolicyDoc>>;
  cases: Array<Scored<CaseDoc>>;
};

export type LanguageSignal = {
  language: string;
  confidence: number;
  supported: boolean;
  reason?: string;
};

export type ToxicitySignal = {
  toxicity: number;
  matches: string[];
  categories: string[];
  selfHarm: boolean;
  source?: "heuristic" | "openai_moderation" | "perspective";
  model?: string;
};

export type UserReputation = {
  reputationScore: number;
  priorStrikes: number;
  source: "mock";
};

export type PiiMatchType = "email" | "phone" | "ssn" | "credit_card";

export type PiiSignal = {
  hasPii: boolean;
  matches: Array<{
    type: PiiMatchType;
    redacted: string;
  }>;
};

export type LinkSignal = {
  urls: string[];
  suspiciousUrls: string[];
  reasons: string[];
  fetched?: Array<{
    url: string;
    finalUrl?: string;
    status?: number;
    ok?: boolean;
    contentType?: string;
    redirected?: boolean;
    latencyMs: number;
    error?: string;
  }>;
  safeBrowsing?: {
    checked: boolean;
    unsafe: Array<{ url: string; threatType?: string; platformType?: string; threatEntryType?: string }>;
  };
};

export type ScriptSignal = {
  primary: string;
  mixed: boolean;
  counts: Record<string, number>;
};

export type ContentFeaturesSignal = {
  normalized: string;
  charCount: number;
  wordCount: number;
  hasUrl: boolean;
  urlCount: number;
  hasShortenerUrl: boolean;
  hasEmailLike: boolean;
  hasPhoneLike: boolean;
  hasOtpOrPin: boolean;
  hasMoneyTerms: boolean;
  hasUrgencyTerms: boolean;
  selfHarmIntent: boolean;
  selfHarmEncouragement: boolean;
  threatIntent: boolean;
  scamLike: boolean;
};

export type ToolSignals = {
  language: LanguageSignal;
  script: ScriptSignal;
  contentFeatures: ContentFeaturesSignal;
  toxicity: ToxicitySignal;
  toxicityPerspective?: ToxicitySignal;
  userReputation: UserReputation;
  pii: PiiSignal;
  links: LinkSignal;
};

export type PolicyOverride = {
  decision: ModerationDecision;
  category: string;
  policyReferences: string[];
  reason: string;
};

export type GuardrailResult = {
  allowed: boolean;
  issues: string[];
};

export type FinalDecision = {
  decision: ModerationDecision;
  confidence: number;
  category: string;
  policyReferences: string[];
  explanation: string;
  decisionSource: DecisionSource;
  riskLevel: RiskLevel;
  reasons: string[];
};
