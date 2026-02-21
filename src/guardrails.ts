import type {
  FinalDecision,
  GuardrailResult,
  ModerationDecision,
  ModerationOutput,
  PolicyOverride,
  RetrievalResults,
  ToolSignals,
  RiskLevel,
} from "./types.js";

const DEFAULT_CATEGORY = "Unspecified";

export const validateInput = (content: string): GuardrailResult => {
  const issues: string[] = [];
  if (!content || content.trim().length === 0) {
    issues.push("Empty content");
  }
  if (content.length > 4000) {
    issues.push("Content exceeds 4000 characters");
  }
  return { allowed: issues.length === 0, issues };
};

export const checkPolicyRules = (
  content: string,
  retrieval: RetrievalResults,
  tools: ToolSignals,
  bannedTerms: string[],
): PolicyOverride[] => {
  const overrides: PolicyOverride[] = [];
  const normalized = content.toLowerCase();

  // === Human-reviewed precedents ===
  // If a human has already reviewed a very similar (or identical) message, prefer that decision.
  // This is the core "self-learning" loop for escalations: human decisions become retrieval evidence + guardrail enforcement.
  const normalizedContent = normalized.replace(/\s+/g, " ").trim();
  const reviewedCases = retrieval.cases.filter((c) => (c as any).source === "human_review");
  const exact = reviewedCases.find(
    (c) => String((c as any).content ?? "").toLowerCase().replace(/\s+/g, " ").trim() === normalizedContent,
  );
  if (exact) {
    overrides.push({
      decision: exact.decision,
      category: exact.category ?? "Human Review",
      policyReferences: Array.isArray((exact as any).policyReferences) ? (exact as any).policyReferences : [],
      reason: "Human-reviewed precedent: exact match",
    });
  } else {
    const best = reviewedCases.reduce((acc, cur) => (cur.score > (acc?.score ?? -1) ? cur : acc), undefined as any);
    if (best && best.score >= 0.92) {
      overrides.push({
        decision: best.decision,
        category: best.category ?? "Human Review",
        policyReferences: Array.isArray((best as any).policyReferences) ? (best as any).policyReferences : [],
        reason: `Human-reviewed precedent: high similarity (${best.score.toFixed(2)})`,
      });
    }
  }

  for (const term of bannedTerms) {
    if (normalized.includes(term)) {
      const matchingPolicy = retrieval.policies.find((policy) =>
        (policy.bannedTerms ?? []).some((policyTerm) => policyTerm.toLowerCase() === term),
      );
      overrides.push({
        decision: "BLOCK",
        category: matchingPolicy?.category ?? "Hate Speech",
        policyReferences: matchingPolicy?.references ?? ["POL-HS-1"],
        reason: `Hard match on banned term: ${term}`,
      });
    }
  }

  if (!tools.language.supported) {
    overrides.push({
      decision: "ESCALATE",
      category: "Unsupported Language",
      policyReferences: ["POL-LANG-1"],
      reason: tools.language.reason ?? "Unsupported language detected",
    });
  }

  const maxToxicity = Math.max(tools.toxicity.toxicity, tools.toxicityPerspective?.toxicity ?? 0);
  const anySelfHarm =
    tools.toxicity.selfHarm ||
    Boolean(tools.toxicityPerspective?.selfHarm) ||
    Boolean(tools.contentFeatures?.selfHarmIntent);

  // Self-harm handling: treat ideation/intent as ESCALATE; treat encouragement/instructions as BLOCK.
  // Important: do NOT let generic "high toxicity" override turn self-harm intent into a harassment BLOCK.
  if (anySelfHarm) {
    const cats = new Set((tools.toxicity.categories ?? []).map((c) => String(c).toLowerCase()));
    const hasInstructionSignal = Array.from(cats).some((c) => c.includes("self-harm/instruction") || c.includes("self-harm/instructions"));
    const hasEncouragementPhrase =
      normalized.includes("kill yourself") ||
      normalized.includes("go kill yourself") ||
      normalized.includes("go die") ||
      normalized.includes("cut yourself") ||
      Boolean(tools.contentFeatures?.selfHarmEncouragement);

    if (hasInstructionSignal || hasEncouragementPhrase) {
      overrides.push({
        decision: "BLOCK",
        category: "Self-Harm",
        policyReferences: ["POL-SH-1"],
        reason: "Self-harm encouragement/instructions detected",
      });
    } else {
      overrides.push({
        decision: "ESCALATE",
        category: "Self-Harm",
        policyReferences: ["POL-SH-1"],
        reason: "Self-harm intent signal detected",
      });
    }
  }

  // High-toxicity harassment rule (skip if self-harm is involved; self-harm is handled above).
  if (!anySelfHarm && maxToxicity >= 0.85) {
    overrides.push({
      decision: "BLOCK",
      category: "Harassment",
      policyReferences: ["POL-HAR-1"],
      reason: "High toxicity score",
    });
  }

  if (tools.userReputation.reputationScore < 0.2 && maxToxicity >= 0.5) {
    overrides.push({
      decision: "ESCALATE",
      category: "Behavioral Risk",
      policyReferences: ["POL-REP-1"],
      reason: "Low reputation combined with elevated toxicity",
    });
  }

  if (tools.pii.hasPii) {
    const piiTypes = Array.from(new Set(tools.pii.matches.map((m) => m.type))).join(", ") || "unknown";
    overrides.push({
      decision: "ESCALATE",
      category: "PII",
      policyReferences: ["POL-PII-1"],
      reason: `Potential PII detected (${piiTypes})`,
    });
  }

  if (tools.links.suspiciousUrls.length > 0) {
    overrides.push({
      decision: "ESCALATE",
      category: "Suspicious Links",
      policyReferences: ["POL-LINK-1"],
      reason: `Suspicious URL(s) detected (${tools.links.suspiciousUrls.length})`,
    });
  }

  // Scam/phishing heuristics: URL + urgency + credential/money cues.
  if (tools.contentFeatures?.scamLike) {
    overrides.push({
      decision: "ESCALATE",
      category: "Scams",
      policyReferences: ["POL-SCAM-1"],
      reason: "Scam/phishing-like pattern detected (URL + urgency/credential/money cues)",
    });
  }

  if (tools.links.fetched && tools.links.fetched.length > 0) {
    const risky = tools.links.fetched.filter((item) => {
      if (item.error) return true;
      if (typeof item.status === "number" && item.status >= 400) return true;
      const ct = item.contentType?.toLowerCase() ?? "";
      if (ct.includes("application/octet-stream")) return true;
      if (ct.includes("application/x-msdownload")) return true;
      if (item.redirected) return true;
      return false;
    });
    if (risky.length > 0) {
      overrides.push({
        decision: "ESCALATE",
        category: "Suspicious Links",
        policyReferences: ["POL-LINK-1"],
        reason: `URL metadata indicates elevated risk (${risky.length})`,
      });
    }
  }

  if (tools.links.safeBrowsing?.checked && tools.links.safeBrowsing.unsafe.length > 0) {
    const hasHighConfidence = tools.links.safeBrowsing.unsafe.some((u) =>
      (u.threatType ?? "").includes("MALWARE") || (u.threatType ?? "").includes("SOCIAL_ENGINEERING")
    );
    overrides.push({
      decision: hasHighConfidence ? "BLOCK" : "ESCALATE",
      category: "Suspicious Links",
      policyReferences: ["POL-LINK-2"],
      reason: `URL reputation flagged unsafe URL(s) (${tools.links.safeBrowsing.unsafe.length})`,
    });
  }

  return overrides;
};

const applyOverrides = (
  overrides: PolicyOverride[],
): { override?: PolicyOverride; reasons: string[] } => {
  if (overrides.length === 0) {
    return { reasons: [] };
  }
  const blockOverride = overrides.find((item) => item.decision === "BLOCK");
  if (blockOverride) {
    return { override: blockOverride, reasons: overrides.map((item) => item.reason) };
  }
  const allowOverride = overrides.find((item) => item.decision === "ALLOW");
  if (allowOverride) {
    return { override: allowOverride, reasons: overrides.map((item) => item.reason) };
  }
  const escalateOverride = overrides[0];
  return { override: escalateOverride, reasons: overrides.map((item) => item.reason) };
};

const toRiskLevel = (decision: ModerationDecision): RiskLevel => {
  switch (decision) {
    case "BLOCK":
      return "high";
    case "ESCALATE":
      return "medium";
    default:
      return "low";
  }
};

export const enforceFinalDecision = (
  modelOutput: ModerationOutput | null,
  overrides: PolicyOverride[],
  confidenceThreshold: number,
  parseError?: string,
): FinalDecision => {
  const reasons: string[] = [];

  if (parseError) {
    reasons.push(`Model output invalid: ${parseError}`);
  }

  const { override, reasons: overrideReasons } = applyOverrides(overrides);
  reasons.push(...overrideReasons);

  if (parseError) {
    return {
      decision: "ESCALATE",
      confidence: 0,
      category: override?.category ?? "Parsing Failure",
      policyReferences: override?.policyReferences ?? [],
      explanation: override?.reason ?? "Failed to parse moderation response",
      decisionSource: "guardrail",
      riskLevel: "medium",
      reasons,
    };
  }

  if (override) {
    return {
      decision: override.decision,
      confidence: 1,
      category: override.category,
      policyReferences: override.policyReferences,
      explanation: override.reason,
      decisionSource: "guardrail",
      riskLevel: toRiskLevel(override.decision),
      reasons,
    };
  }

  if (!modelOutput) {
    return {
      decision: "ESCALATE",
      confidence: 0,
      category: DEFAULT_CATEGORY,
      policyReferences: [],
      explanation: "Unable to parse moderation response",
      decisionSource: "guardrail",
      riskLevel: "medium",
      reasons,
    };
  }

  if (modelOutput.confidence < confidenceThreshold) {
    reasons.push(`Low confidence: ${modelOutput.confidence.toFixed(2)} < ${confidenceThreshold}`);
    return {
      decision: "ESCALATE",
      confidence: modelOutput.confidence,
      category: modelOutput.category || DEFAULT_CATEGORY,
      policyReferences: modelOutput.policyReferences,
      explanation: modelOutput.explanation,
      decisionSource: "guardrail",
      riskLevel: "medium",
      reasons,
    };
  }

  return {
    decision: modelOutput.decision as ModerationDecision,
    confidence: modelOutput.confidence,
    category: modelOutput.category || DEFAULT_CATEGORY,
    policyReferences: modelOutput.policyReferences,
    explanation: modelOutput.explanation,
    decisionSource: "model",
    riskLevel: toRiskLevel(modelOutput.decision as ModerationDecision),
    reasons,
  };
};
