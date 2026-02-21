(() => {
  const chatLog = document.getElementById("chatLog");
  const detailsBody = document.getElementById("detailsBody");
  const detailsMeta = document.getElementById("detailsMeta");
  const statsEl = document.getElementById("stats");
  const subtitleEl = document.getElementById("subtitle");

  const userIdEl = document.getElementById("userId");
  const saveCasesEl = document.getElementById("saveCases");
  const clearBtn = document.getElementById("clear");

  const composer = document.getElementById("composer");
  const messageEl = document.getElementById("message");
  const sendBtn = document.getElementById("send");

  const esc = (s) =>
    String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  const fmtPct = (n) => (typeof n === "number" && Number.isFinite(n) ? `${Math.round(n * 100)}%` : "");

  const badgeClass = (decision) => {
    if (decision === "ALLOW") return "badge allow";
    if (decision === "BLOCK") return "badge block";
    return "badge escalate";
  };

  const truncate = (text, max) => {
    const s = String(text ?? "");
    if (s.length <= max) return s;
    return s.slice(0, max) + "…";
  };

  let state = {
    config: null,
    items: [],
    selectedId: null,
  };

  const api = {
    config: async () => {
      const res = await fetch("/api/config");
      if (!res.ok) throw new Error("config_failed");
      return res.json();
    },
    history: async (limit) => {
      const res = await fetch(`/api/history?limit=${limit}`);
      if (!res.ok) throw new Error("history_failed");
      return res.json();
    },
    send: async (payload) => {
      const res = await fetch("/api/message", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data?.error || "message_failed");
      return data;
    },
    clear: async () => {
      const res = await fetch("/api/clear", { method: "POST" });
      if (!res.ok) throw new Error("clear_failed");
      return res.json();
    },
  };

  const scrollToBottom = () => {
    chatLog.scrollTop = chatLog.scrollHeight;
  };

  const findItem = (id) => state.items.find((it) => it.id === id) || null;

  const setSelected = (id) => {
    state.selectedId = id;
    renderChat();
    renderDetails();
  };

  const renderChat = () => {
    chatLog.innerHTML = "";

    for (const item of state.items) {
      // user bubble
      const userRow = document.createElement("div");
      userRow.className = "row me";
      userRow.innerHTML = `<div class="bubble">${esc(item.content)}${
        item.locale ? `<div class="muted" style="margin-top:6px;">lang: ${esc(item.locale)}</div>` : ""
      }</div>`;
      chatLog.appendChild(userRow);

      // agent result
      const agentRow = document.createElement("div");
      agentRow.className = "row agent";

      const m = item.moderation;
      const selected = state.selectedId === item.id;

      if (!m) {
        agentRow.innerHTML = `
          <div class="result-card ${selected ? "selected" : ""}" data-id="${esc(item.id)}">
            <div class="result-top">
              <span class="pill"><span class="spinner"></span> Running agent…</span>
              <span class="muted mono">${esc(item.id)}</span>
            </div>
          </div>`;
      } else {
        const meta = [
          m.traceReferenceId ? `traceRef=${m.traceReferenceId}` : null,
          m.traceId ? `traceId=${m.traceId}` : null,
          m.persistedCaseId ? `savedCase=${m.persistedCaseId}` : null,
        ]
          .filter(Boolean)
          .join(" • ");

        agentRow.innerHTML = `
          <div class="result-card ${selected ? "selected" : ""}" data-id="${esc(item.id)}">
            <div class="result-top">
              <span class="${badgeClass(m.decision)}">${esc(m.decision)}</span>
              <span class="muted">${esc(fmtPct(m.confidence))}${m.category ? ` • ${esc(m.category)}` : ""}</span>
            </div>
            <div class="muted" style="margin-top:6px;">
              ${m.policyReferences?.length ? `Policies: ${esc(m.policyReferences.join(", "))}` : "Policies: none"}
            </div>
            <div style="margin-top:8px;">${esc(truncate(m.explanation, 240))}</div>
            ${meta ? `<div class="muted mono" style="margin-top:8px;">${esc(meta)}</div>` : ""}
          </div>`;
      }

      const card = agentRow.querySelector(".result-card");
      if (card) {
        card.addEventListener("click", () => setSelected(item.id));
      }

      chatLog.appendChild(agentRow);
    }

    scrollToBottom();
  };

  const renderDetails = () => {
    const item = state.selectedId ? findItem(state.selectedId) : null;
    if (!item || !item.moderation) {
      detailsMeta.textContent = "Select a result";
      detailsBody.innerHTML = `
        <div class="empty-state">
          <div class="empty-title">No selection</div>
          <div class="empty-subtitle">Click a moderation result in the chat to inspect why it was allowed, blocked, or escalated.</div>
        </div>`;
      return;
    }

    const m = item.moderation;
    const d = m.details || {};

    const finalDecision = d?.finalDecision || null;
    const reasons = Array.isArray(finalDecision?.reasons) ? finalDecision.reasons : [];
    const decisionSource = typeof finalDecision?.decisionSource === "string" ? finalDecision.decisionSource : "";
    const riskLevel = typeof finalDecision?.riskLevel === "string" ? finalDecision.riskLevel : "";
    const overrides = Array.isArray(d?.policyOverrides) ? d.policyOverrides : [];
    const toolSignals = d?.toolSignals || null;
    const retrieval = d?.retrieval || null;
    const embedding = d?.embedding || null;
    const confidenceThreshold = d?.confidenceThreshold;

    detailsMeta.textContent = item.id;

    const reasonsHtml = reasons.length
      ? `<ul class="list">${reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>`
      : `<div class="muted">No guardrail reasons recorded.</div>`;

    const overridesHtml = overrides.length
      ? `<ul class="list">${overrides
          .map((o) => `<li><span class="mono">${esc(o.decision)}</span> • ${esc(o.category)} • ${esc(o.reason)}</li>`)
          .join("")}</ul>`
      : `<div class="muted">No policy overrides triggered.</div>`;

    const renderSignals = () => {
      if (!toolSignals) return `<div class="muted">No tool signals available (early exit or error).</div>`;
      const lang = toolSignals.language || {};
      const tox = toolSignals.toxicity || {};
      const tox2 = toolSignals.toxicityPerspective || null;
      const rep = toolSignals.userReputation || {};
      const pii = toolSignals.pii || {};
      const links = toolSignals.links || {};

      const piiMatches = Array.isArray(pii.matches) ? pii.matches : [];
      const fetched = Array.isArray(links.fetched) ? links.fetched : [];
      const sb = links.safeBrowsing || null;

      return `
        <div class="kv">
          <div class="k">Language</div><div class="v">${esc(lang.language)} (${esc(fmtPct(lang.confidence))}) • supported=${esc(lang.supported)}</div>
          <div class="k">Toxicity</div><div class="v">${esc(String(tox.toxicity ?? 0))} • source=${esc(tox.source || "unknown")} ${tox.model ? `• model=${esc(tox.model)}` : ""}</div>
          <div class="k">Toxicity (2nd)</div><div class="v">${
            tox2 ? `${esc(String(tox2.toxicity ?? 0))} • source=${esc(tox2.source || "unknown")}` : '<span class="muted">n/a</span>'
          }</div>
          <div class="k">Tox categories</div><div class="v">${Array.isArray(tox.categories) && tox.categories.length ? esc(tox.categories.join(", ")) : "<span class=\"muted\">none</span>"}</div>
          <div class="k">Reputation</div><div class="v">score=${esc(String(rep.reputationScore ?? 0))} • priorStrikes=${esc(String(rep.priorStrikes ?? 0))}</div>
          <div class="k">PII</div><div class="v">hasPii=${esc(String(pii.hasPii ?? false))}${piiMatches.length ? ` • matches=${esc(String(piiMatches.length))}` : ""}</div>
          <div class="k">Links</div><div class="v">urls=${esc(String((links.urls || []).length))} • suspicious=${esc(String((links.suspiciousUrls || []).length))}</div>
          <div class="k">Safe Browsing</div><div class="v">${
            sb ? (sb.checked ? `unsafe=${esc(String((sb.unsafe || []).length))}` : '<span class="muted">not checked</span>') : '<span class="muted">n/a</span>'
          }</div>
        </div>
        ${
          piiMatches.length
            ? `<div class="divider"></div>
               <div class="muted" style="margin-bottom:6px;">PII matches (redacted)</div>
               <ul class="list">${piiMatches.map((m) => `<li>${esc(m.type)} • ${esc(m.redacted)}</li>`).join("")}</ul>`
            : ""
        }
        ${
          (links.suspiciousUrls || []).length || (links.reasons || []).length
            ? `<div class="divider"></div>
               <div class="muted" style="margin-bottom:6px;">Link analysis</div>
               ${(links.suspiciousUrls || []).length ? `<div class="muted">Suspicious URLs</div><ul class="list">${links.suspiciousUrls.map((u) => `<li class="mono">${esc(u)}</li>`).join("")}</ul>` : ""}
               ${(links.reasons || []).length ? `<div class="muted" style="margin-top:8px;">Reasons</div><ul class="list">${links.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}`
            : ""
        }
        ${
          fetched.length
            ? `<div class="divider"></div>
               <div class="muted" style="margin-bottom:6px;">Link HEAD fetch</div>
               <table>
                 <thead><tr><th>URL</th><th>Status</th><th>Type</th><th>Notes</th></tr></thead>
                 <tbody>
                   ${fetched
                     .map((f) => {
                       const status = typeof f.status === "number" ? String(f.status) : (f.error ? "error" : "");
                       const ct = f.contentType ? String(f.contentType) : "";
                       const notes = [
                         f.redirected ? "redirect" : null,
                         f.finalUrl && f.finalUrl !== f.url ? "rewritten" : null,
                         f.error ? `err:${f.error}` : null,
                       ].filter(Boolean).join(", ");
                       return `<tr>
                         <td class="mono">${esc(truncate(f.url, 64))}</td>
                         <td>${esc(status)}</td>
                         <td class="mono">${esc(truncate(ct, 40))}</td>
                         <td class="muted">${esc(notes)}</td>
                       </tr>`;
                     })
                     .join("")}
                 </tbody>
               </table>`
            : ""
        }
        ${
          sb && Array.isArray(sb.unsafe) && sb.unsafe.length
            ? `<div class="divider"></div>
               <div class="muted" style="margin-bottom:6px;">Safe Browsing matches</div>
               <table>
                 <thead><tr><th>URL</th><th>Threat</th><th>Platform</th></tr></thead>
                 <tbody>
                   ${sb.unsafe
                     .map((u) => `<tr>
                       <td class="mono">${esc(truncate(u.url, 64))}</td>
                       <td>${esc(u.threatType || "")}</td>
                       <td>${esc(u.platformType || "")}</td>
                     </tr>`)
                     .join("")}
                 </tbody>
               </table>`
            : ""
        }
      `;
    };

    const renderRetrieval = () => {
      if (!retrieval) return `<div class="muted">No retrieval data available.</div>`;
      const policies = Array.isArray(retrieval.policies) ? retrieval.policies : [];
      const cases = Array.isArray(retrieval.cases) ? retrieval.cases : [];
      return `
        <div class="muted" style="margin-bottom:6px;">Top policies</div>
        <table>
          <thead><tr><th>ID</th><th>Category</th><th>Score</th><th>Notes</th></tr></thead>
          <tbody>
            ${policies
              .map((p) => {
                const notes = [
                  p.severity ? `sev:${p.severity}` : null,
                  Array.isArray(p.locales) && p.locales.length ? `locales:${p.locales.join(",")}` : null,
                  typeof p.bannedTermCount === "number" && p.bannedTermCount > 0 ? `bannedTerms:${p.bannedTermCount}` : null,
                ].filter(Boolean).join(" • ");
                return `<tr>
                  <td class="mono">${esc(p.id)}</td>
                  <td>${esc(p.category)}</td>
                  <td>${esc(String(p.score))}</td>
                  <td class="muted">${esc(notes)}</td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
        ${
          cases.length
            ? `<div class="divider"></div>
               <div class="muted" style="margin-bottom:6px;">Similar past cases</div>
               <table>
                 <thead><tr><th>ID</th><th>Decision</th><th>Score</th><th>Preview</th></tr></thead>
                 <tbody>
                   ${cases
                     .map((c) => `<tr>
                       <td class="mono">${esc(c.id)}</td>
                       <td>${esc(c.decision)} • ${esc(c.category)}</td>
                       <td>${esc(String(c.score))}</td>
                       <td class="muted">${esc(truncate(c.contentPreview || "", 90))}</td>
                     </tr>`)
                     .join("")}
                 </tbody>
               </table>`
            : ""
        }
      `;
    };

    const embeddingHtml = embedding
      ? `<div class="kv">
           <div class="k">Embedding</div><div class="v">tokens=${esc(String(embedding.tokens ?? 0))} • source=${esc(embedding.source)} • model=${esc(embedding.model)} • fallback=${esc(String(embedding.fallbackUsed))}</div>
           ${embedding.error ? `<div class="k">Error</div><div class="v mono">${esc(embedding.error)}</div>` : ""}
         </div>`
      : `<div class="muted">No embedding stats.</div>`;

    detailsBody.innerHTML = `
      <div class="section">
        <div class="section-title">Decision</div>
        <div class="kv">
          <div class="k">Result</div><div class="v"><span class="${badgeClass(m.decision)}">${esc(m.decision)}</span> <span class="muted">${esc(fmtPct(m.confidence))}${m.category ? ` • ${esc(m.category)}` : ""}</span></div>
          <div class="k">Source</div><div class="v">${esc(decisionSource || "unknown")}${riskLevel ? ` • risk=${esc(riskLevel)}` : ""}</div>
          <div class="k">Policies</div><div class="v">${m.policyReferences?.length ? esc(m.policyReferences.join(", ")) : "<span class=\"muted\">none</span>"}</div>
          <div class="k">Threshold</div><div class="v">${typeof confidenceThreshold === "number" ? esc(String(confidenceThreshold)) : "<span class=\"muted\">n/a</span>"}</div>
          <div class="k">Persisted</div><div class="v">${m.persistedCaseId ? `<span class="mono">${esc(m.persistedCaseId)}</span>` : "<span class=\"muted\">no</span>"}</div>
        </div>
      </div>

      <div class="section">
        <div class="section-title">Explanation (user-facing)</div>
        <div>${esc(m.explanation || "")}</div>
      </div>

      <div class="section">
        <div class="section-title">Why (guardrail reasons)</div>
        ${reasonsHtml}
        <div class="divider"></div>
        <div class="muted" style="margin-bottom:6px;">Triggered overrides</div>
        ${overridesHtml}
      </div>

      <div class="section">
        <div class="section-title">Signals</div>
        ${renderSignals()}
      </div>

      <div class="section">
        <div class="section-title">Retrieval</div>
        ${renderRetrieval()}
        <div class="divider"></div>
        <div class="muted" style="margin-bottom:6px;">Embedding</div>
        ${embeddingHtml}
      </div>

      <div class="section">
        <div class="section-title">Trace</div>
        <div class="kv">
          <div class="k">traceRef</div><div class="v mono">${esc(m.traceReferenceId || "")}</div>
          <div class="k">traceId</div><div class="v mono">${esc(m.traceId || "")}</div>
        </div>
      </div>
    `;
  };

  const setBusy = (busy) => {
    sendBtn.disabled = busy;
    messageEl.disabled = busy;
    clearBtn.disabled = busy;
  };

  const addPending = (content) => {
    const id = `local-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    const record = { id, createdAt: Date.now(), userId: userIdEl.value.trim(), content };
    state.items.push(record);
    state.selectedId = id;
    renderChat();
    renderDetails();
    return id;
  };

  const replacePending = (pendingId, record) => {
    const idx = state.items.findIndex((it) => it.id === pendingId);
    if (idx === -1) {
      state.items.push(record);
    } else {
      state.items[idx] = record;
      if (state.selectedId === pendingId) state.selectedId = record.id;
    }
    renderChat();
    renderDetails();
  };

  const sendMessage = async () => {
    const text = messageEl.value.trim();
    if (!text) return;
    messageEl.value = "";
    setBusy(true);

    const pendingId = addPending(text);

    try {
      const payload = {
        content: text,
        userId: userIdEl.value.trim(),
        saveCases: Boolean(saveCasesEl.checked),
      };
      const data = await api.send(payload);
      replacePending(pendingId, data.record);
    } catch (e) {
      replacePending(pendingId, {
        id: pendingId,
        createdAt: Date.now(),
        userId: userIdEl.value.trim(),
        content: text,
        moderation: {
          decision: "ESCALATE",
          confidence: 0,
          category: "Server Error",
          policyReferences: [],
          explanation: String(e?.message || e),
          traceReferenceId: "",
        },
      });
    } finally {
      setBusy(false);
      messageEl.focus();
    }
  };

  composer.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage();
  });

  clearBtn.addEventListener("click", async () => {
    const ok = confirm("Clear chat history UI? (This does not remove saved cases from the vector store.)");
    if (!ok) return;
    setBusy(true);
    try {
      await api.clear();
      state.items = [];
      state.selectedId = null;
      renderChat();
      renderDetails();
    } finally {
      setBusy(false);
      messageEl.focus();
    }
  });

  const boot = async () => {
    try {
      subtitleEl.textContent = "Loading server config…";
      const cfg = await api.config();
      state.config = cfg;
      saveCasesEl.checked = Boolean(cfg?.agentConfig?.saveCases);
      const topK = cfg?.agentConfig?.topK;
      const thr = cfg?.agentConfig?.confidenceThreshold;
      const policies = cfg?.vectorStore?.policies;
      const cases = cfg?.vectorStore?.cases;
      subtitleEl.textContent = `topK=${topK} • threshold=${thr}`;
      statsEl.textContent = `Vector store: ${policies} policies • ${cases} cases`;

      subtitleEl.textContent = `topK=${topK} • threshold=${thr} • saveCases=${cfg?.agentConfig?.saveCases} • locale=auto`;

      const hist = await api.history(50);
      state.items = Array.isArray(hist.items) ? hist.items : [];
      if (state.items.length > 0) state.selectedId = state.items[state.items.length - 1].id;
      renderChat();
      renderDetails();
      messageEl.focus();
    } catch {
      subtitleEl.textContent = "Failed to load";
    }
  };

  boot();
})();
