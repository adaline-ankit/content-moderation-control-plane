(() => {
  const listEl = document.getElementById("list");
  const metaEl = document.getElementById("meta");
  const refreshBtn = document.getElementById("refresh");

  if (!listEl || !metaEl || !refreshBtn) {
    // Page is malformed or script loaded before DOM; nothing to do.
    return;
  }

  const esc = (s) =>
    String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  const truncate = (text, max) => {
    const s = String(text ?? "");
    if (s.length <= max) return s;
    return s.slice(0, max) + "…";
  };

  const api = {
    list: async () => {
      const res = await fetch("/api/admin/escalations?limit=200");
      if (!res.ok) throw new Error("list_failed");
      return res.json();
    },
    review: async (id, decision) => {
      const res = await fetch("/api/admin/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, decision, reviewReason: api._reviewReason || "" }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data?.error || "review_failed");
      return data;
    },
    _reviewReason: "",
  };

  const fmtTime = (ms) => {
    try {
      return new Date(ms).toLocaleString();
    } catch {
      return String(ms);
    }
  };

  const render = (items) => {
    if (!items.length) {
      metaEl.textContent = "0 pending";
      listEl.innerHTML = `
        <div class="empty-state">
          <div class="empty-title">No pending escalations</div>
          <div class="empty-subtitle">New ESCALATE decisions from the chat will show up here.</div>
        </div>`;
      return;
    }

    metaEl.textContent = `${items.length} pending`;

    listEl.innerHTML = items
      .map((r) => {
        const m = r.moderation || {};
        const reasons = r?.moderation?.details?.finalDecision?.reasons;
        const reasonCount = Array.isArray(reasons) ? reasons.length : 0;
        const detected = r?.moderation?.details?.toolSignals?.language?.language;
        return `
          <div class="section" data-id="${esc(r.id)}">
            <div class="section-title">
              <span class="badge escalate">ESCALATE</span>
              <span class="muted" style="margin-left:10px;">${esc(fmtTime(r.createdAt))} • lang: ${esc(detected || r.locale || "unknown")}</span>
            </div>
            <div style="margin-bottom:10px;">${esc(r.content)}</div>
            <div class="muted">Model/guardrail explanation: ${esc(truncate(m.explanation || "", 220))}</div>
            <div class="muted" style="margin-top:6px;">Reasons recorded: ${esc(String(reasonCount))}</div>
            <div style="margin-top:10px; display:flex; gap:10px; flex-wrap: wrap;">
              <button class="btn btn-primary" type="button" data-id="${esc(r.id)}" data-action="ALLOW">Mark ALLOW</button>
              <button class="btn btn-secondary" type="button" data-id="${esc(r.id)}" data-action="BLOCK">Mark BLOCK</button>
              <span class="muted mono" style="margin-left:auto;">${esc(r.id)}</span>
            </div>
          </div>
        `;
      })
      .join("");
  };

  const setBusy = (busy) => {
    refreshBtn.disabled = busy;
    for (const btn of document.querySelectorAll("button")) btn.disabled = busy;
  };

  const load = async () => {
    setBusy(true);
    metaEl.textContent = "Loading…";
    try {
      const data = await api.list();
      render(Array.isArray(data.items) ? data.items : []);
    } catch (e) {
      metaEl.textContent = "Error";
      listEl.innerHTML = `<div class="empty-state"><div class="empty-title">Failed to load</div><div class="empty-subtitle">${esc(
        e?.message || e
      )}</div></div>`;
    } finally {
      setBusy(false);
    }
  };

  const handleReview = async (id, decision) => {
    const reason = prompt(
      `Mark ${id} as ${decision}?\n\nOptional: add a short review reason (stored for future retrieval).`,
      "",
    );
    if (reason === null) return; // user canceled
    api._reviewReason = String(reason || "");
    setBusy(true);
    try {
      await api.review(id, decision);
      await load();
    } catch (e) {
      alert(String(e?.message || e));
    } finally {
      setBusy(false);
      api._reviewReason = "";
    }
  };

  const getElementTarget = (target) => {
    if (target instanceof Element) return target;
    // Safari can report Text nodes as event targets (nodeType === 3).
    if (target && target.nodeType === 3) return target.parentElement;
    return null;
  };

  // Single delegated handler for the whole list (more robust than per-row listeners).
  listEl.addEventListener("click", (e) => {
    const el = getElementTarget(e.target);
    if (!el) return;
    const btn = el.closest ? el.closest("button[data-action][data-id]") : null;
    if (!btn) return;
    e.preventDefault();
    e.stopPropagation();
    const id = btn.getAttribute("data-id");
    const action = btn.getAttribute("data-action");
    if (!id || !action) return;
    handleReview(id, action);
  });

  refreshBtn.addEventListener("click", load);
  load();
})();
