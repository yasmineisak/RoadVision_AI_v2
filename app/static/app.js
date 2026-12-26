(() => {
  const COLORS = {
    D00: "#059669",
    D10: "#2563eb",
    D20: "#d97706",
    D40: "#dc2626",
  };
  const SHORT_NAMES = {
    D00: "Longitudinal",
    D10: "Transverse",
    D20: "Alligator",
    D40: "Pothole",
  };

  const state = {
    mode: "photo",
    sensitivity: "balanced",
    viewMode: "overlay",
    imageUrl: null,
    photoExports: null,
    photoMeta: null,
    photoStem: "road",
    findings: [],
    photoReview: {},
    photoReviewId: null,
    videoDefects: [],
    videoReview: {},
    videoMeta: null,
    videoReviewId: null,
    selectedVideoFile: null,
    selectedGpsFile: null,
  };

  const HISTORY_KEY = "roadvision_validation_history_v1";
  const MAX_HISTORY_ITEMS = 50;

  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveHistory(items) {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY_ITEMS)));
    } catch {
      // ignore storage quota errors
    }
  }

  function recordValidationHistory({ id, mode, fileName, modelLabel, items, idKey, reviewMap }) {
    if (!id || !items || !items.length) return;
    let approved = 0;
    let declined = 0;
    let pending = 0;
    const summaryItems = items.map((it) => {
      const st = getStatus(reviewMap, it[idKey]);
      if (st === "approved") approved += 1;
      else if (st === "declined") declined += 1;
      else pending += 1;
      return {
        code: it.code,
        name: it.name,
        confidence: Math.round((it.confidence || 0) * 100),
        status: st,
      };
    });

    const history = loadHistory().filter((h) => h.id !== id);
    history.unshift({
      id,
      timestamp: new Date().toISOString(),
      mode,
      fileName: fileName || "road",
      modelLabel: modelLabel || "YOLO11m",
      approved,
      declined,
      pending,
      items: summaryItems,
    });
    saveHistory(history);
    renderHistory();
  }

  function renderHistory() {
    const history = loadHistory();
    const badge = el("historyBadge");
    if (badge) {
      badge.textContent = String(history.length);
      badge.hidden = history.length === 0;
    }
    const list = el("historyList");
    if (!list) return;
    list.innerHTML = "";
    if (!history.length) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.style.margin = "4px 0";
      empty.textContent = "No validated inspections yet. Approve or decline any defect to log it here.";
      list.appendChild(empty);
      return;
    }
    history.forEach((h) => {
      const card = document.createElement("div");
      card.className = "history-item";

      const top = document.createElement("div");
      top.className = "history-item-top";
      const name = document.createElement("span");
      name.className = "history-item-name";
      name.textContent = h.fileName;
      name.title = h.fileName;
      const time = document.createElement("span");
      time.className = "history-item-time";
      const d = new Date(h.timestamp);
      time.textContent = Number.isNaN(d.getTime())
        ? ""
        : d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
      top.append(name, time);

      const meta = document.createElement("div");
      meta.className = "history-item-meta";
      meta.textContent = `${h.mode.toUpperCase()} · ${h.modelLabel}`;

      const counts = document.createElement("div");
      counts.className = "review-counts";
      const pA = document.createElement("span");
      pA.className = "status-pill is-approved";
      pA.textContent = `${h.approved} approved`;
      const pD = document.createElement("span");
      pD.className = "status-pill is-declined";
      pD.textContent = `${h.declined} declined`;
      const pP = document.createElement("span");
      pP.className = "status-pill is-pending";
      pP.textContent = `${h.pending} pending`;
      counts.append(pA, pD, pP);

      card.append(top, meta, counts);
      list.appendChild(card);
    });
  }

  function exportHistoryCsv() {
    const history = loadHistory();
    const esc = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
    const rows = ["timestamp,mode,file_name,model,approved,declined,pending,defect_code,defect_name,confidence_pct,validation_status"];
    history.forEach((h) => {
      (h.items || []).forEach((it) => {
        rows.push([
          esc(h.timestamp),
          esc(h.mode),
          esc(h.fileName),
          esc(h.modelLabel),
          h.approved,
          h.declined,
          h.pending,
          esc(it.code),
          esc(it.name),
          it.confidence,
          esc(it.status),
        ].join(","));
      });
    });
    downloadBlob(rows.join("\n") + "\n", "roadvision_validation_history.csv", "text/csv");
  }

  async function downloadPdfReport(payload, fallbackStem) {
    try {
      const res = await fetch("/api/report/pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Could not generate PDF report.");
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${fallbackStem}_report.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      showNotice(err.message || "PDF export failed.");
    }
  }

  const STATUS_LABELS = {
    pending: "Pending",
    approved: "Approved",
    declined: "Declined",
  };

  function getStatus(map, id) {
    return map[id] || "pending";
  }

  function updateReviewSummary(prefix, items, idKey, map) {
    const bar = el(`${prefix}ReviewBar`);
    if (!items.length) {
      bar.hidden = true;
      return;
    }
    let pending = 0;
    let approved = 0;
    let declined = 0;
    items.forEach((item) => {
      const s = getStatus(map, item[idKey]);
      if (s === "approved") approved += 1;
      else if (s === "declined") declined += 1;
      else pending += 1;
    });
    el(`${prefix}CountPending`).textContent = `${pending} pending`;
    el(`${prefix}CountApproved`).textContent = `${approved} approved`;
    el(`${prefix}CountDeclined`).textContent = `${declined} declined`;
    bar.hidden = false;
  }

  function buildValidationControls(initialStatus, onChange) {
    const wrap = document.createElement("div");
    wrap.className = "validation-row";

    const badge = document.createElement("span");
    badge.className = `status-pill is-${initialStatus}`;
    badge.textContent = STATUS_LABELS[initialStatus];

    const actions = document.createElement("div");
    actions.className = "validation-actions";

    const approveBtn = document.createElement("button");
    approveBtn.type = "button";
    approveBtn.className = "val-btn is-approve";
    approveBtn.textContent = "Approve";

    const declineBtn = document.createElement("button");
    declineBtn.type = "button";
    declineBtn.className = "val-btn is-decline";
    declineBtn.textContent = "Decline";

    function sync(status) {
      badge.className = `status-pill is-${status}`;
      badge.textContent = STATUS_LABELS[status];
      approveBtn.classList.toggle("is-selected", status === "approved");
      approveBtn.setAttribute("aria-pressed", String(status === "approved"));
      declineBtn.classList.toggle("is-selected", status === "declined");
      declineBtn.setAttribute("aria-pressed", String(status === "declined"));
    }

    approveBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const next = approveBtn.classList.contains("is-selected") ? "pending" : "approved";
      sync(next);
      onChange(next);
    });
    declineBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const next = declineBtn.classList.contains("is-selected") ? "pending" : "declined";
      sync(next);
      onChange(next);
    });

    sync(initialStatus);
    actions.append(approveBtn, declineBtn);
    wrap.append(badge, actions);
    return { wrap, sync };
  }

  const el = (id) => document.getElementById(id);

  function showNotice(msg) {
    const b = el("noticeBanner");
    if (!msg) {
      b.hidden = true;
      b.textContent = "";
      return;
    }
    b.textContent = msg;
    b.hidden = false;
  }

  function downloadBlob(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // ---- Load models silently into Settings popover ----
  async function loadModels() {
    try {
      const res = await fetch("/api/models");
      const data = await res.json();
      const sel = el("modelSelect");
      sel.innerHTML = "";
      if (!data.models || !data.models.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No weights found";
        sel.appendChild(opt);
        showNotice("No trained model (.pt) found in the weights/ folder yet. Drop a model checkpoint there and refresh.");
        return;
      }
      data.models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.label;
        sel.appendChild(opt);
      });
    } catch {
      showNotice("Could not reach the local RoadVision server.");
    }
  }

  // ---- Mode switch (Photo / Video / Guide) ----
  function switchMode(mode) {
    state.mode = mode;
    showNotice("");
    document.querySelectorAll(".mode-btn").forEach((b) => {
      const active = b.dataset.mode === mode;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-selected", String(active));
    });
    el("photoView").hidden = mode !== "photo";
    el("videoView").hidden = mode !== "video";
    el("guideView").hidden = mode !== "guide";
  }

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });

  // ---- Catalog "Try on this photo" buttons ----
  document.querySelectorAll(".try-sample-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const key = btn.dataset.sample;
      const filename = btn.dataset.filename || `${key}.jpg`;
      try {
        const res = await fetch(`/static/samples/full_${key}.jpg`);
        if (!res.ok) throw new Error("Sample photo could not be loaded.");
        const blob = await res.blob();
        const file = new File([blob], filename, { type: "image/jpeg" });
        switchMode("photo");
        await inspectPhoto(file);
      } catch (err) {
        showNotice(err.message || "Could not load sample photo.");
      }
    });
  });

  // ---- Settings & History popovers ----
  const settingsToggle = el("settingsToggle");
  const settingsPanel = el("settingsPanel");
  const historyToggle = el("historyToggle");
  const historyPanel = el("historyPanel");

  settingsToggle.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const open = settingsPanel.hidden;
    settingsPanel.hidden = !open;
    settingsToggle.setAttribute("aria-expanded", String(open));
    historyPanel.hidden = true;
    historyToggle.setAttribute("aria-expanded", "false");
  });

  historyToggle.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const open = historyPanel.hidden;
    if (open) renderHistory();
    historyPanel.hidden = !open;
    historyToggle.setAttribute("aria-expanded", String(open));
    settingsPanel.hidden = true;
    settingsToggle.setAttribute("aria-expanded", "false");
  });

  el("historyExportPdfBtn").addEventListener("click", () => {
    const history = loadHistory();
    if (!history.length) {
      showNotice("No validation history yet. Approve or decline a defect first.");
      return;
    }
    const latest = history[0];
    downloadPdfReport({
      mode: latest.mode || "photo",
      file_name: latest.fileName || "roadvision_history",
      model_label: `${history.length} validated run${history.length === 1 ? "" : "s"}`,
      health_score: null,
      area_pct: null,
      verdict: {
        level: "minor",
        title: `Human validation history (${history.length} run${history.length === 1 ? "" : "s"})`,
        summary: "Includes every saved model run and its Approved / Declined / Pending decisions.",
      },
      items: (latest.items || []).map((it) => ({
        name: it.name,
        code: it.code,
        confidence: (it.confidence || 0) / 100,
        location: latest.modelLabel,
        action: "See full history table below",
        validation_status: it.status,
      })),
      history,
    }, "roadvision_history");
  });
  el("historyExportCsvBtn").addEventListener("click", exportHistoryCsv);
  el("historyClearBtn").addEventListener("click", () => {
    saveHistory([]);
    renderHistory();
  });

  document.addEventListener("click", (ev) => {
    if (!settingsPanel.hidden && !settingsPanel.contains(ev.target) && ev.target !== settingsToggle) {
      settingsPanel.hidden = true;
      settingsToggle.setAttribute("aria-expanded", "false");
    }
    if (!historyPanel.hidden && !historyPanel.contains(ev.target) && ev.target !== historyToggle) {
      historyPanel.hidden = true;
      historyToggle.setAttribute("aria-expanded", "false");
    }
  });

  document.querySelectorAll("#sensitivityGroup .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.sensitivity = btn.dataset.value;
      document.querySelectorAll("#sensitivityGroup .seg-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-checked", String(active));
      });
      if (state.lastPhotoFile) {
        inspectPhoto(state.lastPhotoFile);
      }
    });
  });

  el("modelSelect").addEventListener("change", () => {
    if (state.mode === "photo" && state.lastPhotoFile) {
      inspectPhoto(state.lastPhotoFile);
    }
  });

  // ---- Drag & drop helpers ----
  function wireDropzone(zoneId, inputId, onFile) {
    const zone = el(zoneId);
    const input = el(inputId);
    ["dragenter", "dragover"].forEach((evt) =>
      zone.addEventListener(evt, (e) => {
        e.preventDefault();
        zone.classList.add("is-dragover");
      })
    );
    ["dragleave", "drop"].forEach((evt) =>
      zone.addEventListener(evt, (e) => {
        e.preventDefault();
        zone.classList.remove("is-dragover");
      })
    );
    zone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) onFile(f);
    });
    input.addEventListener("change", () => {
      const f = input.files?.[0];
      if (f) onFile(f);
      input.value = "";
    });
  }

  // ---- Photo inspection ----
  function setPhotoStage(stage) {
    el("photoEmpty").hidden = stage !== "empty";
    el("photoLoading").hidden = stage !== "loading";
    el("photoResult").hidden = stage !== "result";
  }

  function renderSvgBoxes(resolution, findings, activeId = null) {
    const [w, h] = resolution;
    const svg = el("boxSvg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    svg.innerHTML = "";

    const ns = "http://www.w3.org/2000/svg";
    const strokeW = Math.max(2, Math.min(w, h) / 260);
    const fontSz = Math.max(10, Math.min(13, Math.min(w, h) / 50));
    const placedPills = [];

    // Draw inactive boxes first, active box last so it always sits on top
    const ordered = activeId === null
      ? findings
      : [...findings.filter((f) => f.id !== activeId), ...findings.filter((f) => f.id === activeId)];

    const overlaps = (a, b) =>
      !(a.x + a.w + 2 <= b.x || b.x + b.w + 2 <= a.x || a.y + a.h + 2 <= b.y || b.y + b.h + 2 <= a.y);

    ordered.forEach((f) => {
      const [x1, y1, x2, y2] = f.bbox;
      const color = COLORS[f.code] || "#2563eb";
      const status = getStatus(state.photoReview, f.id);
      const isDeclined = status === "declined";
      const isActive = activeId === f.id;
      const dimmed = (activeId !== null && !isActive) || (isDeclined && !isActive);

      const g = document.createElementNS(ns, "g");
      g.style.opacity = isDeclined && !isActive ? "0.28" : dimmed ? "0.20" : "1";
      g.style.transition = "opacity 120ms ease-out";

      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("x", x1);
      rect.setAttribute("y", y1);
      rect.setAttribute("width", Math.max(1, x2 - x1));
      rect.setAttribute("height", Math.max(1, y2 - y1));
      rect.setAttribute("rx", 3);
      rect.setAttribute("fill", color);
      rect.setAttribute("fill-opacity", isDeclined ? "0.04" : isActive ? "0.22" : "0.10");
      rect.setAttribute("stroke", color);
      rect.setAttribute("stroke-width", isActive ? strokeW * 1.6 : strokeW);
      if (isDeclined) {
        rect.setAttribute("stroke-dasharray", `${strokeW * 3} ${strokeW * 2}`);
      }
      g.appendChild(rect);

      // Compact pill by default, full label on active hover
      const labelText = isActive
        ? `${f.name} ${Math.round(f.confidence * 100)}%`
        : `${SHORT_NAMES[f.code] || f.code} ${Math.round(f.confidence * 100)}%`;

      const pill = document.createElementNS(ns, "rect");
      pill.setAttribute("rx", 4);
      pill.setAttribute("fill", color);

      const txt = document.createElementNS(ns, "text");
      txt.setAttribute("fill", "#ffffff");
      txt.setAttribute("font-size", fontSz);
      txt.setAttribute("font-weight", "600");
      txt.setAttribute("font-family", "system-ui, -apple-system, sans-serif");
      txt.textContent = labelText;

      g.appendChild(pill);
      g.appendChild(txt);
      svg.appendChild(g);

      // Measure real text width so pill hugs text tightly & never clips off right edge
      let textW = labelText.length * fontSz * 0.58;
      try {
        const measured = txt.getComputedTextLength();
        if (measured > 0) textW = measured;
      } catch {
        // fallback already set
      }
      const padX = 6;
      const pillH = fontSz + 7;
      const pillW = Math.min(w - 4, textW + padX * 2);
      const pillX = Math.max(2, Math.min(x1, w - pillW - 2));
      let pillY = Math.max(2, y1 - pillH - 2);

      // Simple vertical nudge to avoid pill collisions
      let box = { x: pillX, y: pillY, w: pillW, h: pillH };
      for (let attempt = 0; attempt < 4; attempt++) {
        if (!placedPills.some((p) => overlaps(box, p))) break;
        const nextY = pillY + (pillH + 2) * (attempt + 1);
        box = { x: pillX, y: Math.min(h - pillH - 2, nextY), w: pillW, h: pillH };
      }
      placedPills.push(box);

      pill.setAttribute("x", box.x);
      pill.setAttribute("y", box.y);
      pill.setAttribute("width", box.w);
      pill.setAttribute("height", box.h);
      txt.setAttribute("x", box.x + padX);
      txt.setAttribute("y", box.y + pillH - 5);
    });
  }

  function applyViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll("#viewModeGroup .seg-btn").forEach((b) =>
      b.classList.toggle("is-active", b.dataset.view === mode)
    );
    const layer = el("overlayLayer");
    const slider = el("compareSlider");
    const handle = el("compareHandle");
    if (mode === "original") {
      layer.style.clipPath = "inset(0 100% 0 0)";
      slider.hidden = true;
      handle.hidden = true;
    } else if (mode === "compare") {
      const pct = Number(slider.value || 50);
      layer.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      handle.style.left = `${pct}%`;
      slider.hidden = false;
      handle.hidden = false;
    } else {
      layer.style.clipPath = "none";
      slider.hidden = true;
      handle.hidden = true;
    }
  }

  document.querySelectorAll("#viewModeGroup .seg-btn").forEach((btn) =>
    btn.addEventListener("click", () => applyViewMode(btn.dataset.view))
  );
  el("compareSlider").addEventListener("input", () => applyViewMode("compare"));

  function renderVerdict(containerId, verdict) {
    const box = el(containerId);
    box.className = `verdict is-${verdict.level}`;
    box.innerHTML = "";
    const h3 = document.createElement("h3");
    h3.textContent = verdict.title;
    const p = document.createElement("p");
    p.textContent = verdict.summary;
    box.append(h3, p);
  }

  async function inspectPhoto(file) {
    showNotice("");
    state.lastPhotoFile = file;
    state.photoStem = file.name.replace(/\.[^.]+$/, "") || "road";
    setPhotoStage("loading");
    el("photoLoadingText").textContent = `Inspecting ${file.name}…`;

    const fd = new FormData();
    fd.append("file", file);
    const modelId = el("modelSelect").value;
    if (modelId) fd.append("model_id", modelId);
    fd.append("sensitivity", state.sensitivity);

    try {
      const res = await fetch("/api/inspect/image", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Could not analyze this image.");
      }

      if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
      state.imageUrl = URL.createObjectURL(file);
      state.findings = data.findings;
      state.photoReview = {};
      state.photoReviewId = `photo_${Date.now()}_${data.file_name}`;
      state.photoMeta = data;
      state.resolution = data.resolution;
      state.photoExports = data.exports;

      el("resultImg").src = state.imageUrl;
      renderSvgBoxes(data.resolution, data.findings);
      applyViewMode(state.viewMode);

      renderVerdict("photoVerdict", data.verdict);
      el("statHealth").textContent = `${data.health_score}/100`;
      el("statCount").textContent = String(data.findings.length);
      el("statArea").textContent = `${data.area_pct.toFixed(1)}%`;
      el("statSpeed").textContent = `${data.inference_ms.toFixed(0)} ms · ${data.device}`;
      el("photoFileName").textContent = data.file_name;
      el("photoModelMeta").textContent = `${data.model_label} · ${data.sensitivity}`;

      renderPhotoFindings();
      setPhotoStage("result");
    } catch (err) {
      setPhotoStage("empty");
      showNotice(err.message || "Image inspection failed.");
    }
  }

  function renderPhotoFindings() {
    const list = el("findingsList");
    list.innerHTML = "";
    updateReviewSummary("photo", state.findings, "id", state.photoReview);

    if (!state.findings.length) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.textContent = "No road damage found. Try switching sensitivity to Sensitive in Settings to look closer.";
      list.appendChild(empty);
      return;
    }

    state.findings.forEach((f) => {
      const status = getStatus(state.photoReview, f.id);
      const row = document.createElement("div");
      row.className = `finding-row is-${status}`;
      row.tabIndex = 0;

      const dot = document.createElement("span");
      dot.className = "dot";
      dot.style.background = COLORS[f.code] || "#2563eb";

      const body = document.createElement("div");
      const title = document.createElement("div");
      title.className = "finding-title";
      title.textContent = f.name;
      const code = document.createElement("span");
      code.className = "finding-code";
      code.textContent = f.code;
      title.appendChild(code);

      const sub = document.createElement("div");
      sub.className = "finding-sub";
      sub.textContent = `${f.lane[0].toUpperCase() + f.lane.slice(1)} lane · ${f.action}`;
      body.append(title, sub);

      const conf = document.createElement("span");
      conf.className = "finding-conf";
      conf.textContent = `${Math.round(f.confidence * 100)}%`;

      const { wrap: valControls } = buildValidationControls(status, (nextStatus) => {
        state.photoReview[f.id] = nextStatus;
        row.classList.remove("is-pending", "is-approved", "is-declined");
        row.classList.add(`is-${nextStatus}`);
        updateReviewSummary("photo", state.findings, "id", state.photoReview);
        renderSvgBoxes(state.resolution, state.findings, null);
        recordValidationHistory({
          id: state.photoReviewId,
          mode: "photo",
          fileName: state.photoMeta?.file_name || state.photoStem,
          modelLabel: state.photoMeta?.model_label,
          items: state.findings,
          idKey: "id",
          reviewMap: state.photoReview,
        });
      });

      row.append(dot, body, conf, valControls);
      row.addEventListener("mouseenter", () => {
        row.classList.add("is-active");
        renderSvgBoxes(state.resolution, state.findings, f.id);
      });
      row.addEventListener("mouseleave", () => {
        row.classList.remove("is-active");
        renderSvgBoxes(state.resolution, state.findings, null);
      });
      row.addEventListener("focus", () => renderSvgBoxes(state.resolution, state.findings, f.id));
      row.addEventListener("blur", () => renderSvgBoxes(state.resolution, state.findings, null));
      list.appendChild(row);
    });
  }

  el("photoApproveAllBtn").addEventListener("click", () => {
    state.findings.forEach((f) => { state.photoReview[f.id] = "approved"; });
    renderPhotoFindings();
    renderSvgBoxes(state.resolution, state.findings, null);
    recordValidationHistory({
      id: state.photoReviewId,
      mode: "photo",
      fileName: state.photoMeta?.file_name || state.photoStem,
      modelLabel: state.photoMeta?.model_label,
      items: state.findings,
      idKey: "id",
      reviewMap: state.photoReview,
    });
  });
  el("photoResetReviewBtn").addEventListener("click", () => {
    state.photoReview = {};
    renderPhotoFindings();
    renderSvgBoxes(state.resolution, state.findings, null);
    recordValidationHistory({
      id: state.photoReviewId,
      mode: "photo",
      fileName: state.photoMeta?.file_name || state.photoStem,
      modelLabel: state.photoMeta?.model_label,
      items: state.findings,
      idKey: "id",
      reviewMap: state.photoReview,
    });
  });

  wireDropzone("photoDropzone", "photoInput", inspectPhoto);
  el("photoResetBtn").addEventListener("click", () => {
    state.lastPhotoFile = null;
    state.photoReview = {};
    state.photoMeta = null;
    setPhotoStage("empty");
    showNotice("");
  });

  function buildPhotoJsonExport() {
    const base = JSON.parse(state.photoExports.json);
    if (Array.isArray(base.detections)) {
      base.detections = base.detections.map((d, idx) => ({
        ...d,
        validation_status: getStatus(state.photoReview, idx + 1),
      }));
    }
    return JSON.stringify(base, null, 2);
  }

  function buildPhotoCsvExport() {
    const lines = state.photoExports.csv.trimEnd().split(/\r?\n/);
    if (!lines.length) return state.photoExports.csv;
    const out = [`${lines[0]},validation_status`];
    for (let i = 1; i < lines.length; i += 1) {
      out.push(`${lines[i]},${getStatus(state.photoReview, i)}`);
    }
    return out.join("\n") + "\n";
  }

  function buildPhotoHtmlExport() {
    const html = state.photoExports.html;
    const extraRows = state.findings.map((f) => {
      const s = getStatus(state.photoReview, f.id);
      return `<li><strong>${f.name}</strong> (${f.code}, ${Math.round(f.confidence * 100)}%): <strong>${STATUS_LABELS[s]}</strong></li>`;
    }).join("");
    const section = extraRows
      ? `<h2 style="margin-top:20px;font-size:1rem;">Human Validation</h2><ul>${extraRows}</ul>`
      : "";
    return html.replace("</body>", `${section}</body>`);
  }

  el("dlPhotoPdf").addEventListener("click", () => {
    if (!state.photoMeta) return;
    downloadPdfReport({
      mode: "photo",
      file_name: state.photoMeta.file_name,
      model_label: state.photoMeta.model_label,
      health_score: state.photoMeta.health_score,
      area_pct: state.photoMeta.area_pct,
      verdict: state.photoMeta.verdict,
      items: state.findings.map((f) => ({
        name: f.name,
        code: f.code,
        confidence: f.confidence,
        location: `${f.lane[0].toUpperCase() + f.lane.slice(1)} lane`,
        action: f.action,
        validation_status: getStatus(state.photoReview, f.id),
      })),
      history: loadHistory(),
    }, state.photoStem);
  });
  el("dlPhotoHtml").addEventListener("click", () => {
    if (state.photoExports) downloadBlob(buildPhotoHtmlExport(), `${state.photoStem}_report.html`, "text/html");
  });
  el("dlPhotoCsv").addEventListener("click", () => {
    if (state.photoExports) downloadBlob(buildPhotoCsvExport(), `${state.photoStem}_findings.csv`, "text/csv");
  });
  el("dlPhotoJson").addEventListener("click", () => {
    if (state.photoExports) downloadBlob(buildPhotoJsonExport(), `${state.photoStem}_report.json`, "application/json");
  });

  // ---- Video inspection ----
  function setVideoStage(stage) {
    el("videoEmpty").hidden = stage !== "empty";
    el("videoLoading").hidden = stage !== "loading";
    el("videoResult").hidden = stage !== "result";
  }

  wireDropzone("videoDropzone", "videoInput", (file) => {
    state.selectedVideoFile = file;
    el("videoDropTitle").textContent = file.name;
    el("videoStartBar").hidden = false;
    showNotice("");
  });

  el("gpsInput").addEventListener("change", () => {
    const f = el("gpsInput").files?.[0];
    state.selectedGpsFile = f || null;
    el("gpsLabel").textContent = f ? `GPS: ${f.name}` : "Optional: add GPS (.csv / .gpx)";
  });

  el("analyzeVideoBtn").addEventListener("click", async () => {
    if (!state.selectedVideoFile) return;
    showNotice("");
    setVideoStage("loading");
    el("videoLoadingText").textContent = `Tracking damages in ${state.selectedVideoFile.name}…`;

    const fd = new FormData();
    fd.append("file", state.selectedVideoFile);
    if (state.selectedGpsFile) fd.append("gps_file", state.selectedGpsFile);
    const modelId = el("modelSelect").value;
    if (modelId) fd.append("model_id", modelId);
    fd.append("sensitivity", state.sensitivity);

    try {
      const res = await fetch("/api/inspect/video", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not analyze this video.");

      const vid = el("resultVideo");
      vid.src = data.video_url;
      vid.load();
      el("videoMetaLine").textContent = `${data.file_name} · ${data.model_label} · ${data.avg_ms.toFixed(0)} ms/frame`;

      renderVerdict("videoVerdict", data.verdict);
      el("vidUnique").textContent = String(data.defects.length);
      el("vidRaw").textContent = `${data.raw_boxes_deduped} boxes`;
      el("vidFrames").textContent = String(data.frames_processed);

      el("dlVidHtml").href = data.reports.html;
      el("dlVidCsv").href = data.reports.csv;
      el("dlVidJson").href = data.reports.json;

      state.videoDefects = data.defects;
      state.videoReview = {};
      state.videoMeta = data;
      state.videoReviewId = `video_${data.job_id || Date.now()}`;
      renderVideoDefects();
      setVideoStage("result");
    } catch (err) {
      setVideoStage("empty");
      showNotice(err.message || "Video inspection failed.");
    }
  });

  function renderVideoDefects() {
    const vid = el("resultVideo");
    const list = el("videoDefectList");
    list.innerHTML = "";
    updateReviewSummary("video", state.videoDefects, "track_id", state.videoReview);

    if (!state.videoDefects.length) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "No persistent road defects detected in this clip.";
      list.appendChild(p);
      return;
    }

    state.videoDefects.forEach((d) => {
      const status = getStatus(state.videoReview, d.track_id);
      const card = document.createElement("div");
      card.className = `defect-card is-${status}`;
      card.tabIndex = 0;
      card.setAttribute("role", "button");
      if (d.crop_url) {
        const img = document.createElement("img");
        img.src = d.crop_url;
        img.alt = d.name;
        card.appendChild(img);
      } else {
        const ph = document.createElement("div");
        ph.style.width = "72px";
        ph.style.height = "54px";
        card.appendChild(ph);
      }
      const body = document.createElement("div");
      const title = document.createElement("div");
      title.className = "finding-title";
      title.textContent = d.name;
      const sub = document.createElement("div");
      sub.className = "finding-sub";
      const gpsText = d.lat !== null ? ` · ${d.lat.toFixed(4)}, ${d.lon.toFixed(4)}` : "";
      sub.textContent = `${d.timestamp_s.toFixed(1)}s · Seen ${d.frames_seen}x · ${d.lane} lane${gpsText}`;
      body.append(title, sub);

      const conf = document.createElement("span");
      conf.className = "finding-conf";
      conf.style.color = COLORS[d.code] || "inherit";
      conf.textContent = `${Math.round(d.confidence * 100)}%`;

      const { wrap: valControls } = buildValidationControls(status, (nextStatus) => {
        state.videoReview[d.track_id] = nextStatus;
        card.classList.remove("is-pending", "is-approved", "is-declined");
        card.classList.add(`is-${nextStatus}`);
        updateReviewSummary("video", state.videoDefects, "track_id", state.videoReview);
        recordValidationHistory({
          id: state.videoReviewId,
          mode: "video",
          fileName: state.videoMeta?.file_name || "clip.mp4",
          modelLabel: state.videoMeta?.model_label,
          items: state.videoDefects,
          idKey: "track_id",
          reviewMap: state.videoReview,
        });
      });

      card.append(body, conf, valControls);
      card.addEventListener("click", () => {
        vid.currentTime = Math.max(0, d.timestamp_s);
        vid.play().catch(() => {});
      });
      card.addEventListener("keydown", (ev) => {
        if (ev.target === card && (ev.key === "Enter" || ev.key === " ")) {
          ev.preventDefault();
          vid.currentTime = Math.max(0, d.timestamp_s);
          vid.play().catch(() => {});
        }
      });
      list.appendChild(card);
    });
  }

  el("videoApproveAllBtn").addEventListener("click", () => {
    state.videoDefects.forEach((d) => { state.videoReview[d.track_id] = "approved"; });
    renderVideoDefects();
    recordValidationHistory({
      id: state.videoReviewId,
      mode: "video",
      fileName: state.videoMeta?.file_name || "clip.mp4",
      modelLabel: state.videoMeta?.model_label,
      items: state.videoDefects,
      idKey: "track_id",
      reviewMap: state.videoReview,
    });
  });
  el("videoResetReviewBtn").addEventListener("click", () => {
    state.videoReview = {};
    renderVideoDefects();
    recordValidationHistory({
      id: state.videoReviewId,
      mode: "video",
      fileName: state.videoMeta?.file_name || "clip.mp4",
      modelLabel: state.videoMeta?.model_label,
      items: state.videoDefects,
      idKey: "track_id",
      reviewMap: state.videoReview,
    });
  });
  el("dlVidPdf").addEventListener("click", () => {
    if (!state.videoMeta) return;
    const stem = (state.videoMeta.file_name || "clip").replace(/\.[^.]+$/, "");
    downloadPdfReport({
      mode: "video",
      file_name: state.videoMeta.file_name,
      model_label: state.videoMeta.model_label,
      health_score: null,
      area_pct: null,
      verdict: state.videoMeta.verdict,
      items: state.videoDefects.map((d) => ({
        name: d.name,
        code: d.code,
        confidence: d.confidence,
        location: `${d.timestamp_s.toFixed(1)}s · ${d.lane}`,
        action: d.action,
        validation_status: getStatus(state.videoReview, d.track_id),
      })),
      history: loadHistory(),
    }, stem);
  });

  el("videoResetBtn").addEventListener("click", () => {
    state.selectedVideoFile = null;
    state.selectedGpsFile = null;
    state.videoDefects = [];
    state.videoReview = {};
    el("videoDropTitle").textContent = "Choose a video or drag it here";
    el("gpsLabel").textContent = "Optional: add GPS (.csv / .gpx)";
    el("videoStartBar").hidden = true;
    el("resultVideo").removeAttribute("src");
    setVideoStage("empty");
    showNotice("");
  });

  loadModels();
  renderHistory();
})();
