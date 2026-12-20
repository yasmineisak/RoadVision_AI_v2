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
    photoStem: "road",
    findings: [],
    selectedVideoFile: null,
    selectedGpsFile: null,
  };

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

  // ---- Settings popover ----
  const settingsToggle = el("settingsToggle");
  const settingsPanel = el("settingsPanel");
  settingsToggle.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const open = settingsPanel.hidden;
    settingsPanel.hidden = !open;
    settingsToggle.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (ev) => {
    if (!settingsPanel.hidden && !settingsPanel.contains(ev.target) && ev.target !== settingsToggle) {
      settingsPanel.hidden = true;
      settingsToggle.setAttribute("aria-expanded", "false");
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
      const isActive = activeId === f.id;
      const dimmed = activeId !== null && !isActive;

      const g = document.createElementNS(ns, "g");
      g.style.opacity = dimmed ? "0.20" : "1";
      g.style.transition = "opacity 120ms ease-out";

      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("x", x1);
      rect.setAttribute("y", y1);
      rect.setAttribute("width", Math.max(1, x2 - x1));
      rect.setAttribute("height", Math.max(1, y2 - y1));
      rect.setAttribute("rx", 3);
      rect.setAttribute("fill", color);
      rect.setAttribute("fill-opacity", isActive ? "0.22" : "0.10");
      rect.setAttribute("stroke", color);
      rect.setAttribute("stroke-width", isActive ? strokeW * 1.6 : strokeW);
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

      const list = el("findingsList");
      list.innerHTML = "";
      if (!data.findings.length) {
        const empty = document.createElement("p");
        empty.className = "muted";
        empty.textContent = "No road damage found. Try switching sensitivity to Sensitive in Settings to look closer.";
        list.appendChild(empty);
      } else {
        data.findings.forEach((f) => {
          const row = document.createElement("div");
          row.className = "finding-row";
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

          row.append(dot, body, conf);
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
      setPhotoStage("result");
    } catch (err) {
      setPhotoStage("empty");
      showNotice(err.message || "Image inspection failed.");
    }
  }

  wireDropzone("photoDropzone", "photoInput", inspectPhoto);
  el("photoResetBtn").addEventListener("click", () => {
    state.lastPhotoFile = null;
    setPhotoStage("empty");
    showNotice("");
  });

  el("dlPhotoHtml").addEventListener("click", () => {
    if (state.photoExports) downloadBlob(state.photoExports.html, `${state.photoStem}_report.html`, "text/html");
  });
  el("dlPhotoCsv").addEventListener("click", () => {
    if (state.photoExports) downloadBlob(state.photoExports.csv, `${state.photoStem}_findings.csv`, "text/csv");
  });
  el("dlPhotoJson").addEventListener("click", () => {
    if (state.photoExports) downloadBlob(state.photoExports.json, `${state.photoStem}_report.json`, "application/json");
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
      el("videoMetaLine").textContent = `${data.file_name} · ${data.model_label} · ${data.avg_ms.toFixed(0)} ms/frame`;

      renderVerdict("videoVerdict", data.verdict);
      el("vidUnique").textContent = String(data.defects.length);
      el("vidRaw").textContent = `${data.raw_boxes_deduped} boxes`;
      el("vidFrames").textContent = String(data.frames_processed);

      el("dlVidHtml").href = data.reports.html;
      el("dlVidCsv").href = data.reports.csv;
      el("dlVidJson").href = data.reports.json;

      const list = el("videoDefectList");
      list.innerHTML = "";
      if (!data.defects.length) {
        const p = document.createElement("p");
        p.className = "muted";
        p.textContent = "No persistent road defects detected in this clip.";
        list.appendChild(p);
      } else {
        data.defects.forEach((d) => {
          const card = document.createElement("button");
          card.type = "button";
          card.className = "defect-card";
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

          card.append(body, conf);
          card.addEventListener("click", () => {
            vid.currentTime = Math.max(0, d.timestamp_s);
            vid.play().catch(() => {});
          });
          list.appendChild(card);
        });
      }
      setVideoStage("result");
    } catch (err) {
      setVideoStage("empty");
      showNotice(err.message || "Video inspection failed.");
    }
  });

  el("videoResetBtn").addEventListener("click", () => {
    state.selectedVideoFile = null;
    state.selectedGpsFile = null;
    el("videoDropTitle").textContent = "Choose a video or drag it here";
    el("gpsLabel").textContent = "Optional: add GPS (.csv / .gpx)";
    el("videoStartBar").hidden = true;
    el("resultVideo").removeAttribute("src");
    setVideoStage("empty");
    showNotice("");
  });

  loadModels();
})();
