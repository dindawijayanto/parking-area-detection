const state = {
  sources: [],
  models: [],
  sourceId: null,
  modelId: "dl_pcd_dinda",
  frameIdx: 0,
  frameCount: 1,
  viewMode: "overlay",
  playing: false,
  playTimer: null,
  abortCtrl: null,
  staticMode: false,
  staticManifest: null,
  apiBase: "",
  liveApiOnline: false,
};

const el = (id) => document.getElementById(id);

function apiHeaders(extra = {}) {
  const h = { ...extra };
  if (state.apiBase) {
    h["ngrok-skip-browser-warning"] = "true";
  }
  return h;
}

function isDefaultLayerConfig() {
  return (
    el("chk-free").checked &&
    el("chk-road").checked &&
    el("chk-lines").checked &&
    el("chk-motor").checked &&
    el("chk-roi").checked &&
    el("chk-badges").checked &&
    Number(el("opacity-range").value) === 48
  );
}

function currentSource() {
  return state.sources.find((s) => s.id === state.sourceId) || null;
}

function buildQuery(frameIdx) {
  const params = new URLSearchParams({
    source: state.sourceId,
    frame: String(frameIdx),
    model: state.modelId,
    view: state.viewMode,
    free: el("chk-free").checked ? "1" : "0",
    road: el("chk-road").checked ? "1" : "0",
    lines: el("chk-lines").checked ? "1" : "0",
    motor: el("chk-motor").checked ? "1" : "0",
    roi: el("chk-roi").checked ? "1" : "0",
    badges: el("chk-badges").checked ? "1" : "0",
    opacity: String(Number(el("opacity-range").value) / 100),
  });
  return `${state.apiBase}/api/predict?${params.toString()}`;
}

function showError(msg) {
  const b = el("error-banner");
  if (!b) return;
  if (!msg) {
    b.hidden = true;
    b.textContent = "";
    return;
  }
  b.textContent = msg;
  b.hidden = false;
}

function setLoading(flag, text = "Memproses frame…") {
  const lt = el("loading-text");
  const lp = el("loading-pill");
  if (lt) lt.textContent = text;
  if (lp) lp.hidden = !flag;
}

function syncViewButtons() {
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === state.viewMode);
  });
}

function syncBenchmarkHighlight() {
  document.querySelectorAll(".m-card").forEach((card) => {
    const active = card.dataset.modelId === state.modelId;
    card.classList.toggle("is-active", active);
    card.setAttribute("aria-expanded", active ? "true" : "false");
    const lbl = card.querySelector(".m-act-lbl");
    if (lbl) lbl.textContent = active ? "Aktif" : "Pakai";
  });

  document.querySelectorAll(".audit-table tbody tr").forEach((tr) => {
    tr.classList.toggle("is-active", tr.dataset.modelId === state.modelId);
  });
}

function renderFrameData(frameIdx, data, notice = null) {
  el("main-frame").src = data.image;
  el("main-frame").hidden = false;
  el("stage-placeholder").hidden = true;

  const heroImg = el("hero-preview-img");
  if (heroImg) heroImg.src = data.image;
  const heroFree = el("hero-val-free");
  if (heroFree) heroFree.textContent = `${data.freeSpaces} motor`;

  el("hud-frame-label").textContent = notice
    ? `Frame ${frameIdx + 1} / ${state.frameCount} · ${data.frameLabel} · ${notice}`
    : `Frame ${frameIdx + 1} / ${state.frameCount} · ${data.frameLabel}`;
  el("time-current").textContent = `Frame ${frameIdx + 1} / ${state.frameCount}`;
  el("latency-pill").textContent = `${data.latencyMs} ms`;
  el("val-free").textContent = String(data.freeSpaces);

  const s2Tag = data.stage2Model && data.stage2Model !== "none"
    ? ` · ML Hybrid (${data.temporalFrames || 1}f)`
    : "";
  el("val-road-info").textContent = el("chk-road").checked
    ? `Jalan ${data.roadPercent}% · ${data.whiteLineCount} garis${s2Tag}`
    : "Mode ROI penuh (jalan ikut dihitung)";

  el("val-occ").textContent = String(data.occupiedPercent);
  const motorsEl = el("val-motors");
  if (motorsEl) motorsEl.textContent = data.motorCount !== null ? String(data.motorCount) : "–";

  if (data.gtFreeSpaces !== null) {
    el("val-gt").textContent = String(data.gtFreeSpaces);
    el("val-miou").textContent = data.liveMiou !== null ? `mIoU ${data.liveMiou.toFixed(3)}` : "";
  } else {
    el("val-gt").textContent = "N/A";
    el("val-miou").textContent = "Video Live";
  }

  if (data.bevImage) {
    el("bev-frame").src = data.bevImage;
    el("bev-frame").hidden = false;
    el("bev-empty").hidden = true;
    el("bev-area-info").textContent =
      data.floorEquiv !== null ? `Lantai ≈ ${data.floorEquiv} / ${data.roiEquiv} motor` : "";
    const storyBev = el("story-bev-img");
    if (storyBev) storyBev.src = data.bevImage;
  } else {
    el("bev-frame").hidden = true;
    el("bev-empty").hidden = false;
    el("bev-area-info").textContent = "";
  }
}

function resolveStaticFrame(sourceId, modelId, frameIdx) {
  const frames = (state.staticManifest && state.staticManifest.frames) || {};
  const exactKey = `${sourceId}|${modelId}|${frameIdx}`;
  if (frames[exactKey]) return { rec: frames[exactKey], notice: null, usedIdx: frameIdx };

  const firstModelKey = `${sourceId}|${modelId}|0`;
  if (frames[firstModelKey]) {
    return { rec: frames[firstModelKey], notice: `Snapshot Frame 1 (${modelId})`, usedIdx: 0 };
  }

  const defKey = `${sourceId}|dl_pcd_dinda|${frameIdx}`;
  if (frames[defKey]) {
    return { rec: frames[defKey], notice: "Fallback DL + PCD Dinda (mode statis)", usedIdx: frameIdx };
  }
  return null;
}

function renderStaticHit(hit) {
  const r = hit.rec;
  const sepRoad = el("chk-road").checked;
  const imgPath = state.viewMode === "original" ? r.origImg : r.overlayImg;
  const bevPath = sepRoad ? r.bevImg : (r.bevRawImg || r.bevImg);
  renderFrameData(hit.usedIdx, {
    image: imgPath,
    bevImage: bevPath,
    freeSpaces: sepRoad ? r.freeSpaces : r.freeSpacesRaw,
    motorCount: r.motorCount,
    occupiedPercent: sepRoad ? r.occupiedPercent : r.occupiedPercentRaw,
    roadPercent: sepRoad ? r.roadPercent : 0.0,
    whiteLineCount: r.whiteLineCount,
    floorEquiv: sepRoad ? r.floorEquiv : r.floorEquivRaw,
    roiEquiv: sepRoad ? r.roiEquiv : r.roiEquivRaw,
    latencyMs: r.latencyMs,
    gtFreeSpaces: r.gtFreeSpaces,
    liveMiou: r.liveMiou,
    frameLabel: r.frameLabel,
    stage2Model: r.stage2Model,
    temporalFrames: r.temporalFrames,
  }, hit.notice);
}

async function fetchFrame(frameIdx) {
  if (!state.sourceId) return;

  const isUpload = state.sourceId.startsWith("upload:");
  const framesMap = (state.staticManifest && state.staticManifest.frames) || {};
  const exactKey = `${state.sourceId}|${state.modelId}|${frameIdx}`;

  // Hybrid fast-path: if exact pre-rendered frame exists on CDN and controls are default, render instantly (<30ms)
  if (!isUpload && state.staticManifest && framesMap[exactKey] && (!state.liveApiOnline || isDefaultLayerConfig())) {
    showError(null);
    renderStaticHit({ rec: framesMap[exactKey], notice: null, usedIdx: frameIdx });
    return;
  }

  // Pure static mode (no live backend available)
  if (state.staticMode && !state.liveApiOnline) {
    showError(null);
    const hit = resolveStaticFrame(state.sourceId, state.modelId, frameIdx);
    if (!hit) {
      showError("Frame belum tersedia di bundel statis.");
      return;
    }
    renderStaticHit(hit);
    return;
  }

  if (state.abortCtrl) state.abortCtrl.abort();
  state.abortCtrl = new AbortController();
  const signal = state.abortCtrl.signal;

  showError(null);
  setLoading(true);
  try {
    const resp = await fetch(buildQuery(frameIdx), { signal, headers: apiHeaders() });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Gagal memproses frame.");
    renderFrameData(frameIdx, data);
  } catch (err) {
    if (err.name === "AbortError") return;
    if (!isUpload && state.staticManifest) {
      const hit = resolveStaticFrame(state.sourceId, state.modelId, frameIdx);
      if (hit) {
        renderStaticHit(hit);
        return;
      }
    }
    showError(err.message);
    stopPlay();
  } finally {
    setLoading(false);
  }
}

function prefetchNext() {
  if (!state.sourceId || state.frameCount <= 1) return;
  const nextIdx = (state.frameIdx + 1) % state.frameCount;
  const isUpload = state.sourceId.startsWith("upload:");
  const framesMap = (state.staticManifest && state.staticManifest.frames) || {};
  const exactKey = `${state.sourceId}|${state.modelId}|${nextIdx}`;
  if (!isUpload && framesMap[exactKey] && (!state.liveApiOnline || isDefaultLayerConfig())) {
    const img = new Image();
    img.src = state.viewMode === "original" ? framesMap[exactKey].origImg : framesMap[exactKey].overlayImg;
    return;
  }
  if (state.staticMode && !state.liveApiOnline) {
    const hit = resolveStaticFrame(state.sourceId, state.modelId, nextIdx);
    if (hit) {
      const img = new Image();
      img.src = state.viewMode === "original" ? hit.rec.origImg : hit.rec.overlayImg;
    }
    return;
  }
  fetch(buildQuery(nextIdx), { headers: apiHeaders() }).catch(() => {});
}

function setPlayButtonState(playing) {
  const btn = el("btn-play");
  const icon = el("play-icon");
  const lbl = el("play-label");
  btn.classList.toggle("playing", playing);
  lbl.textContent = playing ? "Jeda" : "Putar";
  icon.innerHTML = playing
    ? '<path d="M6 5h4v14H6V5Zm8 0h4v14h-4V5Z"/>'
    : '<path d="M7 5v14l12-7-12-7Z"/>';
}

function stopPlay() {
  state.playing = false;
  if (state.playTimer) {
    clearTimeout(state.playTimer);
    state.playTimer = null;
  }
  setPlayButtonState(false);
}

async function playLoop() {
  if (!state.playing) return;
  const delayMs = Number(el("speed-select").value) || 900;
  const t0 = performance.now();
  await fetchFrame(state.frameIdx);
  if (!state.playing) return;
  prefetchNext();
  const spent = performance.now() - t0;
  const wait = Math.max(120, delayMs - spent);
  state.playTimer = setTimeout(() => {
    if (!state.playing) return;
    state.frameIdx = (state.frameIdx + 1) % state.frameCount;
    el("timeline").value = String(state.frameIdx);
    playLoop();
  }, wait);
}

function togglePlay() {
  if (state.playing) {
    stopPlay();
  } else {
    state.playing = true;
    setPlayButtonState(true);
    playLoop();
  }
}

function selectSource(sourceId) {
  stopPlay();
  state.sourceId = sourceId;
  const src = currentSource();
  if (!src) return;
  state.frameCount = Math.max(1, src.frameCount);
  state.frameIdx = 0;

  if (el("source-select") && el("source-select").value !== sourceId) {
    el("source-select").value = sourceId;
  }
  if (el("source-bar-select") && el("source-bar-select").value !== sourceId) {
    el("source-bar-select").value = sourceId;
  }
  document.querySelectorAll(".src-pill").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.sourceId === sourceId);
  });

  const tl = el("timeline");
  tl.max = String(state.frameCount - 1);
  tl.value = "0";
  el("active-badge").textContent = `${src.badge} · ${src.timeLabel}`;
  el("source-meta").textContent = `${src.title} (${src.frameCount} frame · ${src.durationSec}s)`;
  fetchFrame(0).then(prefetchNext);
}

function selectModel(modelId) {
  state.modelId = modelId;
  if (el("model-select") && el("model-select").value !== modelId) {
    el("model-select").value = modelId;
  }
  if (el("model-bar-select") && el("model-bar-select").value !== modelId) {
    el("model-bar-select").value = modelId;
  }
  updateModelDesc();
  syncBenchmarkHighlight();
  fetchFrame(state.frameIdx);
}

function openVideoAsliAndJump() {
  state.viewMode = "original";
  syncViewButtons();
  fetchFrame(state.frameIdx);
  el("workspace").scrollIntoView({ behavior: "smooth", block: "start" });
}

function populateCatalog(catalog, keepSourceId = null) {
  state.sources = catalog.sources;
  state.models = catalog.models;

  const srcSel = el("source-select");
  const barSel = el("source-bar-select");
  srcSel.innerHTML = "";
  if (barSel) barSel.innerHTML = "";

  const groups = [
    { key: "mp4", label: "Video MP4 Asli (data/raw)" },
    { key: "recording", label: "Rekaman Dataset (Test / Val / Train)" },
    { key: "upload", label: "Video / Foto Upload" },
  ];
  for (const targetSel of [srcSel, barSel]) {
    if (!targetSel) continue;
    for (const g of groups) {
      const items = catalog.sources.filter((s) => s.kind === g.key);
      if (!items.length) continue;
      const og = document.createElement("optgroup");
      og.label = g.label;
      for (const s of items) {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `[${s.badge}] ${s.title}`;
        og.appendChild(opt);
      }
      targetSel.appendChild(og);
    }
  }

  const countBadge = el("source-count-badge");
  if (countBadge) countBadge.textContent = `${catalog.sources.length} Video`;

  const quickWrap = el("source-quick-pills");
  if (quickWrap) {
    quickWrap.innerHTML = "";
    const shortLabels = {
      "mp4:05-11-afternoon": "MP4 · 05 Nov Siang",
      "mp4:09-11-morning": "MP4 · 09 Nov Pagi",
      "rec:20261104_evening_keiza": "TEST · Senja Keiza",
      "rec:20261104_afternoon_dinda": "TEST · Siang Dinda",
      "rec:20261112_morning_keiza": "TEST · Pagi Keiza",
      "rec:20261110_afternoonrain_tobi": "VAL · Hujan Tobi",
    };
    for (const [sid, label] of Object.entries(shortLabels)) {
      if (!catalog.sources.some((s) => s.id === sid)) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "src-pill";
      btn.dataset.sourceId = sid;
      btn.textContent = label;
      btn.addEventListener("click", () => selectSource(sid));
      quickWrap.appendChild(btn);
    }
  }

  const modSel = el("model-select");
  const modBarSel = el("model-bar-select");
  const byGroup = new Map();
  for (const m of catalog.models) {
    const grp = m.group || "Model Deteksi";
    if (!byGroup.has(grp)) byGroup.set(grp, []);
    byGroup.get(grp).push(m);
  }
  if (!catalog.models.some((m) => m.id === state.modelId) && catalog.models.length) {
    state.modelId = catalog.models[0].id;
  }
  for (const targetMod of [modSel, modBarSel]) {
    if (!targetMod) continue;
    targetMod.innerHTML = "";
    for (const [grpLabel, items] of byGroup.entries()) {
      const og = document.createElement("optgroup");
      og.label = grpLabel;
      for (const m of items) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.name;
        og.appendChild(opt);
      }
      targetMod.appendChild(og);
    }
    targetMod.value = state.modelId;
  }
  const modCountBadge = el("model-count-badge");
  if (modCountBadge) modCountBadge.textContent = `${catalog.models.length} Model`;
  updateModelDesc();
  syncBenchmarkHighlight();

  const roiSel = el("upload-roi");
  if (!roiSel.options.length) {
    const fullOpt = document.createElement("option");
    fullOpt.value = "full";
    fullOpt.textContent = "Full Frame (Tanpa ROI)";
    roiSel.appendChild(fullOpt);
    for (const r of catalog.rois) {
      const opt = document.createElement("option");
      opt.value = r;
      opt.textContent = `ROI: ${r}`;
      roiSel.appendChild(opt);
    }
    roiSel.value = "20261105_afternoon_dinda";
  }

  const target = keepSourceId || (catalog.sources[0] && catalog.sources[0].id);
  if (target) {
    srcSel.value = target;
    selectSource(target);
  }
}

function updateModelDesc() {
  const m = state.models.find((x) => x.id === state.modelId);
  el("model-desc").textContent = m ? m.desc : "";
  const inputTagEl = el("val-input-tag");
  if (inputTagEl) {
    inputTagEl.textContent = (m && m.inputTag) ? m.inputTag : "–";
  }
}

async function uploadFile(file) {
  if (!file) return;
  if (state.staticMode && !state.liveApiOnline) {
    showError("Server backend live sedang offline. Nyalakan server lokal (`python app/video_parking_web.py`) atau VPS untuk mengunggah video/foto baru. Seluruh 14 rekaman & 11 model tetap siap dipakai.");
    return;
  }
  stopPlay();
  setLoading(true, `Mengunggah & ekstraksi ${file.name}…`);
  el("upload-label").textContent = `Mengunggah ${file.name}…`;
  showError(null);
  try {
    const resp = await fetch(`${state.apiBase}/api/upload`, {
      method: "POST",
      headers: apiHeaders({
        "Content-Type": "application/octet-stream",
        "X-Filename": encodeURIComponent(file.name),
        "X-Roi-Id": el("upload-roi").value,
      }),
      body: file,
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Upload gagal.");
    const catResp = await fetch(`${state.apiBase}/api/catalog`, { headers: apiHeaders() });
    const cat = await catResp.json();
    populateCatalog(cat, data.id);
    el("upload-label").textContent = `Berhasil: ${file.name} (${data.frameCount} frame)`;
  } catch (err) {
    showError(err.message);
    el("upload-label").textContent = "Pilih atau seret file MP4 / JPG";
  } finally {
    setLoading(false);
  }
}

function wireEvents() {
  el("source-select").addEventListener("change", (e) => selectSource(e.target.value));
  const barSel = el("source-bar-select");
  if (barSel) barSel.addEventListener("change", (e) => selectSource(e.target.value));
  el("model-select").addEventListener("change", (e) => selectModel(e.target.value));
  const modBarSel = el("model-bar-select");
  if (modBarSel) modBarSel.addEventListener("change", (e) => selectModel(e.target.value));

  for (const id of ["hero-open-asli", "nav-open-asli", "footer-open-asli"]) {
    const btn = el(id);
    if (btn) btn.addEventListener("click", openVideoAsliAndJump);
  }

  const liveBtn = el("hero-open-live");
  if (liveBtn) {
    liveBtn.addEventListener("click", () => {
      state.viewMode = "overlay";
      syncViewButtons();
      fetchFrame(state.frameIdx);
    });
  }

  // Interactive 01–06 Notched Accordion Model Cards (mouse + keyboard accessible)
  document.querySelectorAll(".m-card").forEach((card) => {
    card.setAttribute("tabindex", "0");
    card.setAttribute("role", "button");
    card.setAttribute("aria-expanded", card.classList.contains("is-active") ? "true" : "false");

    const activateCard = (jumpToStage) => {
      const mid = card.dataset.modelId;
      if (!mid) return;
      selectModel(mid);
      if (jumpToStage) {
        el("workspace").scrollIntoView({ behavior: "smooth", block: "start" });
      }
    };

    card.addEventListener("click", (e) => {
      activateCard(Boolean(e.target.closest(".row-use-btn")));
    });
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activateCard(false);
      }
    });
  });

  const toggleMatrixBtn = el("toggle-matrix-btn");
  const matrixDrawer = el("matrix-drawer");
  if (toggleMatrixBtn && matrixDrawer) {
    toggleMatrixBtn.addEventListener("click", () => {
      matrixDrawer.hidden = !matrixDrawer.hidden;
      const expanded = !matrixDrawer.hidden;
      toggleMatrixBtn.setAttribute("aria-expanded", expanded ? "true" : "false");
      const lbl = toggleMatrixBtn.querySelector("span");
      if (lbl) lbl.textContent = expanded ? "Tutup Tabel Lengkap" : "Lihat Tabel Lengkap";
    });
  }

  document.querySelectorAll(".audit-table tbody tr[data-model-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const mid = tr.dataset.modelId;
      if (!mid) return;
      selectModel(mid);
      el("workspace").scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  for (const btn of document.querySelectorAll(".seg-btn")) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      syncViewButtons();
      fetchFrame(state.frameIdx);
    });
  }

  for (const id of ["chk-free", "chk-road", "chk-lines", "chk-motor", "chk-roi", "chk-badges", "opacity-range"]) {
    el(id).addEventListener("change", () => fetchFrame(state.frameIdx));
  }

  el("btn-play").addEventListener("click", togglePlay);
  el("btn-prev").addEventListener("click", () => {
    stopPlay();
    state.frameIdx = (state.frameIdx - 1 + state.frameCount) % state.frameCount;
    el("timeline").value = String(state.frameIdx);
    fetchFrame(state.frameIdx);
  });
  el("btn-next").addEventListener("click", () => {
    stopPlay();
    state.frameIdx = (state.frameIdx + 1) % state.frameCount;
    el("timeline").value = String(state.frameIdx);
    fetchFrame(state.frameIdx);
  });

  el("timeline").addEventListener("input", (e) => {
    stopPlay();
    state.frameIdx = Number(e.target.value);
    fetchFrame(state.frameIdx);
  });

  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePlay();
    } else if (e.code === "ArrowRight") {
      el("btn-next").click();
    } else if (e.code === "ArrowLeft") {
      el("btn-prev").click();
    }
  });

  const inp = el("upload-input");
  inp.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) uploadFile(e.target.files[0]);
    inp.value = "";
  });

  const box = el("upload-box").querySelector(".upload-trigger");
  box.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      inp.click();
    }
  });
  box.addEventListener("dragover", (e) => {
    e.preventDefault();
    box.classList.add("dragover");
  });
  box.addEventListener("dragleave", () => box.classList.remove("dragover"));
  box.addEventListener("drop", (e) => {
    e.preventDefault();
    box.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
  });
}

async function probeLiveBackend(baseUrl) {
  if (!baseUrl) return null;
  const clean = baseUrl.replace(/\/+$/, "");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 4500);
  try {
    const resp = await fetch(`${clean}/api/catalog`, {
      signal: ctrl.signal,
      headers: { "ngrok-skip-browser-warning": "true" },
    });
    const ct = resp.headers.get("content-type") || "";
    if (resp.ok && ct.includes("application/json")) {
      const catalog = await resp.json();
      if (catalog && Array.isArray(catalog.models) && catalog.models.length > 0) {
        return { base: clean, catalog };
      }
    }
  } catch (err) {
    console.debug("Probe live backend gagal:", clean, err.message);
  } finally {
    clearTimeout(timer);
  }
  return null;
}

async function init() {
  wireEvents();
  try {
    const resp = await fetch("/api/catalog", {
      headers: { "ngrok-skip-browser-warning": "true" },
    });
    const ct = resp.headers.get("content-type") || "";
    if (resp.ok && ct.includes("application/json")) {
      const catalog = await resp.json();
      state.apiBase = "";
      state.liveApiOnline = true;
      state.staticMode = false;
      const lbl = el("upload-label");
      if (lbl) lbl.textContent = `Pilih atau seret file MP4 / JPG (Live · ${catalog.models.length} Model)`;
      populateCatalog(catalog);
      return;
    }
  } catch (apiErr) {
    console.debug("Backend same-origin /api/catalog tidak tersedia:", apiErr.message);
  }

  try {
    const urlApi = new URLSearchParams(window.location.search).get("api") || "";
    const [catResp, manResp, cfgResp] = await Promise.all([
      fetch("./static_data/catalog.json"),
      fetch("./static_data/manifest.json"),
      fetch("./static_data/api_config.json?ts=" + Date.now()).catch(() => null),
    ]);
    if (!catResp.ok || !manResp.ok) {
      throw new Error("API lokal maupun bundel statis tidak ditemukan.");
    }
    const staticCatalog = await catResp.json();
    state.staticManifest = await manResp.json();

    let remoteBase = urlApi.trim();
    if (!remoteBase && cfgResp && cfgResp.ok) {
      try {
        const cfg = await cfgResp.json();
        if (cfg && typeof cfg.liveApiBase === "string") {
          remoteBase = cfg.liveApiBase.trim();
        }
      } catch (_) {}
    }

    const liveHit = remoteBase ? await probeLiveBackend(remoteBase) : null;
    if (liveHit) {
      state.apiBase = liveHit.base;
      state.liveApiOnline = true;
      state.staticMode = false;
      document.body.classList.remove("is-static-mode");
      const note = el("static-ctrl-note");
      if (note) note.hidden = true;
      const inp = el("upload-input");
      if (inp) inp.disabled = false;
      const lbl = el("upload-label");
      if (lbl) lbl.textContent = `Pilih atau seret file MP4 / JPG (Live Backend · ${liveHit.catalog.models.length} Model)`;
      populateCatalog(liveHit.catalog);
      return;
    }

    state.staticMode = true;
    state.liveApiOnline = false;
    document.body.classList.add("is-static-mode");

    const note = el("static-ctrl-note");
    if (note) note.hidden = false;
    const lbl = el("upload-label");
    if (lbl) lbl.textContent = `Mode Statis · ${staticCatalog.sources.length} video & ${staticCatalog.models.length} model siap uji (backend upload offline)`;
    const inp = el("upload-input");
    if (inp) inp.disabled = true;

    populateCatalog(staticCatalog);
  } catch (err) {
    showError("Gagal memuat katalog video: " + err.message);
  }
}

document.addEventListener("DOMContentLoaded", init);
