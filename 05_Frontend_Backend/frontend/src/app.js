/**
 * Main UI controller for Atelier — Virtual Fitting Studio.
 */

import { api } from "./services/api.js";
import { BrowserVoiceListener } from "./services/voice.js";

const state = {
  session: null,
  catalogItems: [],
  catalogMap: new Map(),
  catalogTotal: 0,
  offset: 0,
  limit: 40,
  filters: {
    category: "All",
    clothingType: "All",
    color: "All",
    search: "",
    hdOnly: true,
  },
  streamActive: false,
  toastTimer: null,
};

const el = {
  shell: document.getElementById("appShell"),
  statusBadge: document.getElementById("statusBadge"),
  statusText: document.getElementById("statusText"),
  toastBar: document.getElementById("toastBar"),
  mirrorStream: document.getElementById("mirrorStream"),
  standbyOverlay: document.getElementById("standbyOverlay"),
  cameraBanner: document.getElementById("cameraBanner"),
  splitSliderWrap: document.getElementById("splitSliderWrap"),
  splitSlider: document.getElementById("splitSlider"),
  btnStartStop: document.getElementById("btnStartStop"),
  btnStartWebcamHero: document.getElementById("btnStartWebcamHero"),
  btnStartAdultHero: document.getElementById("btnStartAdultHero"),
  btnStartKidsHero: document.getElementById("btnStartKidsHero"),
  btnSnapshot: document.getElementById("btnSnapshot"),
  btnVoice: document.getElementById("btnVoice"),
  btnVoiceLabel: document.getElementById("btnVoiceLabel"),
  btnTelemetry: document.getElementById("btnTelemetry"),
  btnFullscreen: document.getElementById("btnFullscreen"),
  btnExitFullscreen: document.getElementById("btnExitFullscreen"),
  photoUploadInput: document.getElementById("photoUploadInput"),
  slotTop: document.getElementById("slotTop"),
  slotTopName: document.getElementById("slotTopName"),
  btnClearTop: document.getElementById("btnClearTop"),
  slotBottom: document.getElementById("slotBottom"),
  slotBottomName: document.getElementById("slotBottomName"),
  btnClearBottom: document.getElementById("btnClearBottom"),
  btnPrevItem: document.getElementById("btnPrevItem"),
  btnNextItem: document.getElementById("btnNextItem"),
  btnResetOutfit: document.getElementById("btnResetOutfit"),
  telemetryPanel: document.getElementById("telemetryPanel"),
  mFps: document.getElementById("mFps"),
  mLatency: document.getElementById("mLatency"),
  mDevice: document.getElementById("mDevice"),
  mVram: document.getElementById("mVram"),
  mPose: document.getElementById("mPose"),
  mStages: document.getElementById("mStages"),
  lookbookWrap: document.getElementById("lookbookWrap"),
  lookbookCount: document.getElementById("lookbookCount"),
  lookbookStrip: document.getElementById("lookbookStrip"),
  catalogCount: document.getElementById("catalogCount"),
  categoryTabs: document.getElementById("categoryTabs"),
  typePills: document.getElementById("typePills"),
  searchInput: document.getElementById("searchInput"),
  colorSelect: document.getElementById("colorSelect"),
  hdOnlyCheckbox: document.getElementById("hdOnlyCheckbox"),
  catalogGrid: document.getElementById("catalogGrid"),
  catalogFooter: document.getElementById("catalogFooter"),
  btnLoadMore: document.getElementById("btnLoadMore"),
};

function showToast(message) {
  if (!message) return;
  el.toastBar.textContent = message;
  el.toastBar.classList.remove("hidden");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.toastBar.classList.add("hidden"), 2800);
}

function attachStream(running) {
  if (running && !state.streamActive) {
    el.mirrorStream.src = `/api/stream/video?t=${Date.now()}`;
    el.mirrorStream.classList.remove("hidden");
    el.standbyOverlay.classList.add("hidden");
    state.streamActive = true;
  } else if (!running && state.streamActive) {
    el.mirrorStream.removeAttribute("src");
    el.mirrorStream.classList.add("hidden");
    el.standbyOverlay.classList.remove("hidden");
    state.streamActive = false;
  }
}

function renderSession(s) {
  if (!s) return;
  state.session = s;

  // Live stream visibility & status pill
  attachStream(Boolean(s.mirror_running));
  if (s.mirror_running) {
    el.statusBadge.className = "status-pill status-live";
    const srcMap = {
      webcam: "Live Camera",
      adult_photo: "Adult Studio",
      kids_photo: "Kids Studio",
      uploaded: "Uploaded Photo",
    };
    el.statusText.textContent = srcMap[s.source_mode] || "Live";
    el.btnStartStop.textContent = "Stop Mirror";
    el.btnStartStop.className = "btn btn-danger";
  } else {
    el.statusBadge.className = "status-pill status-idle";
    el.statusText.textContent = "Standby";
    el.btnStartStop.textContent = "Start Camera";
    el.btnStartStop.className = "btn btn-primary";
  }

  // Camera error notice
  if (s.camera_error) {
    el.cameraBanner.textContent = s.camera_error;
    el.cameraBanner.classList.remove("hidden");
  } else {
    el.cameraBanner.classList.add("hidden");
  }

  // Source, View, Render buttons
  document.querySelectorAll("[data-source]").forEach((b) => {
    b.classList.toggle("active", b.dataset.source === s.source_mode);
  });
  document.querySelectorAll("[data-view]").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === s.view_mode);
  });
  document.querySelectorAll("[data-render]").forEach((b) => {
    b.classList.toggle("active", b.dataset.render === s.render_mode);
  });

  // Split slider
  el.splitSliderWrap.classList.toggle("hidden", s.view_mode !== "split");
  el.splitSlider.value = String(Math.round((s.split_ratio ?? 0.5) * 100));

  // Fullscreen mirror
  el.shell.classList.toggle("fullscreen-mode", Boolean(s.fullscreen_mirror));

  // Active Outfit Slots (Top + Bottom)
  const topItem = s.top_id ? state.catalogMap.get(s.top_id) : null;
  const botItem = s.bottom_id ? state.catalogMap.get(s.bottom_id) : null;
  el.slotTop.classList.toggle("slot-active", Boolean(s.top_id));
  el.slotTopName.textContent = s.top_id ? (topItem ? topItem.product_name : s.top_id) : "None selected";
  el.btnClearTop.classList.toggle("hidden", !s.top_id);

  el.slotBottom.classList.toggle("slot-active", Boolean(s.bottom_id));
  el.slotBottomName.textContent = s.bottom_id ? (botItem ? botItem.product_name : s.bottom_id) : "None selected";
  el.btnClearBottom.classList.toggle("hidden", !s.bottom_id);

  // Highlight selected cards in catalog
  document.querySelectorAll(".garment-card").forEach((card) => {
    const pid = card.dataset.pid;
    card.classList.toggle("selected", pid === s.top_id || pid === s.bottom_id);
  });

  renderTelemetry(s);
}

function renderTelemetry(s) {
  if (!s) return;
  el.mFps.textContent = `${Number(s.live_fps || 0).toFixed(1)}`;
  el.mLatency.textContent = `${Math.round(s.total_latency_ms || 0)} ms`;
  el.mDevice.textContent = `${(s.device_used || "idle").toUpperCase()} ${(s.precision_used || "").toUpperCase()}`.trim();
  el.mVram.textContent = `${Number(s.peak_vram_mb || 0).toFixed(1)} MB`;
  el.mPose.textContent = s.person_detected ? "TRACKING" : "WAITING";
  const st = s.stage_timings_ms || {};
  el.mStages.textContent =
    st.cv_ms != null
      ? `CV ${Math.round(st.cv_ms)} · W ${Math.round(st.warp_ms || 0)} · AI ${Math.round(st.render_ai_ms || 0)}`
      : "--";
}

function renderCatalog(append = false) {
  if (!append) el.catalogGrid.innerHTML = "";

  el.catalogCount.textContent = `${state.catalogTotal} ${state.catalogTotal === 1 ? "piece" : "pieces"}`;

  if (state.catalogItems.length === 0) {
    el.catalogGrid.innerHTML = `<div class="empty-state">No garments match this filter. Try switching off "HD Studio" or resetting color.</div>`;
    el.catalogFooter.classList.add("hidden");
    return;
  }

  const startIdx = append ? el.catalogGrid.children.length : 0;
  const activeTop = state.session?.top_id;
  const activeBot = state.session?.bottom_id;

  const frag = document.createDocumentFragment();
  for (let i = startIdx; i < state.catalogItems.length; i++) {
    const item = state.catalogItems[i];
    const card = document.createElement("button");
    card.type = "button";
    card.className = `garment-card${item.product_id === activeTop || item.product_id === activeBot ? " selected" : ""}`;
    card.dataset.pid = item.product_id;

    card.innerHTML = `
      <div class="garment-thumb-wrap">
        <div class="garment-badges">
          ${item.is_hd ? '<span class="badge badge-hd">HD</span>' : ""}
          <span class="badge">${item.clothing_type}</span>
        </div>
        <img class="garment-thumb" loading="lazy" src="${item.image_url}" alt="${item.product_name}" />
      </div>
      <div class="garment-info">
        <div class="garment-name">${item.product_name}</div>
        <div class="garment-meta">
          <span>${item.target_category}</span>
          <span>${item.color || item.article_type}</span>
        </div>
      </div>
    `;
    card.addEventListener("click", () => handleGarmentClick(item));
    frag.appendChild(card);
  }
  el.catalogGrid.appendChild(frag);
  el.catalogFooter.classList.toggle("hidden", state.catalogItems.length >= state.catalogTotal);
}

async function loadFilters() {
  try {
    const f = await api.getFilters(state.filters.hdOnly);
    const prevColor = state.filters.color;
    el.colorSelect.innerHTML = `<option value="All">All Colors</option>`;
    for (const c of f.colors) {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = `${c.name} (${c.count})`;
      el.colorSelect.appendChild(opt);
    }
    el.colorSelect.value = [...el.colorSelect.options].some((o) => o.value === prevColor) ? prevColor : "All";
    state.filters.color = el.colorSelect.value;
  } catch (err) {
    showToast(`Filters unavailable: ${err.message}`);
  }
}

async function loadCatalog(append = false) {
  if (!append) state.offset = 0;
  try {
    const res = await api.getCatalog({
      category: state.filters.category,
      clothingType: state.filters.clothingType,
      color: state.filters.color,
      search: state.filters.search,
      hdOnly: state.filters.hdOnly,
      limit: state.limit,
      offset: state.offset,
    });
    state.catalogTotal = res.total;
    if (append) {
      state.catalogItems = [...state.catalogItems, ...res.items];
    } else {
      state.catalogItems = res.items;
    }
    for (const it of res.items) state.catalogMap.set(it.product_id, it);
    renderCatalog(append);
  } catch (err) {
    showToast(`Catalog error: ${err.message}`);
  }
}

async function syncFilterContextToBackend() {
  try {
    await api.updateView({
      filter_category: state.filters.category,
      filter_clothing_type: state.filters.clothingType,
      filter_color: state.filters.color,
      filter_hd_only: state.filters.hdOnly,
    });
  } catch {
    // non-fatal
  }
}

async function handleGarmentClick(item) {
  try {
    const updated = await api.selectGarment({ product_id: item.product_id });
    renderSession(updated);
    // If mirror is still in standby, immediately preview on Adult/Kids studio model or start camera
    if (!updated.mirror_running) {
      const autoSrc = item.target_category === "Boys" || item.target_category === "Girls" ? "kids_photo" : "adult_photo";
      const started = await api.startMirror(autoSrc);
      renderSession(started);
    }
  } catch (err) {
    showToast(`Could not wear item: ${err.message}`);
  }
}

async function refreshLookbook() {
  try {
    const res = await api.listSnapshots();
    const list = res.snapshots || [];
    el.lookbookWrap.classList.toggle("hidden", list.length === 0);
    el.lookbookCount.textContent = `${list.length}`;
    el.lookbookStrip.innerHTML = "";
    for (const s of list) {
      const a = document.createElement("a");
      a.href = s.url;
      a.target = "_blank";
      a.rel = "noopener";
      a.innerHTML = `<img class="lookbook-thumb" src="${s.url}" alt="${s.filename}" />`;
      el.lookbookStrip.appendChild(a);
    }
  } catch {
    // ignore
  }
}

// ---- Wire Controls ----
function bindEvents(wsClient) {
  el.btnStartWebcamHero.addEventListener("click", async () => renderSession(await api.startMirror("webcam")));
  el.btnStartAdultHero.addEventListener("click", async () => renderSession(await api.startMirror("adult_photo")));
  el.btnStartKidsHero.addEventListener("click", async () => renderSession(await api.startMirror("kids_photo")));

  el.btnStartStop.addEventListener("click", async () => {
    if (state.session?.mirror_running) {
      renderSession(await api.stopMirror());
    } else {
      renderSession(await api.startMirror(state.session?.source_mode || "webcam"));
    }
  });

  document.querySelectorAll("[data-source]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      renderSession(await api.startMirror(btn.dataset.source));
    });
  });

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      renderSession(await api.updateView({ view_mode: btn.dataset.view }));
    });
  });

  document.querySelectorAll("[data-render]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      renderSession(await api.updateView({ render_mode: btn.dataset.render }));
    });
  });

  let splitTimer = null;
  el.splitSlider.addEventListener("input", () => {
    const ratio = Number(el.splitSlider.value) / 100.0;
    clearTimeout(splitTimer);
    splitTimer = setTimeout(() => {
      wsClient.send({ type: "split", split_ratio: ratio });
    }, 45);
  });

  el.photoUploadInput.addEventListener("change", async (evt) => {
    const file = evt.target.files?.[0];
    if (!file) return;
    try {
      showToast("Preparing uploaded photo...");
      const s = await api.uploadPhoto(file);
      renderSession(s);
      showToast("Photo loaded into Virtual Mirror.");
    } catch (err) {
      showToast(`Upload failed: ${err.message}`);
    } finally {
      evt.target.value = "";
    }
  });

  el.btnSnapshot.addEventListener("click", async () => {
    try {
      await api.captureSnapshot();
      await refreshLookbook();
      showToast("Saved lookbook snapshot.");
    } catch (err) {
      showToast(`Snapshot failed: ${err.message}`);
    }
  });

  el.btnClearTop.addEventListener("click", async () => renderSession(await api.selectGarment({ clear_slot: "top" })));
  el.btnClearBottom.addEventListener("click", async () => renderSession(await api.selectGarment({ clear_slot: "bottom" })));
  el.btnPrevItem.addEventListener("click", async () => renderSession(await api.prevGarment()));
  el.btnNextItem.addEventListener("click", async () => renderSession(await api.nextGarment()));
  el.btnResetOutfit.addEventListener("click", async () => renderSession(await api.resetOutfit()));

  el.btnTelemetry.addEventListener("click", () => {
    el.telemetryPanel.classList.toggle("hidden");
  });

  el.btnFullscreen.addEventListener("click", async () => {
    renderSession(await api.updateView({ fullscreen_mirror: !state.session?.fullscreen_mirror }));
  });

  el.btnExitFullscreen.addEventListener("click", async () => {
    renderSession(await api.updateView({ fullscreen_mirror: false }));
  });

  // Catalog Filters
  el.categoryTabs.addEventListener("click", async (evt) => {
    const btn = evt.target.closest("[data-cat]");
    if (!btn) return;
    el.categoryTabs.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.filters.category = btn.dataset.cat;
    await Promise.all([loadCatalog(false), syncFilterContextToBackend()]);
  });

  el.typePills.addEventListener("click", async (evt) => {
    const btn = evt.target.closest("[data-type]");
    if (!btn) return;
    el.typePills.querySelectorAll(".pill-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.filters.clothingType = btn.dataset.type;
    await Promise.all([loadCatalog(false), syncFilterContextToBackend()]);
  });

  el.colorSelect.addEventListener("change", async () => {
    state.filters.color = el.colorSelect.value;
    await Promise.all([loadCatalog(false), syncFilterContextToBackend()]);
  });

  let searchDebounce = null;
  el.searchInput.addEventListener("input", () => {
    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(() => {
      state.filters.search = el.searchInput.value;
      loadCatalog(false);
    }, 180);
  });

  el.hdOnlyCheckbox.addEventListener("change", async () => {
    state.filters.hdOnly = el.hdOnlyCheckbox.checked;
    await loadFilters();
    await Promise.all([loadCatalog(false), syncFilterContextToBackend()]);
  });

  el.btnLoadMore.addEventListener("click", () => {
    state.offset += state.limit;
    loadCatalog(true);
  });

  // Voice Control (Hands-Free Mic)
  const voice = new BrowserVoiceListener({
    onTranscript: async (transcript) => {
      try {
        const res = await api.sendVoiceCommand(transcript);
        renderSession(res.state);
        showToast(`Voice "${transcript}" — ${res.voice_action.message}`);
        if (res.snapshot) await refreshLookbook();
      } catch (err) {
        showToast(`Voice error: ${err.message}`);
      }
    },
    onStatusChange: (listening) => {
      el.btnVoice.classList.toggle("active-voice", listening);
      el.btnVoiceLabel.textContent = listening ? "Listening" : "Voice";
    },
    onError: (msg) => showToast(msg),
  });

  el.btnVoice.addEventListener("click", () => voice.toggle());

  // ESC exits Full Mirror cleanly
  window.addEventListener("keydown", async (evt) => {
    if (evt.key === "Escape" && state.session?.fullscreen_mirror) {
      renderSession(await api.updateView({ fullscreen_mirror: false }));
    }
  });
}

// ---- Boot ----
async function init() {
  const wsClient = api.connectWebSocket({
    onState: (s) => renderSession(s),
    onTelemetry: (s) => renderTelemetry(s),
    onVoice: (payload) => {
      if (payload?.state) renderSession(payload.state);
      if (payload?.voice_action?.message) showToast(payload.voice_action.message);
    },
    onSnapshot: () => refreshLookbook(),
  });

  bindEvents(wsClient);

  await Promise.all([loadFilters(), loadCatalog(false), refreshLookbook()]);
  const initialStatus = await api.getStatus();
  renderSession(initialStatus);
}

init().catch((err) => showToast(`Initialization error: ${err.message}`));
