/**
 * REST and WebSocket communication service for Atelier Virtual Fitting Studio.
 */

async function requestJSON(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  getStatus: () => requestJSON("/api/status"),

  getCatalog: ({ category = "All", clothingType = "All", color = "All", search = "", hdOnly = true, limit = 60, offset = 0 } = {}) => {
    const params = new URLSearchParams({
      hd_only: String(Boolean(hdOnly)),
      limit: String(limit),
      offset: String(offset),
    });
    if (category && category !== "All") params.set("category", category);
    if (clothingType && clothingType !== "All") params.set("clothing_type", clothingType);
    if (color && color !== "All") params.set("color", color);
    if (search && search.trim()) params.set("search", search.trim());
    return requestJSON(`/api/catalog?${params.toString()}`);
  },

  getFilters: (hdOnly = false) => requestJSON(`/api/catalog/filters?hd_only=${String(Boolean(hdOnly))}`),

  startMirror: (sourceMode = "webcam") =>
    requestJSON("/api/session/start", { method: "POST", body: JSON.stringify({ source_mode: sourceMode }) }),

  stopMirror: () => requestJSON("/api/session/stop", { method: "POST" }),

  selectGarment: (payload) =>
    requestJSON("/api/session/select", { method: "POST", body: JSON.stringify(payload) }),

  nextGarment: () => requestJSON("/api/session/next", { method: "POST" }),

  prevGarment: () => requestJSON("/api/session/prev", { method: "POST" }),

  updateView: (payload) =>
    requestJSON("/api/session/view", { method: "POST", body: JSON.stringify(payload) }),

  resetOutfit: () => requestJSON("/api/session/reset", { method: "POST" }),

  captureSnapshot: () => requestJSON("/api/session/snapshot", { method: "POST" }),

  listSnapshots: () => requestJSON("/api/snapshots"),

  sendVoiceCommand: (transcript) =>
    requestJSON("/api/voice/command", { method: "POST", body: JSON.stringify({ transcript }) }),

  uploadPhoto: async (file) => {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/tryon/upload", { method: "POST", body: form });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        detail = (await res.json()).detail || detail;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }
    return res.json();
  },

  connectWebSocket: ({ onState, onTelemetry, onVoice, onSnapshot }) => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    let ws = null;
    let closedByUser = false;

    const connect = () => {
      ws = new WebSocket(`${proto}://${window.location.host}/ws/session`);
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "state" && onState) onState(msg.payload);
          else if (msg.type === "telemetry" && onTelemetry) onTelemetry(msg.payload);
          else if (msg.type === "voice" && onVoice) onVoice(msg.payload);
          else if (msg.type === "snapshot" && onSnapshot) onSnapshot(msg.payload);
        } catch {
          // ignore malformed messages
        }
      };
      ws.onclose = () => {
        if (!closedByUser) setTimeout(connect, 1800);
      };
    };

    connect();
    return {
      send: (obj) => {
        if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
      },
      close: () => {
        closedByUser = true;
        if (ws) ws.close();
      },
    };
  },
};
