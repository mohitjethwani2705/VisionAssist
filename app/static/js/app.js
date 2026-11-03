/* VisionAssist front-end. Plain JavaScript, no build step. */
(() => {
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const el = {
  history: $("#history"), histCount: $("#hist-count"), export: $("#btn-export"),
  body: document.body, banner: $("#banner"),
  pillModel: $("#pill-model"), pillModelText: $("#pill-model-text"), pillJob: $("#pill-job"), pillJobText: $("#pill-job-text"),
  drop: $("#drop"), preview: $("#preview"), img: $("#pv-img"), video: $("#pv-video"), hold: $("#hold"), chipOn: $("#chip-on"),
  scan: $("#scanbar"), upErr: $("#upload-error"), file: $("#file"), fileMeta: $("#file-meta"),
  progress: $("#progress"), progFill: $("#progress-fill"), progText: $("#progress-text"),
  analyze: $("#btn-analyze"), pause: $("#btn-pause"), stop: $("#btn-stop"), clear: $("#btn-clear"),
  interval: $("#interval"), fieldInterval: $("#field-interval"),
  sampleImg: $("#btn-sample-image"), sampleVid: $("#btn-sample-video"),
  optHold: $("#opt-hold"), optPauseVid: $("#opt-pausevid"),
  liveEmpty: $("#live-empty"), liveText: $("#live-text"), liveState: $("#live-state"), liveMeta: $("#live-meta"), sr: $("#sr-live"),
  stInf: $("#st-inf"), stTtft: $("#st-ttft"), stAvg: $("#st-avg"), stVt: $("#st-vt"),
  ttsPlay: $("#tts-play"), ttsPause: $("#tts-pause"), ttsResume: $("#tts-resume"), ttsStop: $("#tts-stop"), ttsStatus: $("#tts-status"), ttsHint: $("#tts-hint"),
  auto: $("#auto-narrate"), speed: $("#speed"), volume: $("#volume"), outSpeed: $("#out-speed"), outVolume: $("#out-volume"),
  voice: $("#voice"), announce: $("#announce-time"),
  contrast: $("#btn-contrast"), fontUp: $("#btn-font-up"), fontDown: $("#btn-font-down"), keys: $("#btn-keys"), keysDlg: $("#keys"),
  liveLive: $("#live-box"), audio: $("#tts-audio"),
};

const FONT_STEPS = [14, 16, 18, 21, 24];
const MODES = ["blind", "deaf"];
const MODE_DEFAULTS = {
  blind: { auto: true,  announce: true },    // audio first
  deaf:  { auto: false, announce: false },   // text first, large captions, no automatic speech
};
const DEFAULTS = { mode: "blind", speed: 1, volume: 1, voice: "", contrast: false, font: 1, interval: 3, hold: true, pauseVid: true, auto: true, announce: true };
function loadSettings() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("va.settings") || "{}") || {}; } catch { saved = {}; }
  const cfg = { ...DEFAULTS, ...saved };
  if (!MODES.includes(cfg.mode)) {             // the old "combined" mode (or anything unknown) becomes Blind
    cfg.mode = "blind"; cfg.auto = true; cfg.announce = true;
  }
  return cfg;
}

const S = {
  cfg: loadSettings(),
  model: { state: "loading" }, limits: { image_mb: 15, video_mb: 200, min_interval: .5, max_interval: 60 },
  file: null, kind: null, url: null,
  job: null, es: null, jobState: "idle",
  results: [], partial: null, shown: null, pinned: false,
  inferSum: 0, heldByAnalysis: false, videoWasPlaying: false, latestT: -1,
};
const save = () => localStorage.setItem("va.settings", JSON.stringify(S.cfg));

/* ------------------------------------------------------------ utils */
const fmtT = (t) => {
  const m = Math.floor(t / 60), s = t - m * 60;
  const sec = Number.isInteger(s) ? String(s).padStart(2, "0") : s.toFixed(1).padStart(4, "0");
  return `${m}:${sec}`;
};
const fmtMs = (ms) => (ms == null ? "–" : ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : Math.round(ms) + " ms");
const speakTime = (t) => { const m = Math.floor(t / 60), s = Math.round(t % 60); return m ? `${m} minute${m > 1 ? "s" : ""} ${s} seconds.` : `${s} seconds.`; };
const isActive = () => S.jobState === "running" || S.jobState === "paused" || S.jobState === "queued";

function showBanner(html, kind = "") {
  el.banner.className = "banner " + kind; el.banner.innerHTML = html; el.banner.hidden = false;
}
function hideBanner() { el.banner.hidden = true; }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
async function api(path, opts) {
  let r;
  try { r = await fetch(path, opts); } catch { throw new Error("Cannot reach the VisionAssist server. Is it still running?"); }
  let data = null;
  try { data = await r.json(); } catch { /* not json */ }
  if (!r.ok) throw Object.assign(new Error(data?.error?.message || `Request failed (${r.status})`), { code: data?.error?.code });
  return data;
}

/* ------------------------------------------------------------ model status */
let pollTimer;
async function pollStatus() {
  try {
    const d = await api("/api/status");
    S.limits = d.limits; setServerTts(d.tts);
    const m = d.model; const prev = S.model.state; S.model = m;
    el.pillModel.dataset.s = m.state === "ready" ? "ready" : m.state === "error" ? "error" : "loading";
    if (m.state === "ready") {
      el.pillModelText.textContent = `FastVLM ready${m.busy ? " · thinking" : ""}`;
      if (prev !== "ready") hideBanner();
    } else if (m.state === "error") {
      el.pillModelText.textContent = "Model error";
      showBanner(`<b>The FastVLM model could not be loaded.</b>${esc(m.error)}${m.hint ? `<br>${esc(m.hint)}` : ""}<br>VisionAssist will not guess or use a cloud model instead.`);
    } else {
      el.pillModelText.textContent = "Loading model…";
    }
    updateControls();
  } catch (e) {
    el.pillModel.dataset.s = "error"; el.pillModelText.textContent = "Server offline";
  }
  clearTimeout(pollTimer);
  pollTimer = setTimeout(pollStatus, S.model.state === "ready" ? 4000 : 1000);
}

/* ------------------------------------------------------------ pills & controls */
function renderJobPill() {
  const map = { idle: ["idle", "Ready"], queued: ["running", "Processing"], running: ["running", "Processing"], paused: ["paused", "Paused"], completed: ["completed", "Completed"], stopped: ["stopped", "Stopped"], error: ["error", "Error"] };
  const [s, t] = map[S.jobState] || map.idle;
  el.pillJob.dataset.s = s; el.pillJobText.textContent = t;
}
function updateControls() {
  const ready = S.model.state === "ready", active = isActive();
  el.analyze.disabled = !(S.file && ready && !active);
  const span = el.analyze.querySelector("span");
  span.textContent = S.jobState === "completed" || S.jobState === "stopped" ? "Analyze again" : "Analyze";
  el.analyze.title = !ready ? "Waiting for the model to finish loading" : "";
  el.pause.disabled = !(S.jobState === "running" || S.jobState === "paused") || S.kind === "image";
  el.pause.querySelector("span").textContent = S.jobState === "paused" ? "Resume analysis" : "Pause analysis";
  el.pause.querySelector("use").setAttribute("href", S.jobState === "paused" ? "#i-play" : "#i-pause");
  el.stop.disabled = !active;
  el.clear.disabled = !(S.file || S.results.length);
  el.export.disabled = !S.results.length;
  el.interval.disabled = active || S.kind === "image";
  el.fieldInterval.style.opacity = S.kind === "image" ? .5 : 1;
  el.sampleImg.disabled = el.sampleVid.disabled = active || !ready;
  el.scan.hidden = S.jobState !== "running";
  el.optHold.closest("label").hidden = el.optPauseVid.closest("label").hidden = S.kind === "image";
  renderJobPill();
}

/* ------------------------------------------------------------ file handling */
function showUploadError(msg) {
  el.upErr.hidden = !msg; el.upErr.innerHTML = msg ? `<svg class="ic"><use href="#i-alert"/></svg><span>${esc(msg)}</span>` : "";
}
function validateFile(f) {
  const ext = (f.name.split(".").pop() || "").toLowerCase();
  if (!["jpg", "jpeg", "png", "mp4"].includes(ext)) return `“${f.name}” is not supported. Please choose a JPG, JPEG, PNG or MP4 file.`;
  const mb = f.size / 1048576, lim = ext === "mp4" ? S.limits.video_mb : S.limits.image_mb;
  if (mb > lim) return `“${f.name}” is ${mb.toFixed(0)} MB. The limit is ${lim} MB.`;
  if (!f.size) return "That file is empty.";
  return null;
}
async function setFile(f, { keepResults = false } = {}) {
  showUploadError(null);
  const bad = validateFile(f);
  if (bad) { showUploadError(bad); return false; }
  if (isActive()) await stopJob();
  clearResults();
  if (S.url) URL.revokeObjectURL(S.url);
  S.file = f; S.url = URL.createObjectURL(f);
  S.kind = /\.mp4$/i.test(f.name) ? "video" : "image";
  el.drop.hidden = true; el.preview.hidden = false;
  el.img.hidden = S.kind !== "image"; el.video.hidden = S.kind !== "video";
  if (S.kind === "image") { el.img.src = S.url; el.img.alt = `Preview of ${f.name}`; el.video.removeAttribute("src"); }
  else { el.video.src = S.url; el.video.currentTime = 0; el.img.removeAttribute("src"); }
  el.fileMeta.textContent = `${f.name} · ${(f.size / 1048576).toFixed(1)} MB`;
  S.jobState = "idle"; updateControls();
  return true;
}
function clearAll() {
  if (S.job) { fetch(`/api/jobs/${S.job}`, { method: "DELETE" }).catch(() => {}); }
  closeES(); S.job = null; S.jobState = "idle";
  clearResults();
  if (S.url) URL.revokeObjectURL(S.url);
  S.file = S.url = S.kind = null;
  el.video.pause(); el.video.removeAttribute("src"); el.video.load(); el.img.removeAttribute("src");
  el.preview.hidden = true; el.drop.hidden = false; el.hold.hidden = true; el.chipOn.hidden = true;
  el.fileMeta.textContent = "JPG, PNG or MP4"; el.file.value = ""; showUploadError(null);
  ttsStop(); updateControls();
}
function clearResults() {
  S.results = []; S.partial = null; S.shown = null; S.pinned = false; S.inferSum = 0; S.latestT = -1; S.heldByAnalysis = false;
  el.history.innerHTML = ""; el.histCount.textContent = "0";
  el.liveText.hidden = true; el.liveText.textContent = ""; el.liveState.hidden = true; el.liveEmpty.hidden = false;
  el.liveMeta.textContent = ""; el.sr.textContent = "";
  for (const e of [el.stInf, el.stTtft, el.stAvg, el.stVt]) e.textContent = "–";
  el.progress.hidden = true; el.progFill.style.width = "0"; el.progText.textContent = "0 of 0 frames"; el.hold.hidden = true; el.chipOn.hidden = true;
  S.jobState = S.jobState === "idle" ? "idle" : S.jobState;
}
async function loadSample(kind) {
  const list = await api("/api/samples");
  const s = list.find((x) => x.kind === kind);
  const r = await fetch(s.url);
  if (!r.ok) throw new Error("The sample file is missing from this install.");
  const blob = await r.blob();
  const f = new File([blob], s.filename, { type: blob.type });
  if (await setFile(f)) startAnalysis({ announced: true });
}

/* ------------------------------------------------------------ analysis */
async function startAnalysis(opts = {}) {
  if (!S.file || S.model.state !== "ready" || isActive()) return;
  showUploadError(null); hideBanner();
  if (S.jobState !== "idle") clearResults();
  const iv = Math.min(S.limits.max_interval, Math.max(S.limits.min_interval, parseFloat(el.interval.value) || S.cfg.interval));
  el.interval.value = iv; S.cfg.interval = iv; save();
  const fd = new FormData(); fd.append("file", S.file); fd.append("interval", iv);
  unlockSpeech();
  beginNarration(opts);
  S.jobState = "queued"; updateControls();
  el.liveEmpty.hidden = true; setLiveState("Sending to FastVLM…");
  try {
    const job = await api("/api/jobs", { method: "POST", body: fd });
    S.job = job.id; S.jobState = "running";
    S.progressTotal = job.total;
    if (S.kind === "video") { el.video.pause(); el.video.currentTime = 0; S.heldByAnalysis = true; el.hold.hidden = false; }
    openES(job.id); updateControls();
  } catch (e) {
    S.jobState = "idle"; el.liveEmpty.hidden = !!S.results.length; el.liveState.hidden = true;
    if (e.code === "model_error" || e.code === "model_loading") showBanner(`<b>${esc(e.message)}</b>`); else showUploadError(e.message);
    updateControls();
  }
}
function openES(id) {
  closeES();
  const es = new EventSource(`/api/jobs/${id}/events`); S.es = es;
  es.addEventListener("status", (e) => onStatus(JSON.parse(e.data)));
  es.addEventListener("partial", (e) => onPartial(JSON.parse(e.data)));
  es.addEventListener("result", (e) => onResult(JSON.parse(e.data)));
  es.addEventListener("error", (e) => { if (e.data) { const d = JSON.parse(e.data); showUploadError(d.message); if (d.fatal) { S.jobState = "error"; updateControls(); } } });
  es.addEventListener("done", () => { closeES(); });
  es.onerror = () => { if (es.readyState === EventSource.CLOSED && isActive()) { showUploadError("Lost connection to the server."); } };
}
function closeES() { if (S.es) { S.es.close(); S.es = null; } }
async function post(path) { try { return await api(path, { method: "POST" }); } catch (e) { showUploadError(e.message); } }
async function stopJob() { if (S.job) await post(`/api/jobs/${S.job}/stop`); }

function onStatus(d) {
  S.jobState = d.state; S.progressTotal = d.total;
  if (d.state === "paused" && S.kind === "video" && S.cfg.pauseVid && !el.video.paused) { S.videoWasPlaying = true; el.video.pause(); }
  if (d.state === "running" && S.videoWasPlaying && S.cfg.pauseVid) { S.videoWasPlaying = false; el.video.play().catch(() => {}); }
  renderProgress(d.processed, d.total);
  if (d.state === "completed" || d.state === "stopped" || d.state === "error") {
    S.heldByAnalysis = false; el.hold.hidden = true; el.chipOn.hidden = true;
    el.liveText.classList.remove("streaming");
    if (d.state === "stopped") setLiveState("Analysis stopped.");
    else if (d.state === "completed") {
      const n = S.results.length;
      setLiveState(S.kind === "video" ? `Finished: ${n} descriptions. Press play to watch with captions.` : "");
      if (S.kind === "video" && el.video.paused) { /* leave the player where the user left it */ }
    }
  } else if (d.state === "paused") setLiveState("Analysis paused. The frame in progress will finish.");
  updateControls();
}
function renderProgress(done, total) {
  if (S.kind !== "video") { el.progress.hidden = true; return; }
  el.progress.hidden = false;
  el.progFill.style.width = total ? `${Math.min(100, (done / total) * 100)}%` : "0";
  el.progText.textContent = `${done} of ${total} frames`;
}
function setLiveState(t) { el.liveState.textContent = t; el.liveState.hidden = !t; }

function followPlayhead() { return S.kind === "video" && S.cfg.hold; }

function onPartial(p) {
  S.partial = p;
  narratePartial(p);
  el.chipOn.hidden = S.kind !== "video"; el.chipOn.textContent = `Analysing ${fmtT(p.t)}`;
  // Show the streaming text unless the playhead is still on an earlier, finished description.
  const behind = followPlayhead() && !el.video.paused && el.video.currentTime + 0.4 < p.t && S.results.length;
  if (!behind) showText(p.text, { streaming: true, t: p.t });
}
function onResult(r) {
  S.results.push(r); S.partial = null; S.inferSum += r.inference_ms; S.latestT = Math.max(S.latestT, r.t);
  addHistory(r);
  el.stInf.textContent = fmtMs(r.inference_ms); el.stTtft.textContent = fmtMs(r.ttft_ms);
  el.stAvg.textContent = fmtMs(S.inferSum / S.results.length); el.stVt.textContent = r.visual_tokens;
  el.histCount.textContent = S.results.length;
  renderProgress(r.processed, r.total);
  el.sr.textContent = el.auto.checked ? "" : `${S.kind === "video" ? "At " + fmtT(r.t) + ". " : ""}${r.text}`;
  const behind = followPlayhead() && !el.video.paused && el.video.currentTime + 0.4 < r.t;
  if (!behind && !S.pinned) showResult(r);
  narrateFinal(r);
  // Let the video run up to the next undescribed point.
  if (S.kind === "video" && S.heldByAnalysis && S.cfg.hold && S.jobState === "running" && !S.userPaused) {
    el.hold.hidden = true; el.video.play().catch(() => {}); S.heldByAnalysis = false;
  }
  hint();
  updateControls();
}
function hint() {
  if (S.kind === "video" && S.results.length) {
    const avg = S.inferSum / S.results.length / 1000;
    el.fieldInterval.title = `For videos: one frame is sent to FastVLM every N seconds. Each frame currently takes ${avg.toFixed(1)} s on this computer.`;
  }
}
function showResult(r) {
  S.shown = r.index;
  showText(r.text, { streaming: false, t: r.t });
  el.liveMeta.innerHTML = `${S.kind === "video" ? `<span class="live-meta-time">${fmtT(r.t)}</span> · ` : ""}${fmtMs(r.inference_ms)} to describe`;
  setLiveState(S.jobState === "running" && S.kind === "video" ? "Analysing the next frame…" : "");
  document.querySelectorAll(".h-item").forEach((li) => li.classList.toggle("current", +li.dataset.i === r.index));
}
function showText(text, { streaming, t }) {
  el.liveEmpty.hidden = true; el.liveText.hidden = false; el.liveText.textContent = text;
  el.liveText.classList.toggle("streaming", !!streaming);
  if (streaming) { el.liveMeta.innerHTML = `${S.kind === "video" ? `<span class="live-meta-time">${fmtT(t)}</span> · ` : ""}describing…`; setLiveState(""); }
}

/* ------------------------------------------------------------ history */
function addHistory(r) {
  const li = document.createElement("li"); li.className = "h-item"; li.dataset.i = r.index;
  const thumb = `/api/jobs/${S.job}/thumb/${r.index}`;
  li.innerHTML = `<img class="h-thumb" alt="" loading="lazy" src="${thumb}">
    <div class="h-body"><div class="h-top">
      <button class="h-time" type="button" aria-label="${S.kind === "video" ? "Jump to " + fmtT(r.t) : "Show this description"}">${S.kind === "video" ? fmtT(r.t) : "Image"}</button>
      <span class="h-ms">${fmtMs(r.inference_ms)}</span></div>
      <p class="h-text"></p></div>`;
  li.querySelector(".h-text").textContent = r.text;
  li.querySelector(".h-time").addEventListener("click", () => seekTo(r));
  el.history.append(li);
  li.scrollIntoView({ block: "nearest" });
}
function seekTo(r) {
  S.pinned = true;
  showResult(r);
  if (S.kind === "video" && S.url) { el.video.currentTime = r.t; }
  setTimeout(() => { S.pinned = false; }, 1500);
}
el.export.addEventListener("click", () => {
  const lines = S.results.slice().sort((a, b) => a.index - b.index).map((r) => `[${S.kind === "video" ? fmtT(r.t) : "image"}] ${r.text}`);
  const blob = new Blob([`VisionAssist transcript – ${S.file?.name || ""}\n\n` + lines.join("\n\n") + "\n"], { type: "text/plain" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = (S.file?.name || "visionassist").replace(/\.[^.]+$/, "") + "-transcript.txt"; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
});

/* ------------------------------------------------------------ video sync */
el.video.addEventListener("timeupdate", () => {
  if (S.kind !== "video" || !S.results.length) return;
  const t = el.video.currentTime;
  // Hold playback at the point the model has described so far.
  if (S.cfg.hold && S.jobState === "running" && !el.video.paused && !el.video.seeking) {
    const iv = parseFloat(el.interval.value) || 3;
    if (t >= S.latestT + iv - 0.05) { el.video.pause(); S.heldByAnalysis = true; el.hold.hidden = false; return; }
  }
  if (S.cfg.hold && !el.video.paused && !S.partialBlocks) {
    const cur = [...S.results].filter((r) => r.t <= t + 0.05).sort((a, b) => b.t - a.t)[0];
    if (cur && cur.index !== S.shown && !S.pinned) showResult(cur);
  }
});
el.video.addEventListener("seeked", () => {
  if (S.kind !== "video" || !S.results.length) return;
  const cur = [...S.results].filter((r) => r.t <= el.video.currentTime + 0.05).sort((a, b) => b.t - a.t)[0];
  if (cur) { S.pinned = false; showResult(cur); }
});
el.video.addEventListener("play", () => { S.userPaused = false; if (S.heldByAnalysis) { S.heldByAnalysis = false; el.hold.hidden = true; } });
el.video.addEventListener("pause", () => { if (!S.heldByAnalysis && !el.video.ended) S.userPaused = true; });

/* ------------------------------------------------------------ narration */
/* Two ways to speak, same queue and same controls:
   1. "server" (preferred): POST /api/tts -> a WAV made by this computer's own speech engine (Windows SAPI), played through ONE
      <audio> element that is unlocked by a silent clip during the Analyze click. Browsers keep allowing play() on an element that a
      click has already started, so the description can be spoken 25-50 s later with no further click.
   2. "web": the browser's speechSynthesis, used if the server has no speech engine or it fails.
   Descriptions are spoken sentence by sentence while they are still being typed. */
const synth = "speechSynthesis" in window ? window.speechSynthesis : null;
const A = el.audio;
const SILENT_WAV = "data:audio/wav;base64,UklGRqQMAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YYAMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==";
const T = { engine: "web", server: false, serverBroken: false, fails: 0, statusSeen: false, voiceSet: "",
  q: [], cur: null, curKind: null, held: null, speaking: false, paused: false, blocked: false, gen: 0,
  audioUnlocked: false, unlockedAt: 0, watchdog: 0 };
const F = { index: null, spoken: 0, first: true, t: 0 };        // sentence cursor for the description being streamed
const keepRefs = new Set();            // Chrome can garbage-collect a playing utterance and never fire onend
const vlog = (...a) => console.info("[VisionAssist narration]", ...a);
const ANALYZING = "Analyzing, please wait.";
const isEnglish = (lang) => /^en([-_]|$)/i.test(lang || "");

/* ---- voices (English only: descriptions are always English) */
function fillVoices(items) {
  const sel = el.voice; const keep = S.cfg.voice || sel.value;
  sel.innerHTML = ""; sel.add(new Option("System default (English)", ""));
  items.forEach((v) => sel.add(new Option(v.label, v.value)));
  sel.value = keep && [...sel.options].some((o) => o.value === keep) ? keep : "";
}
function loadWebVoices() {
  if (!synth) { fillVoices([]); return; }
  const list = synth.getVoices().filter((v) => isEnglish(v.lang)).sort((a, b) => a.name.localeCompare(b.name));
  fillVoices(list.map((v) => ({ value: v.voiceURI, label: `${v.name} (${v.lang})` })));
}
async function loadServerVoices() {
  try { const d = await api("/api/tts/voices"); fillVoices((d.voices || []).map((n) => ({ value: n, label: n }))); }
  catch { fillVoices([]); }
}
function pickWebVoice() {                 // the chosen English voice, else the default if English, else the first English voice
  if (!synth) return null;
  const all = synth.getVoices();
  return all.find((x) => x.voiceURI === el.voice.value && isEnglish(x.lang))
    || all.find((x) => x.default && isEnglish(x.lang)) || all.find((x) => isEnglish(x.lang)) || null;
}
function useEngine(engine) {
  if (T.engine === engine && T.voiceSet === engine) return;
  T.engine = engine; T.voiceSet = engine;
  if (engine === "server") loadServerVoices(); else loadWebVoices();
  ttsUi();
}
function setServerTts(info) {
  const avail = !!(info && info.available);
  T.server = avail;
  if (avail && !T.serverBroken) useEngine("server"); else useEngine("web");
}
function showTtsHint(msg) { el.ttsHint.textContent = msg || ""; el.ttsHint.hidden = !msg; }

/* ---- unlocking: call synchronously from a click / key / drop / file-pick handler */
function unlockAudio() {
  if (!T.server || T.audioUnlocked || T.speaking || !A.paused) return;
  try {
    A.src = SILENT_WAV; A.volume = 1;
    const p = A.play();
    if (p && p.then) p.then(() => { T.audioUnlocked = true; vlog("audio element unlocked by gesture"); }).catch(() => {});
  } catch { /* ignore */ }
}
function unlockSpeech() {
  unlockAudio();
  if (synth) {
    try { if (synth.paused && !T.paused) synth.resume(); } catch { /* ignore */ }
    const now = Date.now();
    if (T.engine === "web" && !T.speaking && !T.q.length && !T.blocked && now - T.unlockedAt > 1500) {
      T.unlockedAt = now;
      try { const u = new SpeechSynthesisUtterance(" "); u.volume = 0; keepRefs.add(u); u.onend = u.onerror = () => keepRefs.delete(u); synth.speak(u); vlog("speech unlocked by gesture"); }
      catch (e) { console.warn("[VisionAssist narration] unlock failed", e); }
    }
  }
  if (T.blocked) { T.blocked = false; showTtsHint(""); pump(); }   // something was refused earlier: retry inside this gesture
}

/* ---- turning streamed text into sentences */
function takeSentences(text, from, final) {
  const out = []; let pos = from;
  const re = /[.!?]+["')\]]*(?=\s|$)/g;
  let m;
  re.lastIndex = pos;
  while ((m = re.exec(text))) {
    const end = m.index + m[0].length;
    if (end >= text.length && !final) break;                  // "3." could still become "3.5": wait for more text
    const chunk = text.slice(pos, end).trim(); if (chunk) out.push(chunk);
    pos = end; re.lastIndex = pos;
  }
  if (final) { const rest = text.slice(pos).trim(); if (rest) out.push(rest); pos = text.length; }
  else if (text.length - pos > 200) {                          // very long run with no full stop: speak up to a comma
    const cut = Math.max(text.lastIndexOf(", ", text.length - 2), text.lastIndexOf("; ", text.length - 2));
    if (cut > pos + 60) { out.push(text.slice(pos, cut + 1).trim()); pos = cut + 1; }
  }
  return { chunks: out, pos };
}
const autoOn = () => el.auto.checked;
function say(chunk) {
  const prefix = F.first && S.kind === "video" && el.announce.checked ? speakTime(F.t) + " " : "";
  F.first = false;
  ttsEnqueue(prefix + chunk);
}
function syncFrame(index, t) { if (F.index !== index) { F.index = index; F.spoken = 0; F.first = true; } F.t = t; }
function narratePartial(p) {
  if (!autoOn()) return;
  syncFrame(p.index, p.t);
  if (p.text.length < F.spoken) F.spoken = 0;
  const { chunks, pos } = takeSentences(p.text, F.spoken, false);
  F.spoken = pos; chunks.forEach(say);
}
function narrateFinal(r) {
  if (!autoOn()) return;
  syncFrame(r.index, r.t);
  if (r.text.length < F.spoken) F.spoken = r.text.length;
  const { chunks, pos } = takeSentences(r.text, F.spoken, true);
  F.spoken = pos; chunks.forEach(say);
  vlog("auto-narrate done", { mode: S.cfg.mode, t: r.t, sentences: chunks.length });
}
function beginNarration(opts = {}) {      // called right after the Analyze click
  if (opts.announced) { F.index = null; F.spoken = 0; F.first = true; return; }   // the click handler already stopped old speech and queued "Analyzing"
  const cancelled = ttsStop();
  F.index = null; F.spoken = 0; F.first = true;
  if (!autoOn() || S.cfg.mode === "deaf") return;
  const gen = T.gen;                       // Chrome tends to swallow a speak() that directly follows cancel(); give it a moment
  const go = () => { if (gen === T.gen) ttsEnqueue(ANALYZING, { analyzing: true }); };
  if (cancelled) setTimeout(go, 350); else go();
}

/* ---- queue */
function ttsEnqueue(text, opts = {}) {
  text = text.trim(); if (!text) return;
  if (!T.server && !synth) return;
  const item = { text, analyzing: !!opts.analyzing, gen: T.gen, ac: null, url: null, p: null, failed: null };
  if (!item.analyzing) T.q = T.q.filter((q) => !q.analyzing);   // a stale "analyzing" is useless once text exists
  T.q.push(item);
  while (T.q.length > 10) T.q.shift();
  if (T.engine === "server") prefetch(item);
  pump();
}
function prefetch(item) {                  // synthesise while the previous sentence is still playing
  if (item.p) return;
  item.ac = new AbortController();
  item.p = fetch("/api/tts", { method: "POST", headers: { "Content-Type": "application/json" }, signal: item.ac.signal,
    body: JSON.stringify({ text: item.text, voice: el.voice.value }) })
    .then(async (r) => {
      if (r.status === 501) { T.serverBroken = true; throw new Error("no local speech engine"); }
      if (!r.ok) throw new Error(`speech server error ${r.status}`);
      const b = await r.blob(); if (!b.size) throw new Error("empty audio");
      item.url = URL.createObjectURL(b);
    }).catch((e) => { item.failed = e; });
}
function release(item) { if (!item) return; try { item.ac && item.ac.abort(); } catch { /* ignore */ } if (item.url) { URL.revokeObjectURL(item.url); item.url = null; } }
function pump() {
  if (T.speaking || T.paused || T.blocked) { ttsUi(); return; }
  const item = T.q.shift();
  if (!item) { ttsUi(); return; }
  T.cur = item; T.speaking = true;
  if (T.engine === "server") playServer(item); else playWeb(item);
  ttsUi();
}
function done(item) {
  if (T.cur !== item) return;
  clearTimeout(T.watchdog); release(item); T.cur = null; T.curKind = null; T.speaking = false; pump();
}
async function playServer(item) {
  const gen = T.gen;
  try {
    prefetch(item); await item.p;
    if (gen !== T.gen || T.cur !== item) return;
    if (item.failed) throw item.failed;
    if (T.paused) { T.held = item; return; }                  // paused while synthesising: start on Resume
    startAudio(item);
  } catch (e) { serverFailed(item, gen, e); }
}
async function startAudio(item) {
  const gen = T.gen;
  T.curKind = "audio";
  try {
    A.src = item.url; A.defaultPlaybackRate = A.playbackRate = +el.speed.value; A.volume = +el.volume.value;
    await A.play();
    T.fails = 0; showTtsHint(""); ttsUi();
  } catch (e) {
    if (gen !== T.gen || T.cur !== item) return;
    if (e && e.name === "NotAllowedError") {                  // the browser wants a gesture: keep the sentence, retry on the next one
      T.cur = null; T.curKind = null; T.speaking = false; T.q.unshift(item); item.p = null; item.url = null; T.blocked = true;
      showTtsHint("Your browser blocked automatic sound. Tap Play (or press any key) to hear it."); ttsUi(); return;
    }
    serverFailed(item, gen, e);
  }
}
function serverFailed(item, gen, e) {
  if (gen !== T.gen || T.cur !== item) return;
  console.warn("[VisionAssist narration] server speech failed, using the browser voice:", e && e.message);
  if (++T.fails >= 2) T.serverBroken = true;
  if (T.serverBroken) useEngine("web");
  if (synth) playWeb(item); else done(item);
}
A.addEventListener("ended", () => { if (T.curKind === "audio" && T.cur) done(T.cur); });
A.addEventListener("error", () => { if (T.curKind === "audio" && T.cur && A.getAttribute("src") && A.src === T.cur.url) serverFailed(T.cur, T.gen, new Error("audio could not be played")); });

function playWeb(item) {
  T.curKind = "web";
  const u = new SpeechSynthesisUtterance(item.text);
  u.rate = +el.speed.value; u.volume = +el.volume.value;
  const v = pickWebVoice();
  if (v) { u.voice = v; u.lang = v.lang; } else u.lang = "en-US";
  keepRefs.add(u);
  const finish = () => { keepRefs.delete(u); clearTimeout(T.watchdog); if (T.cur !== item) return false; return true; };
  u.onstart = () => { u._started = true; if (T.cur === item) showTtsHint(""); };
  u.onend = () => { if (finish()) done(item); };
  u.onerror = (e) => {
    console.warn("[VisionAssist narration] utterance error:", e.error);
    if (T.cur !== item) { keepRefs.delete(u); return; }
    if (e.error === "not-allowed") {
      finish(); T.cur = null; T.curKind = null; T.speaking = false; T.q.unshift(item); T.blocked = true;
      showTtsHint("Your browser blocked automatic speech. Tap Play (or press any key) to hear it."); ttsUi(); return;
    }
    if (finish()) done(item);
  };
  try { synth.speak(u); } catch (e) { done(item); return; }    // no cancel() here: it can throw away the speech the click unlocked
  clearTimeout(T.watchdog);
  T.watchdog = setTimeout(() => {          // speak() accepted but nothing started
    if (T.cur === item && !u._started && !T.paused && !synth.speaking) {
      console.warn("[VisionAssist narration] speech did not start");
      keepRefs.delete(u); T.cur = null; T.curKind = null; T.speaking = false; T.q.unshift(item); T.blocked = true;
      showTtsHint("Tap Play (or press any key) to hear this description."); ttsUi();
    }
  }, 3500);
}
/* While a long analysis is running keep the browser voice alive: Chrome drops an idle speech queue. */
setInterval(() => {
  if (!synth) return;
  if (T.engine === "web" && isActive() && autoOn() && !T.speaking && !T.paused && !T.blocked && !synth.speaking && !synth.pending) {
    try { synth.resume(); const u = new SpeechSynthesisUtterance(" "); u.volume = 0; keepRefs.add(u); u.onend = u.onerror = () => keepRefs.delete(u); synth.speak(u); } catch { /* ignore */ }
  }
  if (T.speaking && T.curKind === "web" && !T.paused && synth.speaking) {   // Chrome stops long network-voice utterances after ~15 s
    const v = (T.cur && pickWebVoice());
    if (v && v.localService === false) { synth.pause(); synth.resume(); }
  }
}, 8000);

/* ---- controls */
function ttsPlay() {
  if (!T.server && !synth) return;
  if (T.paused) return ttsResume();
  const text = el.liveText.hidden ? "" : el.liveText.textContent;
  if (!text) { ttsUi("Nothing to read yet"); return; }
  ttsStop();
  takeSentences(text, 0, true).chunks.forEach((c) => ttsEnqueue(c));
}
function ttsPause() {
  if (!T.speaking || T.paused) return;
  T.paused = true;
  if (T.curKind === "audio") A.pause(); else if (synth) synth.pause();
  ttsUi();
}
function ttsResume() {
  if (!T.paused) return;
  T.paused = false;
  if (T.held) { const it = T.held; T.held = null; if (T.cur === it) startAudio(it); }
  else if (T.curKind === "audio") { A.play().catch(() => {}); }
  else if (synth) synth.resume();
  if (!T.speaking) pump();
  ttsUi();
}
function ttsStop() {                       // returns true if it had to cancel the browser voice
  const own = T.speaking || T.q.length > 0 || T.paused || !!T.cur;
  T.gen++;
  [T.cur, ...T.q].forEach(release);
  T.q = []; T.cur = null; T.curKind = null; T.held = null; T.speaking = false; T.paused = false; T.blocked = false;
  clearTimeout(T.watchdog); showTtsHint("");
  try { if (!A.paused) A.pause(); } catch { /* ignore */ }
  let cancelled = false;                   // only cancel when our own narration is in the browser queue, never just the silent unlock clip
  if (synth && own && (synth.speaking || synth.pending || synth.paused)) { synth.cancel(); cancelled = true; }
  ttsUi(); return cancelled;
}
function ttsUi(note) {
  const can = T.server || !!synth;
  if (!can) { el.ttsStatus.textContent = "Speech is not supported in this browser"; for (const b of [el.ttsPlay, el.ttsPause, el.ttsResume, el.ttsStop]) b.disabled = true; return; }
  el.ttsPause.disabled = !(T.speaking && !T.paused);
  el.ttsResume.disabled = !T.paused;
  el.ttsStop.disabled = !(T.speaking || T.q.length || T.paused);
  el.ttsPlay.disabled = false;
  const via = T.engine === "server" ? " · local voice" : "";
  el.ttsStatus.textContent = note || (T.paused ? "Paused" : T.speaking ? `Speaking${via}${T.q.length ? ` · ${T.q.length} waiting` : ""}` : "Idle");
}

/* ------------------------------------------------------------ settings, modes, shortcuts */
function applyMode(mode, { fromUser = false } = {}) {
  S.cfg.mode = mode; el.body.dataset.mode = mode;
  document.querySelectorAll(".mode").forEach((b) => b.setAttribute("aria-checked", b.dataset.mode === mode));
  if (fromUser) {
    el.auto.checked = MODE_DEFAULTS[mode].auto; el.announce.checked = MODE_DEFAULTS[mode].announce;
    S.cfg.auto = el.auto.checked; S.cfg.announce = el.announce.checked;
    if (!el.auto.checked) ttsStop();
  }
  updateAria(); save();
}
function updateAria() {
  // Avoid a screen reader and the built-in narration both reading the same text.
  el.liveLive.setAttribute("aria-live", "off");
}
function applyDisplay() {
  document.documentElement.style.setProperty("--fs", FONT_STEPS[S.cfg.font] + "px");
  el.body.classList.toggle("hc", S.cfg.contrast); el.contrast.setAttribute("aria-pressed", S.cfg.contrast);
  el.fontDown.disabled = S.cfg.font <= 0; el.fontUp.disabled = S.cfg.font >= FONT_STEPS.length - 1;
}
function syncRanges() { el.outSpeed.textContent = (+el.speed.value).toFixed(1) + "×"; el.outVolume.textContent = Math.round(el.volume.value * 100) + "%"; }

document.querySelectorAll(".mode").forEach((b) => {
  b.addEventListener("click", () => { unlockSpeech(); applyMode(b.dataset.mode, { fromUser: true }); });
  b.addEventListener("keydown", (e) => {
    const all = [...document.querySelectorAll(".mode")]; const i = all.indexOf(b);
    if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); all[(i + 1) % all.length].focus(); all[(i + 1) % all.length].click(); }
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); all[(i + all.length - 1) % all.length].focus(); all[(i + all.length - 1) % all.length].click(); }
  });
});
el.contrast.addEventListener("click", () => { S.cfg.contrast = !S.cfg.contrast; applyDisplay(); save(); });
el.fontUp.addEventListener("click", () => { S.cfg.font = Math.min(FONT_STEPS.length - 1, S.cfg.font + 1); applyDisplay(); save(); });
el.fontDown.addEventListener("click", () => { S.cfg.font = Math.max(0, S.cfg.font - 1); applyDisplay(); save(); });
el.keys.addEventListener("click", () => el.keysDlg.showModal());
el.speed.addEventListener("input", () => { S.cfg.speed = +el.speed.value; A.defaultPlaybackRate = A.playbackRate = S.cfg.speed; syncRanges(); save(); });
el.volume.addEventListener("input", () => { S.cfg.volume = +el.volume.value; A.volume = S.cfg.volume; syncRanges(); save(); });
el.voice.addEventListener("change", () => { S.cfg.voice = el.voice.value; save(); });
el.auto.addEventListener("change", () => { S.cfg.auto = el.auto.checked; if (!el.auto.checked) ttsStop(); save(); });
el.announce.addEventListener("change", () => { S.cfg.announce = el.announce.checked; save(); });
el.optHold.addEventListener("change", () => { S.cfg.hold = el.optHold.checked; if (!S.cfg.hold) { el.hold.hidden = true; } save(); });
el.optPauseVid.addEventListener("change", () => { S.cfg.pauseVid = el.optPauseVid.checked; save(); });
el.interval.addEventListener("change", () => { S.cfg.interval = parseFloat(el.interval.value) || 3; save(); });
el.ttsPlay.addEventListener("click", ttsPlay); el.ttsPause.addEventListener("click", ttsPause);
el.ttsResume.addEventListener("click", ttsResume); el.ttsStop.addEventListener("click", ttsStop);

el.analyze.addEventListener("click", () => startAnalysis());
el.pause.addEventListener("click", () => { if (!S.job) return; post(`/api/jobs/${S.job}/${S.jobState === "paused" ? "resume" : "pause"}`); });
el.stop.addEventListener("click", stopJob);
el.clear.addEventListener("click", clearAll);
el.sampleImg.addEventListener("click", () => { unlockSpeech(); beginNarration(); loadSample("image").catch((e) => showUploadError(e.message)); });
el.sampleVid.addEventListener("click", () => { unlockSpeech(); beginNarration(); loadSample("video").catch((e) => showUploadError(e.message)); });

/* drag & drop + browse */
const browse = () => el.file.click();
el.drop.addEventListener("click", browse);
el.drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); browse(); } });
el.file.addEventListener("change", () => { unlockSpeech(); if (el.file.files[0]) setFile(el.file.files[0]); });
const stage = $("#stage");
["dragenter", "dragover"].forEach((t) => stage.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => stage.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.remove("over"); }));
stage.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (!f) return;
  unlockSpeech();
  if (e.dataTransfer.files.length > 1) showUploadError("Please drop one file at a time. Using the first one.");
  setFile(f);
});
window.addEventListener("dragover", (e) => e.preventDefault()); window.addEventListener("drop", (e) => e.preventDefault());

/* any click or touch anywhere also unlocks speech */
document.addEventListener("pointerdown", unlockSpeech, true);

/* keyboard shortcuts (ignored while typing) */
document.addEventListener("keydown", (e) => {
  unlockSpeech();
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target; if (t.matches?.("input[type=number],input[type=text],select,textarea") || el.keysDlg.open) return;
  const k = e.key.toLowerCase();
  const act = {
    u: browse, a: () => !el.analyze.disabled && startAnalysis(), p: () => !el.pause.disabled && el.pause.click(),
    s: () => !el.stop.disabled && stopJob(), c: () => !el.clear.disabled && clearAll(),
    n: () => (T.paused ? ttsResume() : T.speaking ? ttsPause() : ttsPlay()), m: ttsStop,
    1: () => applyMode("blind", { fromUser: true }), 2: () => applyMode("deaf", { fromUser: true }),
    h: () => el.contrast.click(), "+": () => el.fontUp.click(), "=": () => el.fontUp.click(), "-": () => el.fontDown.click(), "?": () => el.keysDlg.showModal(),
  }[k];
  if (act) { e.preventDefault(); act(); }
});

/* ------------------------------------------------------------ init */
function init() {
  const c = S.cfg;
  el.speed.value = c.speed; el.volume.value = c.volume; el.interval.value = c.interval;
  if (c.mode === "blind") { c.auto = true; }   // a stale saved 'off' must not silence Blind mode
  A.defaultPlaybackRate = A.playbackRate = c.speed; A.volume = c.volume;
  el.auto.checked = c.auto; el.announce.checked = c.announce; el.optHold.checked = c.hold; el.optPauseVid.checked = c.pauseVid;
  syncRanges(); applyDisplay(); applyMode(c.mode);
  loadWebVoices();
  if (synth) { synth.addEventListener?.("voiceschanged", () => { if (T.engine === "web") loadWebVoices(); }); setTimeout(() => { if (T.engine === "web") loadWebVoices(); }, 1500); }
  ttsUi(); updateControls(); pollStatus();
  window.addEventListener("beforeunload", () => { if (synth) synth.cancel(); });
}
init();
})();
