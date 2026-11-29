/* VisionAssist live assistant UI. All heavy work happens in the Python server; this page shows results,
   sends commands, speaks with the browser voice only when the server has no voice for a language. */
"use strict";
const $ = (id) => document.getElementById(id);
const S = { lang: localStorage.getItem("va.lang") || "en", screen: "home", status: null, ws: null, alertTimer: null,
            pttDown: false, lastLevel: -120 };

const I18N = {
  hi: {
    skip: "सामग्री पर जाएँ", tagline: "दृष्टिहीन और श्रवण-बाधित लोगों के लिए लाइव सहायता · इसी कंप्यूटर पर",
    language: "भाषा", contrast: "हाई कॉन्ट्रास्ट", home: "होम", choose: "मोड चुनें",
    viMode: "दृष्टिबाधित मोड", deafMode: "बधिर / कम सुनने वालों का मोड",
    viDesc: "कैमरा → बोला गया दृश्य विवरण, वस्तुएँ, लिखावट पढ़ना, सवाल, चेतावनियाँ।",
    deafDesc: "माइक्रोफ़ोन → लाइव कैप्शन, आवाज़ों का विवरण और बड़ी दृश्य चेतावनियाँ।",
    devices: "कैमरा और माइक्रोफ़ोन", check: "डिवाइस जाँचें", other: "अन्य टूल", files: "फ़ोटो या वीडियो फ़ाइल का विवरण",
    permHelp: "कैमरा और माइक्रोफ़ोन इसी PC पर VisionAssist प्रोग्राम खोलता है। अगर ब्लॉक हो तो Windows Settings › Privacy & security में अनुमति दें।",
    safety: "VisionAssist एक सहायक है, सुरक्षा उपकरण नहीं। यह कभी नहीं कहता कि जगह सुरक्षित है।",
    start: "शुरू करें", stop: "बंद करें", scene: "दृश्य विवरण", ask: "आसपास के बारे में पूछें",
    hold: "पूछने के लिए दबाकर रखें (Space)", pttHelp: "बटन या Space दबाकर रखें, सवाल पूछें, छोड़ दें। आदेश: \"वर्णन\", \"पढ़ो\", \"दोहराओ\", \"रुको\"।",
    typeQ: "सवाल लिखें", askBtn: "पूछें", describe: "अभी वर्णन करें (D)", read: "लिखावट पढ़ें (R)", objects: "कौन सी वस्तुएँ? (O)",
    repeat: "दोहराएँ (A)", silence: "बोलना बंद (S)", camera: "कैमरा", preview: "प्रीव्यू", noCam: "कैमरा चालू नहीं है।",
    detected: "पहचानी गई वस्तुएँ", ocr: "दिख रही लिखावट (OCR)", speech: "आवाज़ सेटिंग", volume: "आवाज़", rate: "गति",
    autoDescribe: "दृश्य बदलने पर अपने-आप बताएँ", autoOcr: "नई लिखावट अपने-आप पढ़ें", captions: "लाइव कैप्शन",
    sounds: "आसपास की आवाज़ें", settings: "सेटिंग", vibration: "चेतावनी पर कंपन (समर्थित फ़ोन/टैबलेट)",
    flash: "आपातकाल में स्क्रीन चमकाएँ", captionsOn: "बोली के कैप्शन दिखाएँ", history: "हाल की घटनाएँ",
    advanced: "प्रोसेसिंग सेटिंग", metrics: "प्रदर्शन मीट्रिक", apply: "लागू करें", dismiss: "बंद करें",
    detInt: "वस्तु पहचान हर (सेकंड)", sceneMin: "दृश्य विवरण अधिकतम हर (सेकंड)", sceneMax: "धीरे बदलते दृश्य को (सेकंड) बाद दोहराएँ",
    ocrInt: "स्वचालित OCR हर (सेकंड)", change: "दृश्य-परिवर्तन संवेदनशीलता",
  },
};
const EN = {};
document.querySelectorAll("[data-i18n]").forEach((el) => { EN[el.dataset.i18n] = el.textContent; });
function tr(key) { return (S.lang === "hi" && I18N.hi[key]) || EN[key] || key; }
function applyLang() {
  document.documentElement.lang = S.lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = tr(el.dataset.i18n); });
  $("lang").value = S.lang;
  $("askText").placeholder = S.lang === "hi" ? "दरवाज़ा कहाँ है?" : "Where is the door?";
}

// ------------------------------------------------------------------ API
async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
  return j;
}
function announce(text) { const el = $("sr-live"); el.textContent = ""; setTimeout(() => { el.textContent = text; }, 30); }
function fmtTime(ts) { return new Date(ts * 1000).toLocaleTimeString(); }
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

// ------------------------------------------------------------------ screens
function show(screen) {
  S.screen = screen;
  document.body.dataset.screen = screen;
  for (const id of ["home", "vi", "deaf"]) $(id).hidden = id !== screen;
  $("shared").hidden = screen === "home";
  $("homeBtn").hidden = screen === "home";
  const h = $(screen).querySelector("h2"); if (h) { h.tabIndex = -1; h.focus(); }
}
async function startMode(mode) {
  show(mode === "vi" ? "vi" : "deaf");
  try {
    const st = await api("/api/live/start", { mode, language: S.lang });
    renderStatus(st);
    if (mode === "vi") setPreview();
    announce(mode === "vi" ? tr("viMode") : tr("deafMode"));
  } catch (e) { announce(e.message); alert(e.message); }
}
async function stopMode() {
  try { renderStatus(await api("/api/live/stop", {})); } catch (e) { announce(e.message); }
  setPreview();
}

// ------------------------------------------------------------------ status
function pill(el, label, slot) {
  const st = slot ? slot.state : "unknown";
  el.textContent = `${label}: ${st}`;
  el.className = "pill " + (st === "ready" ? "ok" : st === "error" ? "bad" : "warn");
  el.title = (slot && (slot.error || slot.description)) || "";
}
function renderStatus(st) {
  if (!st || !st.models) return;
  S.status = st;
  const vlm = st.vlm || {};
  const vEl = $("stVlm");
  vEl.textContent = `FastVLM: ${vlm.state}${vlm.mode === "fallback" ? " (fallback)" : ""}`;
  vEl.className = "pill " + (vlm.state === "ready" ? "ok" : vlm.state === "error" ? "bad" : "warn");
  vEl.title = vlm.error || "";
  pill($("stDet"), "YOLO", st.models.detector);
  pill($("stOcr"), "OCR", st.models.ocr);
  pill($("stAsr"), "ASR", st.models.asr);
  pill($("stSed"), "Sounds", st.models.sed);
  const sp = st.speech || {};
  $("stTts").textContent = `Speech: en ${sp.en} · hi ${sp.hi}`;
  $("stTts").className = "pill ok";
  const run = $("stRun");
  run.textContent = st.running ? `Running · ${st.mode === "vi" ? "VI" : "Deaf"}` : "Stopped";
  run.className = "pill " + (st.running ? "ok" : "");
  if (st.language && st.language !== S.lang) { S.lang = st.language; applyLang(); }
  const errs = Object.entries(st.errors || {}).filter(([k]) => !["piper", "player"].includes(k));
  if (st.camera && st.camera.error && S.screen === "vi") $("noPreview").textContent = st.camera.error;
  if (st.microphone && st.microphone.digital_silence) $("hearing").textContent = "⚠ The microphone delivers pure silence – is it muted or blocked in Windows privacy settings?";
  if (st.settings) {
    $("setDetect").value = st.settings.detect_interval; $("setSceneMin").value = st.settings.scene_min_interval;
    $("setSceneMax").value = st.settings.scene_max_interval; $("setOcr").value = st.settings.ocr_interval;
    $("setChange").value = st.settings.change_threshold;
  }
  if (st.options) { $("autoDescribe").checked = st.options.auto_describe; $("autoOcr").checked = st.options.auto_ocr; }
  for (const [k, v] of errs) addHistory({ type: "error", ts: Date.now() / 1000, text: `${k}: ${v}` }, true);
}
setInterval(async () => { try { renderStatus(await api("/api/live/status")); } catch {} }, 5000);

// ------------------------------------------------------------------ preview
function setPreview() {
  const img = $("preview");
  const on = $("showPreview").checked && S.status && S.status.camera && S.status.camera.running;
  if (on) { if (!img.src.includes("preview.mjpg")) img.src = "/api/live/preview.mjpg?t=" + Date.now(); img.hidden = false; $("noPreview").hidden = true; }
  else { img.removeAttribute("src"); img.hidden = true; $("noPreview").hidden = false; }
}

// ------------------------------------------------------------------ history
const seenErr = new Set();
function addHistory(ev, isErr) {
  let text = ev.text || ev.description || ev.banner_text || "";
  if (isErr) { if (seenErr.has(text)) return; seenErr.add(text); }
  const li = document.createElement("li");
  li.className = ev.priority ? "p" + ev.priority : "";
  li.innerHTML = `<time>${fmtTime(ev.ts)}</time> <b>${esc(ev.type)}</b> ${esc(text)}`;
  const ol = $("history"); ol.prepend(li);
  while (ol.children.length > 150) ol.lastChild.remove();
}

// ------------------------------------------------------------------ alerts
function showAlert(a) {
  if (S.screen === "home") return;
  const box = document.querySelector(".alert-box");
  box.className = "alert-box p" + a.priority;
  $("alertIcon").textContent = a.icon || "⚠️";
  $("alertBanner").textContent = a.banner_text;
  $("alertDesc").textContent = a.description;
  $("alertMeta").textContent = `${fmtTime(a.ts)} · ${a.source} · ${Math.round((a.confidence || 0) * 100)}%` + (a.latency_ms ? ` · ${a.latency_ms} ms` : "");
  const ov = $("alert"); ov.hidden = false;
  ov.classList.toggle("flash", $("flash").checked && a.priority === 1);
  if ($("vibrate").checked && navigator.vibrate) navigator.vibrate(a.priority === 1 ? [400, 150, 400, 150, 400] : [250, 100, 250]);
  clearTimeout(S.alertTimer);
  S.alertTimer = setTimeout(() => { ov.hidden = true; }, a.priority === 1 ? 9000 : 6000);
  if (S.screen === "deaf") {
    $("soundNow").textContent = `${a.icon || ""} ${a.description}`;
    const li = document.createElement("li"); li.className = "p" + a.priority;
    li.innerHTML = `<time>${fmtTime(a.ts)}</time> ${esc(a.icon || "")} <b>${esc(a.banner_text)}</b><br>${esc(a.description)}`;
    $("soundHistory").prepend(li);
  }
}
$("alertDismiss").onclick = () => { $("alert").hidden = true; };

// ------------------------------------------------------------------ browser speech fallback
function browserSpeak(text, lang) {
  if (!("speechSynthesis" in window)) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang === "hi" ? "hi-IN" : "en-US";
  const v = speechSynthesis.getVoices().find((x) => x.lang && x.lang.toLowerCase().startsWith(lang === "hi" ? "hi" : "en"));
  if (v) u.voice = v;
  u.volume = Math.min(1, Number($("volume").value)); u.rate = Number($("rate").value);
  speechSynthesis.cancel(); speechSynthesis.speak(u);
}

// ------------------------------------------------------------------ events
function onEvent(ev) {
  switch (ev.type) {
    case "status": renderStatus(ev); break;
    case "scene":
      $("scene").textContent = ev.text + (ev.unchanged ? "  (unchanged)" : "");
      $("sceneMeta").textContent = `${fmtTime(ev.ts)} · ${ev.source}${ev.reason ? " · " + ev.reason : ""}` +
        (ev.inference_ms ? ` · FastVLM ${(ev.inference_ms / 1000).toFixed(1)} s, first token ${ev.ttft_ms} ms, ${ev.visual_tokens} visual tokens` : "");
      if (!ev.replay && !ev.unchanged) addHistory({ ...ev, priority: 4 });
      break;
    case "detections": {
      $("objSummary").textContent = ev.summary || "—";
      $("objects").innerHTML = (ev.objects || []).map((o) => `<li>${esc(o.name)} · ${esc(o.pos)} · ${Math.round(o.conf * 100)}%</li>`).join("");
      break;
    }
    case "ocr":
      if (ev.text || ev.manual) {
        $("ocr").textContent = ev.text || "—";
        $("ocrTr").textContent = ev.translated ? `→ ${ev.translated}` : (ev.text ? `(${ev.language})` : "");
      }
      break;
    case "question": $("answer").textContent = "…"; $("heard").textContent = `“${ev.text}”`; break;
    case "heard": $("heard").textContent = ev.text ? `“${ev.text}” (${ev.language || "?"}, ${ev.latency_ms} ms)` : "…"; break;
    case "vqa":
      $("answer").textContent = ev.answer;
      $("answerMeta").textContent = `${ev.source} · ${(ev.end_to_end_ms / 1000).toFixed(1)} s total` + (ev.ttft_ms ? ` · first token ${ev.ttft_ms} ms` : "") +
        ` · evidence: ${ev.evidence.objects}${ev.evidence.ocr ? " | text: " + ev.evidence.ocr : ""}`;
      if (!ev.replay) addHistory({ ...ev, text: `${ev.question} → ${ev.answer}`, priority: 3 });
      break;
    case "listening": $("ptt").classList.toggle("on", ev.on); break;
    case "caption": {
      if (!$("captionsOn").checked) break;
      const p = document.createElement("p");
      p.innerHTML = `<span class="ts">${fmtTime(ev.ts)}</span>${esc(ev.text)}<span class="lng">${esc(ev.language || "")}</span>`;
      const c = $("captions"); c.append(p); c.scrollTop = c.scrollHeight;
      while (c.children.length > 200) c.firstChild.remove();
      $("hearing").textContent = `ASR ${ev.latency_ms} ms` + (ev.end_to_end_ms != null ? ` · end of speech → caption ${ev.end_to_end_ms} ms` : "");
      break;
    }
    case "sound_frame": {
      if (S.screen !== "deaf") break;
      const top = (ev.top || []).slice(0, 3).map(([l, p]) => `${l} ${Math.round(p * 100)}%`).join(" · ");
      $("hearing").textContent = `Hearing: ${top}`;
      break;
    }
    case "sound_event": break;
    case "alert": if (!ev.replay) { showAlert(ev); announce(ev.banner_text + ". " + ev.description); } addHistory({ ...ev, text: ev.banner_text + " – " + ev.description }); break;
    case "speak": if (ev.engine === "browser" && !ev.replay) browserSpeak(ev.text, ev.lang); break;
    case "speech_stop": if ("speechSynthesis" in window) speechSynthesis.cancel(); break;
    case "error": addHistory({ ...ev, text: `${ev.component}: ${ev.message}` }, true); break;
    case "command": addHistory({ ...ev, text: `voice command: ${ev.command} (“${ev.heard}”)` }); break;
    case "metrics": renderMetrics(ev); break;
  }
}
function renderMetrics(m) {
  if (m.gauges && m.gauges.audio_level_db != null) {
    const pct = Math.max(0, Math.min(100, (m.gauges.audio_level_db + 70) * 1.6));
    $("level").style.width = pct + "%";
  }
  if (!$("metricsCard").open) return;
  const rows = [];
  const L = m.latency_ms || {};
  for (const [k, v] of Object.entries(L)) rows.push(`<div><b>${esc(k)}</b><br>last ${v.last} · mean ${v.mean} · p95 ${v.p95} (n=${v.count})</div>`);
  for (const [k, v] of Object.entries(m.rates_per_s || {})) rows.push(`<div><b>${esc(k)}</b><br>${v} /s</div>`);
  for (const [k, v] of Object.entries(m.gauges || {})) rows.push(`<div><b>${esc(k)}</b><br>${esc(v)}</div>`);
  for (const [k, v] of Object.entries(m.pipelines || {})) rows.push(`<div><b>${esc(k)}</b><br>${esc(v)}</div>`);
  const sy = m.system || {};
  rows.push(`<div><b>CPU</b><br>system ${sy.cpu_percent}% · app ${sy.process_cpu_percent}%</div>`);
  rows.push(`<div><b>Memory</b><br>app ${sy.process_rss_mb} MB · system ${sy.ram_percent}%</div>`);
  rows.push(`<div><b>GPU</b><br>${esc(typeof sy.gpu === "string" ? sy.gpu : JSON.stringify(sy.gpu))}</div>`);
  $("metrics").innerHTML = rows.join("");
}
function connect() {
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/live");
  S.ws = ws;
  ws.onmessage = (m) => { try { onEvent(JSON.parse(m.data)); } catch (e) { console.error(e); } };
  ws.onclose = () => setTimeout(connect, 1500);
}

// ------------------------------------------------------------------ controls
$("goVi").onclick = () => startMode("vi");
$("goDeaf").onclick = () => startMode("deaf");
$("viStart").onclick = () => startMode("vi");
$("deafStart").onclick = () => startMode("deaf");
$("viStop").onclick = stopMode; $("deafStop").onclick = stopMode;
$("homeBtn").onclick = async () => { await stopMode(); show("home"); };
$("lang").onchange = async (e) => { S.lang = e.target.value; localStorage.setItem("va.lang", S.lang); applyLang(); try { await api("/api/live/settings", { language: S.lang }); } catch {} };
$("contrast").onclick = () => { const on = document.body.classList.toggle("hc"); $("contrast").setAttribute("aria-pressed", on); localStorage.setItem("va.hc", on ? "1" : ""); };
$("showPreview").onchange = setPreview;
const act = (name) => api(`/api/live/action/${name}`, {}).catch((e) => announce(e.message));
$("actDescribe").onclick = () => act("describe"); $("actRead").onclick = () => act("read");
$("actObjects").onclick = () => act("objects"); $("actRepeat").onclick = () => act("repeat");
$("actSilence").onclick = () => { act("silence"); if ("speechSynthesis" in window) speechSynthesis.cancel(); };
$("askForm").onsubmit = (e) => { e.preventDefault(); const q = $("askText").value.trim(); if (!q) return; api("/api/live/ask", { question: q }).catch((er) => announce(er.message)); $("askText").value = ""; };
for (const id of ["volume", "rate"]) $(id).onchange = () => api("/api/live/settings", { [id]: Number($(id).value) }).catch(() => {});
for (const [id, key] of [["autoDescribe", "auto_describe"], ["autoOcr", "auto_ocr"], ["captionsOn", "captions"]])
  $(id).onchange = () => api("/api/live/settings", { [key]: $(id).checked }).catch(() => {});
$("saveSettings").onclick = () => api("/api/live/settings", {
  detect_interval: Number($("setDetect").value), scene_min_interval: Number($("setSceneMin").value),
  scene_max_interval: Number($("setSceneMax").value), ocr_interval: Number($("setOcr").value), change_threshold: Number($("setChange").value),
}).then(renderStatus).catch((e) => announce(e.message));
$("checkDevices").onclick = async () => {
  $("devices").textContent = "Checking…";
  try {
    const d = await api("/api/live/devices?probe_cameras=true");
    const mics = (d.microphones || []).filter((m) => !m.error);
    const cams = d.cameras || [];
    $("devices").innerHTML = `<p><b>Microphones:</b> ${mics.length ? mics.filter((m) => m.hostapi === mics[0].hostapi).map((m) => esc(m.name) + (m.default ? " (default)" : "")).join(", ") : "none found – " + esc((d.microphones[0] || {}).error || "")}</p>` +
      `<p><b>Cameras:</b> ${cams.length ? cams.map((c) => `#${c.index} ${c.frame ? "OK " + (c.shape || []).join("×") : "opened but no image (blocked?)"}`).join(", ") : "none could be opened (connected? allowed in Privacy settings? used by another app?)"}</p>` +
      `<p class="muted">Camera source in .env: ${esc(d.camera_source)}</p>`;
  } catch (e) { $("devices").textContent = e.message; }
};
// push-to-talk: button (pointer) and Space bar
const ptt = $("ptt");
async function pttStart() { if (S.pttDown) return; S.pttDown = true; ptt.classList.add("on"); if ("speechSynthesis" in window) speechSynthesis.cancel(); try { await api("/api/live/ptt/start", {}); } catch (e) { announce(e.message); } }
async function pttStop() { if (!S.pttDown) return; S.pttDown = false; ptt.classList.remove("on"); try { await api("/api/live/ptt/stop", {}); } catch (e) { announce(e.message); } }
ptt.addEventListener("pointerdown", (e) => { e.preventDefault(); pttStart(); });
ptt.addEventListener("pointerup", pttStop); ptt.addEventListener("pointerleave", pttStop);
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.ctrlKey || e.altKey || e.metaKey) return;
  const k = e.key.toLowerCase();
  if (S.screen === "home") { if (k === "1") startMode("vi"); if (k === "2") startMode("deaf"); return; }
  if (k === "escape") { $("alert").hidden = true; return; }
  if (S.screen !== "vi") return;
  if (e.code === "Space") { e.preventDefault(); if (!e.repeat) pttStart(); }
  else if (k === "d") act("describe"); else if (k === "r") act("read"); else if (k === "o") act("objects");
  else if (k === "a") act("repeat"); else if (k === "s") $("actSilence").click();
});
document.addEventListener("keyup", (e) => { if (e.code === "Space" && S.screen === "vi" && e.target.tagName !== "INPUT") { e.preventDefault(); pttStop(); } });

// ------------------------------------------------------------------ boot
if (localStorage.getItem("va.hc")) { document.body.classList.add("hc"); $("contrast").setAttribute("aria-pressed", "true"); }
applyLang();
connect();
api("/api/live/status").then((st) => { renderStatus(st); if (st.running) { show(st.mode === "vi" ? "vi" : "deaf"); setPreview(); } }).catch(() => {});
if ("speechSynthesis" in window) speechSynthesis.getVoices();
