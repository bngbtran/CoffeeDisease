// CoffeeDoc web UI (no build step). Talks to the API gateway on the same origin.
"use strict";
const $ = (id) => document.getElementById(id);
const LABEL_VI = {
  healthy: "Lá khoẻ", rust: "Gỉ sắt", miner: "Sâu vẽ bùa (sâu đục lá)", phoma: "Bệnh Phoma",
  cercospora: "Đốm mắt cua", unknown: "Chưa xác định",
};
const ROUTE_VI = { treatment: "Cách xử lý", symptom: "Triệu chứng", general: "Chung", out_of_scope: "Ngoài phạm vi" };
const SESSIONS_KEY = "coffeedoc_sessions";
let sessionId = sessionStorage.getItem("coffeedoc_session") || null;

// ------------------------------------------------------------------ helpers
function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
// Minimal markdown: **bold**, *italic*, "- " bullets, paragraphs.
function renderMarkdown(text) {
  let html = "", inList = false;
  for (const raw of escapeHtml(text).split("\n")) {
    const line = raw.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>");
    if (/^\s*[-•]\s+/.test(line)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${line.replace(/^\s*[-•]\s+/, "")}</li>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      if (line.trim()) html += `<p>${line}</p>`;
    }
  }
  return html + (inList ? "</ul>" : "");
}
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const fmtTime = (iso) => new Date(iso).toLocaleString("vi-VN", { dateStyle: "short", timeStyle: "short" });

async function callApi(url, options = {}) {
  const r = await fetch(url, options);
  const body = r.status === 204 ? null : await r.json().catch(() => null);
  if (!r.ok) {
    const err = new Error((body && body.message) || `Lỗi ${r.status}`);
    err.status = r.status;
    throw err;
  }
  return body;
}

// ------------------------------------------------------------------ tabs
function showTab() {
  const tab = (location.hash || "#diagnose").slice(1);
  const known = ["diagnose", "history", "library", "stats"].includes(tab) ? tab : "diagnose";
  document.querySelectorAll(".tab").forEach((el) => (el.hidden = el.id !== `tab-${known}`));
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.tab === known));
  if (known === "history") renderHistory();
  if (known === "library") loadLibrary();
  if (known === "stats") loadStats();
}
window.addEventListener("hashchange", showTab);

// ------------------------------------------------------------------ health
async function checkHealth() {
  const chip = $("health");
  try {
    const r = await fetch("/health");
    const h = await r.json();
    chip.className = `chip ${h.status}`;
    chip.textContent = { ok: "Hoạt động", degraded: "Hoạt động (không LLM)", down: "Gián đoạn" }[h.status] || h.status;
    chip.title = Object.entries(h.components).map(([k, v]) => `${k}: ${v}`).join("\n");
  } catch {
    chip.className = "chip down";
    chip.textContent = "Mất kết nối";
  }
}

// ------------------------------------------------------------------ sessions (local list)
const loadSessions = () => JSON.parse(localStorage.getItem(SESSIONS_KEY) || "[]");
const saveSessions = (list) => localStorage.setItem(SESSIONS_KEY, JSON.stringify(list.slice(0, 50)));

function rememberSession(id, title, label) {
  const list = loadSessions();
  const existing = list.find((s) => s.id === id);
  const now = new Date().toISOString();
  if (existing) {
    existing.updated = now;
    if (label && label !== "unknown") existing.label = label;
  } else {
    list.unshift({ id, title: title.slice(0, 80), label: label || null, created: now, updated: now });
  }
  list.sort((a, b) => b.updated.localeCompare(a.updated));
  saveSessions(list);
}

function setSession(id) {
  sessionId = id;
  if (id) sessionStorage.setItem("coffeedoc_session", id);
  else sessionStorage.removeItem("coffeedoc_session");
  $("session-label").textContent = id ? `Phiên ${id.slice(0, 8)}` : "";
}

// ------------------------------------------------------------------ chat rendering
function showEmptyChat() {
  $("messages").innerHTML = `
    <div class="empty" id="chat-empty">
      <p>Xin chào 👋 Gửi ảnh lá hoặc hỏi về bệnh cà phê.</p>
      <div class="suggest">
        <button class="ghost s">Lá có bột vàng cam ở mặt dưới là bệnh gì?</button>
        <button class="ghost s">Bệnh đốm mắt cua phòng trị thế nào?</button>
        <button class="ghost s">Sâu vẽ bùa hại cà phê ra sao?</button>
      </div>
    </div>`;
  $("messages").querySelectorAll("button.s").forEach((b) => b.addEventListener("click", () => sendChat(b.textContent)));
}
function clearEmpty() { const e = $("chat-empty"); if (e) e.remove(); }
function scrollChat() { const m = $("messages"); m.scrollTop = m.scrollHeight; }

function userMessageNode(text, thumbUrl) {
  const div = document.createElement("div");
  div.className = "msg user";
  div.innerHTML = `<div class="bubble">${thumbUrl ? `<img class="thumb" src="${thumbUrl}" alt="Ảnh lá">` : ""}${escapeHtml(text)}</div>`;
  return div;
}

function botMessageNode(res, { feedback = true } = {}) {
  const node = $("msg-tpl").content.firstElementChild.cloneNode(true);
  node.querySelector(".bubble").innerHTML = renderMarkdown(res.answer || res.content || "");
  const ol = node.querySelector(".citations");
  for (const c of res.citations || []) {
    const li = document.createElement("li");
    li.value = c.id;
    const title = c.url ? `<a href="${escapeHtml(c.url)}" target="_blank" rel="noopener">${escapeHtml(c.title)}</a>` : escapeHtml(c.title);
    const badge = c.status && c.status !== "verified" ? '<span class="badge">chưa kiểm chứng</span>' : "";
    li.innerHTML = `${title}${c.source ? ` – ${escapeHtml(c.source)}` : ""}${badge}`;
    ol.appendChild(li);
  }
  node.querySelector(".disclaimer").textContent = res.disclaimer || "";
  const route = ROUTE_VI[res.route] || res.route || "";
  const pred = res.prediction ? ` · ${LABEL_VI[res.prediction.label] || res.prediction.label} ${pct(res.prediction.confidence)}` : "";
  node.querySelector(".meta").textContent = `${route}${pred}`;
  const fb = node.querySelector(".feedback");
  if (!feedback || !res.trace_id) { fb.remove(); return node; }
  fb.querySelectorAll("button.fb").forEach((b) =>
    b.addEventListener("click", async () => {
      fb.classList.add("done");
      b.classList.add("chosen");
      try {
        await callApi("/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ trace_id: res.trace_id, score: Number(b.dataset.score) }),
        });
        b.title = "Cảm ơn bạn đã góp ý!";
      } catch {
        fb.classList.remove("done");
        b.classList.remove("chosen");
      }
    })
  );
  return node;
}

function addNode(node) { clearEmpty(); $("messages").appendChild(node); scrollChat(); return node; }
function addTyping(text) {
  const div = document.createElement("div");
  div.className = "msg bot";
  div.innerHTML = `<div class="bubble typing">${escapeHtml(text)}</div>`;
  return addNode(div);
}
function addError(message) {
  const div = document.createElement("div");
  div.className = "msg bot";
  div.innerHTML = `<div class="bubble error">${escapeHtml(message)}</div>`;
  addNode(div);
}

// ------------------------------------------------------------------ diagnose
const SVG_NS = "http://www.w3.org/2000/svg";
function leafStatus(l) {
  if (l.label === "unknown") return "unknown";
  return l.label === "healthy" ? "healthy" : "disease";
}
// is_ood on a leaf = it looks unlike the training photos: the label is a best guess, shown as such
function leafText(l) {
  if (leafStatus(l) === "unknown") return "Chưa rõ";
  const name = (LABEL_VI[l.label] || l.label_vi) + (l.also_present || []).map((d) => ` + ${LABEL_VI[d] || d}`).join("");
  return l.is_ood ? `${name} (chưa chắc)` : name;
}

// Per-leaf view: numbered boxes on the uploaded image + one row per leaf. Selecting a leaf shows its details.
function showLeaves(p) {
  const box = $("leaves");
  const leaves = p.leaves || [];
  box.hidden = leaves.length < 2;
  if (box.hidden) return;
  const diseased = leaves.filter((l) => leafStatus(l) === "disease").length;
  $("leaves-title").textContent = `Tìm thấy ${leaves.length} lá · ${diseased} lá có dấu hiệu bệnh`;
  $("leaves-img").src = $("preview").src;
  const svg = $("leaves-svg");
  svg.setAttribute("viewBox", `0 0 ${p.image_width} ${p.image_height}`);
  svg.innerHTML = "";
  const unit = Math.max(p.image_width, p.image_height) / 100; // stroke & font scale with the image
  const list = $("leaf-list");
  list.innerHTML = "";
  const select = (i) => {
    svg.querySelectorAll("g").forEach((g, j) => g.classList.toggle("active", j === i));
    list.querySelectorAll("li").forEach((li, j) => li.classList.toggle("active", j === i));
    showMain(leaves[i], p.model_version, undefined, i);
  };
  leaves.forEach((l, i) => {
    const [x0, y0, x1, y1] = l.box;
    const g = document.createElementNS(SVG_NS, "g");
    g.setAttribute("class", `leafbox ${leafStatus(l)}`);
    const r = document.createElementNS(SVG_NS, "rect");
    Object.entries({ x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: unit, "stroke-width": unit * 0.6 })
      .forEach(([k, v]) => r.setAttribute(k, v));
    const tag = document.createElementNS(SVG_NS, "rect");
    Object.entries({ x: x0, y: y0, width: unit * 6, height: unit * 6, rx: unit }).forEach(([k, v]) => tag.setAttribute(k, v));
    tag.setAttribute("class", "tag");
    const t = document.createElementNS(SVG_NS, "text");
    Object.entries({ x: x0 + unit * 3, y: y0 + unit * 4.4, "font-size": unit * 4.4 }).forEach(([k, v]) => t.setAttribute(k, v));
    t.textContent = l.index;
    g.append(r, tag, t);
    g.addEventListener("click", () => select(i));
    svg.appendChild(g);
    const li = document.createElement("li");
    li.className = leafStatus(l);
    li.tabIndex = 0;
    li.innerHTML = `<span class="num">${l.index}</span><span class="name">${escapeHtml(leafText(l))}</span>` +
      `<span class="pct">${leafStatus(l) === "unknown" ? "" : pct(l.confidence)}</span>`;
    li.addEventListener("click", () => select(i));
    li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(i); } });
    list.appendChild(li);
  });
  const main = leaves.findIndex((l) => l.label === p.label && Math.abs(l.confidence - p.confidence) < 1e-6);
  $("main-leaf").textContent = `lá số ${main >= 0 ? main + 1 : 1}`;
  svg.querySelectorAll("g")[Math.max(0, main)].classList.add("active");
  list.querySelectorAll("li")[Math.max(0, main)].classList.add("active");
}

function showPrediction(p) {
  $("result").hidden = false;
  showLeaves(p);
  const main = (p.leaves || []).findIndex((l) => l.label === p.label && Math.abs(l.confidence - p.confidence) < 1e-6);
  showMain(p, p.model_version, p.heatmap_png || null, (p.leaves || []).length >= 2 ? Math.max(0, main) : null);
}

// Big label, confidence bar, top-3 and heatmap for the whole image or for one leaf (leafIdx).
function showMain(p, modelVersion, heatmapPng, leafIdx) {
  const label = $("label");
  const prefix = leafIdx === null ? "" : `Lá ${leafIdx + 1}: `;
  label.textContent = prefix + (p.label === "unknown"
    ? (p.is_ood ? (leafIdx === null ? "Chưa chẩn đoán được ảnh này" : "Chưa chẩn đoán được") : "Chưa chắc chắn")
    : (LABEL_VI[p.label] || p.label_vi))
    // multi-label model: other diseases seen on the same leaf
    + (p.label === "unknown" ? "" : (p.also_present || []).map((d) => ` + ${LABEL_VI[d] || d}`).join(""));
  $("ood-note").hidden = !p.is_ood;
  label.className = `label ${p.label}`;
  $("bar-fill").style.width = `${Math.round(p.confidence * 100)}%`;
  document.querySelector(".bar").setAttribute("aria-valuenow", Math.round(p.confidence * 100));
  $("confidence").textContent = `Độ tin cậy: ${pct(p.confidence)}`;
  $("topk").innerHTML = p.top_k.map((s) => `<li>${escapeHtml(LABEL_VI[s.label] || s.label)}: ${pct(s.score)}</li>`).join("");
  $("model").textContent = `Model: ${modelVersion}`;
  // The API returns one heatmap (whole image, or the main leaf); keep showing it only for that view.
  if (heatmapPng !== undefined) { // undefined = a leaf picked from the list: keep the API heatmap
    $("heatmap-box").dataset.leaf = leafIdx === null ? "" : String(leafIdx);
    $("heatmap-box").hidden = !heatmapPng;
    if (heatmapPng) $("heatmap").src = `data:image/png;base64,${heatmapPng}`;
    $("heatmap-caption").textContent = leafIdx === null ? "Vùng đỏ = nơi model chú ý" : `Vùng model chú ý trên lá ${leafIdx + 1}`;
  } else {
    const hb = $("heatmap-box");
    hb.hidden = !$("heatmap").src || hb.dataset.leaf !== String(leafIdx);
  }
}

function setImage(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png)$/.test(file.type)) { addError("Chỉ hỗ trợ ảnh JPEG hoặc PNG."); return; }
  const dt = new DataTransfer();
  dt.items.add(file);
  $("image").files = dt.files;
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("upload-hint").textContent = file.name;
  $("diagnose").disabled = false;
}
$("image").addEventListener("change", () => setImage($("image").files[0]));
const dz = $("dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => setImage(e.dataTransfer.files[0]));

$("diagnose").addEventListener("click", async () => {
  const f = $("image").files[0];
  if (!f) return;
  const q = $("question").value.trim();
  const form = new FormData();
  form.append("image", f);
  form.append("question", q);
  if (sessionId) form.append("session_id", sessionId);
  const btn = $("diagnose");
  btn.disabled = true;
  btn.textContent = "Đang chẩn đoán…";
  addNode(userMessageNode(q || "Chẩn đoán giúp tôi ảnh lá này", $("preview").src));
  const typing = addTyping("Đang tìm từng lá và phân tích ảnh…");
  try {
    const res = await callApi("/diagnose", { method: "POST", body: form });
    typing.remove();
    setSession(res.session_id);
    rememberSession(res.session_id, q || `Ảnh lá – ${LABEL_VI[res.prediction.label] || res.prediction.label}`, res.prediction.label);
    showPrediction(res.prediction);
    addNode(botMessageNode(res));
    $("question").value = "";
  } catch (e) {
    typing.remove();
    addError(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "🔍 Chẩn đoán";
  }
});

// ------------------------------------------------------------------ chat
async function sendChat(q) {
  if (!q) return;
  addNode(userMessageNode(q));
  const typing = addTyping("Đang soạn câu trả lời…");
  try {
    const res = await callApi("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, session_id: sessionId }),
    });
    typing.remove();
    setSession(res.session_id);
    rememberSession(res.session_id, q);
    addNode(botMessageNode(res));
  } catch (e) {
    typing.remove();
    addError(e.message);
  }
}
$("chat-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const q = $("chat-input").value.trim();
  $("chat-input").value = "";
  sendChat(q);
});

function resetSession() {
  setSession(null);
  showEmptyChat();
  $("result").hidden = true;
  $("leaves").hidden = true;
  $("ood-note").hidden = true;
  $("image").value = "";
  $("preview").hidden = true;
  $("upload-hint").innerHTML = "📷 Chạm để chụp / chọn ảnh, hoặc kéo thả vào đây<br><small>JPEG/PNG, tối đa 10 MB</small>";
  $("question").value = "";
  $("diagnose").disabled = true;
}
$("reset").addEventListener("click", resetSession);

// ------------------------------------------------------------------ history
async function fetchHistory(id) {
  return (await callApi(`/history/${encodeURIComponent(id)}`)).messages;
}
function renderMessagesInto(container, messages, feedback) {
  for (const m of messages) {
    container.appendChild(m.role === "user" ? userMessageNode(m.content) : botMessageNode({ ...m, answer: m.content }, { feedback }));
  }
}
async function resumeSession(id, navigate = true) {
  resetSession();
  setSession(id);
  if (navigate) location.hash = "#diagnose";
  try {
    const msgs = await fetchHistory(id);
    clearEmpty();
    renderMessagesInto($("messages"), msgs, true);
    const lastPred = [...msgs].reverse().find((m) => m.prediction);
    if (lastPred) showPrediction(lastPred.prediction);
    scrollChat();
  } catch (e) {
    addError(e.message);
  }
}
function renderHistory() {
  const list = loadSessions();
  const ul = $("history-list");
  ul.innerHTML = "";
  $("history-empty").hidden = list.length > 0;
  for (const s of list) {
    const li = document.createElement("li");
    li.innerHTML = `
      <div class="h-row">
        <div>
          <div class="h-title">${escapeHtml(s.title)}</div>
          <div class="small muted">${fmtTime(s.updated)}${s.label ? ` · ${escapeHtml(LABEL_VI[s.label] || s.label)}` : ""}</div>
        </div>
        <div class="h-actions">
          <button class="ghost small-btn view">Xem</button>
          <button class="primary small-btn resume">Tiếp tục</button>
        </div>
      </div>`;
    li.querySelector(".resume").addEventListener("click", () => resumeSession(s.id));
    li.querySelector(".view").addEventListener("click", async (ev) => {
      const open = li.querySelector(".h-detail");
      if (open) { open.remove(); ev.target.textContent = "Xem"; return; }
      ev.target.textContent = "Ẩn";
      const box = document.createElement("div");
      box.className = "h-detail";
      box.textContent = "Đang tải…";
      li.appendChild(box);
      try {
        const msgs = await fetchHistory(s.id);
        box.textContent = msgs.length ? "" : "Không còn dữ liệu cho phiên này.";
        renderMessagesInto(box, msgs, false);
      } catch (e) {
        box.textContent = e.message;
      }
    });
    ul.appendChild(li);
  }
}
$("history-clear").addEventListener("click", () => {
  if (confirm("Xoá danh sách phiên trên trình duyệt này? (Dữ liệu trên máy chủ không bị xoá)")) {
    saveSessions([]);
    renderHistory();
  }
});

// ------------------------------------------------------------------ library
let libraryLoaded = false;
async function loadLibrary() {
  if (libraryLoaded) return;
  const box = $("library");
  try {
    const { documents } = await callApi("/knowledge");
    const order = ["rust", "cercospora", "phoma", "miner", "general"];
    documents.sort((a, b) => (order.indexOf(a.disease) + 99) % 99 - (order.indexOf(b.disease) + 99) % 99);
    box.innerHTML = "";
    for (const d of documents) {
      const div = document.createElement("article");
      div.className = "doc";
      const badge = d.status !== "verified" ? '<span class="badge">chưa kiểm chứng</span>' : "";
      div.innerHTML = `<h3>${escapeHtml(d.title)}${badge}</h3>
        <div class="small muted">${escapeHtml(d.source || "")}</div>
        ${d.sections.map((s, i) => `<details${i === 0 ? " open" : ""}><summary>${escapeHtml(s.section)}</summary><div class="doc-text">${renderMarkdown(s.text)}</div></details>`).join("")}
        <button class="ghost ask">💬 Hỏi trợ lý về chủ đề này</button>`;
      div.querySelector(".ask").addEventListener("click", () => {
        location.hash = "#diagnose";
        const name = LABEL_VI[d.disease] && d.disease !== "general" ? LABEL_VI[d.disease] : d.title;
        sendChat(`Cho tôi biết về ${name.toLowerCase()} và cách phòng trị.`);
      });
      box.appendChild(div);
    }
    libraryLoaded = true;
  } catch (e) {
    box.innerHTML = `<p class="no-data">${escapeHtml(e.message)}</p>`;
  }
}

// ------------------------------------------------------------------ stats
const tip = $("tooltip");
function bindTip(el, html) {
  el.addEventListener("mousemove", (e) => {
    tip.innerHTML = html;
    tip.hidden = false;
    const x = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = `${x}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  el.addEventListener("mouseleave", () => (tip.hidden = true));
}
function niceMax(v) {
  if (v <= 4) return 4;
  const p = 10 ** Math.floor(Math.log10(v));
  const m = Math.ceil(v / p) * p;
  return m % 2 ? m + p : m; // even, so the middle tick is a whole number
}
function drawDays(days) {
  const box = $("chart-days");
  const max = niceMax(Math.max(1, ...days.map((d) => Math.max(d.diagnose, d.chat))));
  const ticks = [0, max / 2, max];
  const every = Math.ceil(days.length / 7);
  box.innerHTML = `
    <div class="cols-wrap">
      <div class="axis-y">${ticks.map((t) => `<span style="bottom:${(t / max) * 100}%">${Math.round(t)}</span>`).join("")}</div>
      <div class="cols">${ticks.slice(1).map((t) => `<div class="gridline" style="bottom:${(t / max) * 100}%"></div>`).join("")}</div>
    </div>
    <div class="axis-x">${days.map((d, i) => `<span>${i % every === 0 ? d.date.slice(8) + "/" + d.date.slice(5, 7) : ""}</span>`).join("")}</div>`;
  const cols = box.querySelector(".cols");
  for (const d of days) {
    const g = document.createElement("div");
    g.className = "col-g";
    g.innerHTML = `<i class="s1" style="height:${(d.diagnose / max) * 100}%"></i><i class="s2" style="height:${(d.chat / max) * 100}%"></i>`;
    bindTip(g, `<b>${d.date.slice(8)}/${d.date.slice(5, 7)}</b><br>Chẩn đoán ảnh: ${d.diagnose}<br>Hỏi đáp: ${d.chat}`);
    cols.appendChild(g);
  }
  $("days-table").innerHTML = `<tr><th>Ngày</th><th>Chẩn đoán ảnh</th><th>Hỏi đáp</th></tr>` +
    days.map((d) => `<tr><td>${d.date}</td><td>${d.diagnose}</td><td>${d.chat}</td></tr>`).join("");
}
function drawHBars(id, counts, names) {
  const box = $(id);
  const entries = Object.entries(counts);
  if (!entries.length) { box.innerHTML = '<p class="no-data">Chưa có dữ liệu trong khoảng này.</p>'; return; }
  const total = entries.reduce((s, [, v]) => s + v, 0);
  const max = Math.max(...entries.map(([, v]) => v));
  box.innerHTML = "";
  for (const [k, v] of entries) {
    const row = document.createElement("div");
    row.className = "hbar";
    row.innerHTML = `<span>${escapeHtml(names[k] || k)}</span><div class="track"><div class="fill" style="width:${(v / max) * 100}%"></div></div><span class="n">${v}</span>`;
    bindTip(row, `<b>${escapeHtml(names[k] || k)}</b><br>${v} lượt (${pct(v / total)})`);
    box.appendChild(row);
  }
}
async function loadStats() {
  const days = $("stats-days").value;
  const token = sessionStorage.getItem("coffeedoc_admin") || "";
  try {
    const s = await callApi(`/stats?days=${days}`, { headers: token ? { "X-Admin-Token": token } : {} });
    $("admin-form").hidden = true;
    $("stats-body").hidden = false;
    const tiles = [
      ["Lượt chẩn đoán ảnh", s.diagnoses],
      ["Lượt hỏi đáp", s.chats],
      ["Phiên người dùng", s.sessions],
      ["Đánh giá hữu ích", s.feedback.count ? pct(s.feedback.helpful_rate) : "–"],
      ["Độ trễ p95", s.latency_ms.p95 == null ? "–" : `${Math.round(s.latency_ms.p95)} ms`],
    ];
    $("tiles").innerHTML = tiles.map(([k, v]) => `<div class="tile"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("");
    drawDays(s.by_day);
    drawHBars("chart-labels", s.by_label, LABEL_VI);
    drawHBars("chart-routes", s.by_route, ROUTE_VI);
    const rows = [
      ["Ảnh chưa chắc chắn (unknown)", pct(s.unknown_rate)],
      ["Ảnh khác dữ liệu huấn luyện (OOD)", pct(s.ood_rate)],
      ["Độ tin cậy trung bình", pct(s.mean_confidence)],
      ["Độ trễ p50", s.latency_ms.p50 == null ? "–" : `${Math.round(s.latency_ms.p50)} ms`],
      ["Câu thuốc bị chặn (ngoài danh mục)", s.violations],
      ["Số lượt đánh giá 👍/👎", s.feedback.count],
      ["Cơ sở dữ liệu", s.backend],
    ];
    $("quality").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  } catch (e) {
    if (e.status === 401) {
      $("stats-body").hidden = true;
      $("admin-form").hidden = false;
    } else {
      $("stats-body").hidden = true;
      $("tiles").innerHTML = "";
      $("admin-form").hidden = true;
      alert(e.message);
    }
  }
}
$("stats-days").addEventListener("change", loadStats);
$("stats-refresh").addEventListener("click", loadStats);
$("admin-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  sessionStorage.setItem("coffeedoc_admin", $("admin-token").value);
  loadStats();
});

// ------------------------------------------------------------------ boot
setSession(sessionId);
showEmptyChat();
if (sessionId) resumeSession(sessionId, false);
showTab();
checkHealth();
setInterval(checkHealth, 30000);
