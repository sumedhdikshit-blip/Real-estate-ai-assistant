/**
 * PropAI — Real Estate Assistant
 * script.js: Handles all frontend logic
 * - Chat UI rendering
 * - API calls to FastAPI backend
 * - Chat history management
 * - Mobile sidebar toggle
 */

// ─────────────────────────────────────────────
// CONFIGURATION
// ─────────────────────────────────────────────
const API_BASE = (window.PROPAI_API_BASE || "").replace(/\/$/, ""); // "" = same address as the page; set in config.js when the API is hosted elsewhere

// ─────────────────────────────────────────────
// DOM REFERENCES
// ─────────────────────────────────────────────
const chatMessages   = document.getElementById("chatMessages");
const welcomeScreen  = document.getElementById("welcomeScreen");
const userInput      = document.getElementById("userInput");
const sendBtn        = document.getElementById("sendBtn");
const clearBtn       = document.getElementById("clearBtn");
const menuToggle     = document.getElementById("menuToggle");
const sidebar        = document.querySelector(".sidebar");
const sidebarOverlay = document.getElementById("sidebarOverlay");
const statusDot      = document.getElementById("statusDot");
const statusText     = document.getElementById("statusText");
const sourceList     = document.getElementById("sourceList");

// ─────────────────────────────────────────────
// STATE
// ─────────────────────────────────────────────
let chatHistory = []; // Stores {role, content} objects for multi-turn context
let isLoading   = false;

// ─────────────────────────────────────────────
// INIT: Check backend status on page load
// ─────────────────────────────────────────────
async function checkStatus() {
  // The free host sleeps when idle, so the first request can take up to a minute. Keep trying and say so.
  let data = null;
  const wakingTimer = setTimeout(() => {
    statusText.textContent = "Waking up…";
    sourceList.innerHTML = `<li class="waking-note">The free server was asleep and is starting now. This can take up to a minute the first time.</li>`;
  }, 3000);
  for (let attempt = 0; attempt < 20 && !data; attempt++) {
    try {
      const res = await fetch(`${API_BASE}/status`);
      if (res.ok) data = await res.json();
    } catch (err) { /* not up yet */ }
    if (!data) await new Promise(r => setTimeout(r, 4000));
  }
  clearTimeout(wakingTimer);
  try {
    if (!data) throw new Error("backend unreachable");

    // Update status indicator
    statusDot.classList.add("online");
    statusText.textContent = "Online";

    // Render knowledge sources in sidebar
    renderSourceList(data.sources || []);
  } catch (err) {
    statusDot.classList.add("offline");
    statusText.textContent = "Offline";
    sourceList.innerHTML = `
      <li class="source-item" style="color: #cf6679;">
        Cannot reach backend. Start the FastAPI server.
      </li>`;
  }
}

/**
 * Renders the list of knowledge sources in the sidebar.
 * @param {Array} sources - Array of {name, url} objects
 */
function renderSourceList(sources) {
  sourceList.innerHTML = sources.map(src => `
    <li class="source-item">
      ${src.url
        ? `<a href="${escapeAttr(src.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(src.name)}</a>`
        : `<span class="src-name">${escapeHtml(src.name)}</span>`}
      <span class="src-desc">${escapeHtml(src.description || src.url || "")}</span>
    </li>
  `).join("");
}

/** Only allow http(s) links, so a bad URL can never run script */
function escapeAttr(url) {
  return /^https?:\/\//i.test(url) ? escapeHtml(url) : "#";
}

// ─────────────────────────────────────────────
// SEND MESSAGE
// ─────────────────────────────────────────────
async function sendMessage(text) {
  const question = (text || userInput.value).trim();
  if (!question || isLoading) return;

  // Clear input & hide welcome screen
  userInput.value = "";
  autoResize();
  hideWelcome();

  // Render user's message
  appendMessage("user", question);

  // Add to history
  chatHistory.push({ role: "user", content: question });

  // Show loading indicator
  const typingId = showTypingIndicator();
  setLoading(true);

  try {
    // POST to /chat endpoint
    const response = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: question,
        chat_history: chatHistory.slice(-10).map(m => ({ role: m.role, content: m.content.slice(0, 600) })) // last 10 messages, each shortened
      })
    });

    if (!response.ok) {
      // Friendly messages instead of raw server text
      if (response.status === 429) throw new Error("You are asking too fast. Please wait a minute and try again.");
      if (response.status === 422) throw new Error("Please type a question between 1 and 500 characters.");
      throw new Error("Something went wrong on the server. Please try again in a moment.");
    }

    const data = await response.json();

    // Remove typing indicator
    removeTypingIndicator(typingId);

    // Render AI response
    appendAIMessage(data.answer, data.sources, data.model_used, data.mode, data.disclaimer);

    // Add AI response to history
    chatHistory.push({ role: "assistant", content: data.answer });

  } catch (err) {
    removeTypingIndicator(typingId);
    appendErrorMessage(err.message);
  } finally {
    setLoading(false);
  }
}

// ─────────────────────────────────────────────
// RENDER HELPERS
// ─────────────────────────────────────────────

/**
 * Appends a user message bubble to the chat.
 */
function appendMessage(role, content) {
  const row = document.createElement("div");
  row.className = `message-row ${role}`;
  row.innerHTML = `
    <div class="avatar ${role}">
      <i class="ph-bold ${role === "user" ? "ph-user" : "ph-robot"}"></i>
    </div>
    <div class="bubble ${role}">${escapeHtml(content)}</div>
  `;
  chatMessages.appendChild(row);
  scrollToBottom();
}

/**
 * Appends the AI's response bubble with formatted text + sources.
 * @param {string} answer - The AI's response text
 * @param {Array}  sources - Array of source objects
 * @param {string} model - Model name string
 */
function appendAIMessage(answer, sources, model, mode, disclaimer) {
  const row = document.createElement("div");
  row.className = "message-row ai";

  // Format the answer: convert markdown-ish bold & bullets to HTML (text is escaped first)
  const formattedAnswer = formatAnswer(answer);

  // Sources: the passages the answer was built from. Cited ones [1], [2] are highlighted.
  const sourcesHtml = sources && sources.length ? `
    <div class="sources-section">
      <div class="sources-label"><i class="ph-bold ph-books"></i> Sources used</div>
      <div class="sources-chips">
        ${sources.map((s, i) => `
          <span class="source-chip ${s.cited ? "cited" : ""}" title="${escapeHtml(s.snippet || "")}">
            <b>${i + 1}</b> ${escapeHtml(s.name)}
          </span>
        `).join("")}
      </div>
    </div>
  ` : "";

  const notes = {
    extractive: "The AI model is busy or off, so these are passages from the knowledge base. Try again in a minute for a written answer.",
    out_of_scope: "Outside my knowledge base, so no answer was generated."
  };
  const modeNote = notes[mode] ? `<div class="mode-note">${notes[mode]}</div>` : "";
  const disclaimerHtml = disclaimer && mode === "llm"
    ? `<div class="disclaimer">${escapeHtml(disclaimer)}</div>` : "";

  const modelBadge = model && model !== "none" ? `
    <div class="model-badge">
      <i class="ph-bold ph-cpu"></i> ${escapeHtml(model)}
    </div>
  ` : "";

  row.innerHTML = `
    <div class="avatar ai">
      <i class="ph-bold ph-robot"></i>
    </div>
    <div class="bubble ai">
      <div class="answer-text">${formattedAnswer}</div>
      ${modeNote}
      ${sourcesHtml}
      ${disclaimerHtml}
      ${modelBadge}
    </div>
  `;

  chatMessages.appendChild(row);
  scrollToBottom();
}

/**
 * Appends a red error bubble.
 */
function appendErrorMessage(msg) {
  const row = document.createElement("div");
  row.className = "message-row ai";
  row.innerHTML = `
    <div class="avatar ai"><i class="ph-bold ph-warning"></i></div>
    <div class="bubble error">
      <strong>Error:</strong> ${escapeHtml(msg)}
      <br><small>If this keeps happening, the server may be starting up or offline.</small>
    </div>
  `;
  chatMessages.appendChild(row);
  scrollToBottom();
}

/**
 * Shows animated typing dots while waiting for the API.
 * Returns a unique ID to remove the indicator later.
 */
function showTypingIndicator() {
  const id  = `typing-${Date.now()}`;
  const row = document.createElement("div");
  row.className = "message-row ai";
  row.id = id;
  row.innerHTML = `
    <div class="avatar ai"><i class="ph-bold ph-robot"></i></div>
    <div class="bubble ai">
      <div class="typing-indicator">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>
    </div>
  `;
  chatMessages.appendChild(row);
  scrollToBottom();
  return id;
}

function removeTypingIndicator(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

// ─────────────────────────────────────────────
// UTILITY FUNCTIONS
// ─────────────────────────────────────────────

/** Hides welcome screen once chat starts */
function hideWelcome() {
  if (welcomeScreen) {
    welcomeScreen.style.display = "none";
  }
}

/** Scrolls chat to the latest message */
function scrollToBottom() {
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

/** Disables/enables input while loading */
function setLoading(state) {
  isLoading = state;
  sendBtn.disabled = state;
  userInput.disabled = state;
  sendBtn.innerHTML = state
    ? `<i class="ph-bold ph-circle-notch" style="animation: spin 1s linear infinite;"></i>`
    : `<i class="ph-bold ph-paper-plane-tilt"></i>`;
}

/** Auto-resize textarea as user types */
function autoResize() {
  userInput.style.height = "auto";
  userInput.style.height = Math.min(userInput.scrollHeight, 120) + "px";
}

/** Escape HTML special characters to prevent XSS */
function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

/**
 * Small markdown renderer for AI answers: headings, tables, bullet and numbered lists,
 * **bold**, *italic* and [n] citations. The text is HTML-escaped first, so model output
 * can never inject HTML or scripts.
 */
function formatAnswer(text) {
  const inline = (t) => t
    .replace(/\[(\d+)\]/g, '<sup class="cite">$1</sup>')
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*?)\*(?!\*)/g, "$1<em>$2</em>");
  const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
  const isRule = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line);

  const lines = escapeHtml(text).replace(/\r/g, "").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    if (line.includes("|") && i + 1 < lines.length && isRule(lines[i + 1])) {   // table
      const head = cells(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(cells(lines[i++]));
      out.push('<div class="table-wrap"><table><thead><tr>' + head.map(c => `<th>${inline(c)}</th>`).join("") +
        "</tr></thead><tbody>" + rows.map(r => "<tr>" + r.map(c => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") +
        "</tbody></table></div>");
      continue;
    }
    const heading = line.match(/^#{1,4}\s+(.*)$/);
    if (heading) { out.push(`<h4>${inline(heading[1])}</h4>`); i++; continue; }

    const bullet = /^\s*[-•*]\s+/, numbered = /^\s*\d+[.)]\s+/;
    if (bullet.test(line) || numbered.test(line)) {                               // list
      const tag = bullet.test(line) ? "ul" : "ol", re = tag === "ul" ? bullet : numbered;
      const items = [];
      while (i < lines.length && re.test(lines[i])) {
        let item = lines[i++].replace(re, "");
        while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !bullet.test(lines[i]) && !numbered.test(lines[i])) item += " " + lines[i++].trim();
        items.push(item);
      }
      out.push(`<${tag}>` + items.map(t => `<li>${inline(t)}</li>`).join("") + `</${tag}>`);
      continue;
    }
    const para = [];                                                              // paragraph
    while (i < lines.length && lines[i].trim() && !/^#{1,4}\s/.test(lines[i]) && !bullet.test(lines[i]) &&
           !numbered.test(lines[i]) && !(lines[i].includes("|") && i + 1 < lines.length && isRule(lines[i + 1]))) {
      para.push(inline(lines[i++].trim()));
    }
    out.push(`<p>${para.join("<br>")}</p>`);
  }
  return out.join("");
}

/** Clear all chat messages and history */
function clearChat() {
  chatHistory = [];
  // Remove all message rows but keep welcome screen
  const rows = chatMessages.querySelectorAll(".message-row");
  rows.forEach(r => r.remove());
  // Re-show welcome screen
  if (welcomeScreen) welcomeScreen.style.display = "flex";
}

// ─────────────────────────────────────────────
// EVENT LISTENERS
// ─────────────────────────────────────────────

// Send on button click
sendBtn.addEventListener("click", () => sendMessage());

// Send on Enter (Shift+Enter = newline)
userInput.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// Auto-resize textarea
userInput.addEventListener("input", autoResize);

// Clear chat
clearBtn.addEventListener("click", clearChat);

// Quick question chips (sidebar)
document.querySelectorAll(".chip").forEach(chip => {
  chip.addEventListener("click", () => {
    const q = chip.dataset.q;
    if (q) sendMessage(q);
    // Close mobile sidebar
    sidebar.classList.remove("open");
    sidebarOverlay.classList.remove("active");
  });
});

// Mobile sidebar toggle
menuToggle.addEventListener("click", () => {
  sidebar.classList.toggle("open");
  sidebarOverlay.classList.toggle("active");
});
sidebarOverlay.addEventListener("click", () => {
  sidebar.classList.remove("open");
  sidebarOverlay.classList.remove("active");
});

// CSS spin animation for loading icon
const style = document.createElement("style");
style.textContent = `@keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }`;
document.head.appendChild(style);

// ─────────────────────────────────────────────
// STARTUP
// ─────────────────────────────────────────────
checkStatus(); // Check backend health and load sources on page load

// Shareable link: /?q=What%20is%20RERA asks that question as soon as the page opens.
(function askFromLink() {
  const q = new URLSearchParams(window.location.search).get("q");
  if (q && q.trim()) sendMessage(q.trim().slice(0, 500));
})();

// Dark / light mode: remembered in the browser. Dark is the default.
(function themeToggle() {
  const btn = document.getElementById("themeToggle");
  const icon = document.getElementById("themeIcon");
  if (!btn) return;
  const current = () => document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
  const paint = () => { icon.className = "ph-bold " + (current() === "light" ? "ph-moon" : "ph-sun"); };
  btn.addEventListener("click", () => {
    const next = current() === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("propai-theme", next); } catch (e) { /* private mode */ }
    paint();
  });
  paint();
})();
