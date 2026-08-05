/* ============================
   QurexAI Nexus — renderer.js (FIXED & COMPLETED)
   ============================ */

function getTime() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function escapeHtml(s) {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

/* ---------------- SCROLL ---------------- */

function scrollToBottom() {
  const chatContainer = document.getElementById('chatContainer');
  if (chatContainer) {
    chatContainer.scrollTop = chatContainer.scrollHeight;
  }
}

/* ---------------- UTILITIES ---------------- */

function showToast(message, duration = 2500) {
  const toast = document.getElementById('toast');
  toast.textContent = message;
  toast.classList.add('show');
  setTimeout(() => toast.classList.remove('show'), duration);
}

/* ---------------- INPUT ---------------- */

function handleInput(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 140) + 'px';

  const cc = document.getElementById('charCounter');
  if (!cc) return;

  const len = el.value.length;
  cc.textContent = `${len} / 4000`;

  cc.classList.remove('warn', 'over');
  if (len > 3000) cc.classList.add('warn');
  if (len > 4000) cc.classList.add('over');
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendQuery();
  }
}

/* ---------------- MARKDOWN PARSER ---------------- */

function parseMarkdown(text) {
  let safe = text;

  // 1. Fix backend HTML quotes
  safe = safe.replace(/&#x27;/g, "'").replace(/&#039;/g, "'").replace(/&quot;/g, '"');

  // 2. Code blocks (```code```)
  safe = safe.replace(/```(\w*)\n?([\s\S]*?)```/g, function(match, lang, code) {
    return '<pre style="background: var(--surface-3); border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin: 8px 0; overflow-x: auto; font-family: var(--mono); font-size: 13px;"><code>' + escapeHtml(code.trim()) + '</code></pre>';
  });

  // 3. Inline code (`code`)
  safe = safe.replace(/`([^`]+)`/g, '<code style="background: var(--surface-3); padding: 2px 6px; border-radius: 4px; font-family: var(--mono); font-size: 13px;">$1</code>');

  // 4. Headers (### h3, ## h2, # h1)
  safe = safe.replace(/^### (.+)$/gm, '<h3 style="margin: 10px 0 5px; font-size: 1.05em; color: var(--accent);">$1</h3>');
  safe = safe.replace(/^## (.+)$/gm, '<h2 style="margin: 12px 0 6px; font-size: 1.15em; color: var(--tx-1);">$1</h2>');
  safe = safe.replace(/^# (.+)$/gm, '<h1 style="margin: 14px 0 8px; font-size: 1.25em; color: var(--tx-1);">$1</h1>');

  // 5. Bold (**text**)
  safe = safe.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

  // 6. Italic (*text*)
  safe = safe.replace(/\*([^*]+)\*/g, '<em>$1</em>');

  // 7. Numbered lists (1. item)
  safe = safe.replace(/^(\d+)\. (.+)$/gm, '<div style="margin-left: 16px; margin-bottom: 2px;"><strong>$1.</strong> $2</div>');

  // 8. Bullet lists (- item)
  safe = safe.replace(/^[-•] (.+)$/gm, '<div style="margin-left: 16px; margin-bottom: 2px;">• $1</div>');

  // 9. Line breaks
  safe = safe.replace(/\n/g, '<br>');

  return safe;
}

/* ---------------- MESSAGES ---------------- */

function hideWelcomeScreen() {
  const welcome = document.getElementById('welcomeScreen');
  if (welcome) {
    welcome.classList.add('hidden');
  }
}

function appendMsg(type, who, text) {
  hideWelcomeScreen();

  const box = document.getElementById('messages');

  const el = document.createElement('div');
  el.className = `message-group ${type}`;

  const content = who === 'You' ? escapeHtml(text).replace(/\n/g, '<br>') : parseMarkdown(text);

  el.innerHTML = `
    <div class="msg-header">
      <div class="msg-avatar">${who === 'You' ? 'U' : 'Q'}</div>
      <div class="msg-who">${who}</div>
      <div class="msg-time">${getTime()}</div>
    </div>
    <div class="msg-bubble">${content}</div>
  `;

  // Store original HTML for search restore
  const bubble = el.querySelector('.msg-bubble');
  if (bubble) {
    bubble.dataset.originalHtml = content;
  }

  box.appendChild(el);

  if (who !== 'You' && window.renderMathInElement) {
    try {
      renderMathInElement(el, {
        delimiters: [
          {left: '$$', right: '$$', display: true},
          {left: '\\[', right: '\\]', display: true},
          {left: '$', right: '$', display: false},
          {left: '\\(', right: '\\)', display: false}
        ],
        throwOnError: false
      });
    } catch (e) {
      console.error("Math rendering error:", e);
    }
  }

  scrollToBottom();
}

let currentImageBase64 = null;

/* ---------------- SEND QUERY ---------------- */

async function sendQuery() {
  const inp = document.getElementById('queryInput');
  const q = inp.value.trim();
  if (!q && !currentImageBase64) return;

  // User message
  let displayMsg = q;
  if (currentImageBase64) {
    displayMsg += `\n[Image Attached]`;
  }
  appendMsg('user', 'You', displayMsg);

  inp.value = '';
  inp.style.height = 'auto';

  // Reset char counter
  const cc = document.getElementById('charCounter');
  if (cc) cc.textContent = '0 / 4000';

  // Typing indicator
  const typing = document.createElement('div');
  typing.className = 'message-group ai typing-group';
  typing.innerHTML = `
    <div class="msg-header">
      <div class="msg-avatar">Q</div>
      <div class="msg-who">QurexAI</div>
      <div class="msg-time">thinking...</div>
    </div>
    <div class="typing-bubble">
      <div class="typing-dot"></div>
      <div class="typing-dot"></div>
      <div class="typing-dot"></div>
    </div>
  `;

  const box = document.getElementById('messages');
  box.appendChild(typing);
  scrollToBottom();

  try {
    const payload = { question: q };
    if (currentImageBase64) {
      payload.image_base64 = currentImageBase64;
    }

    // Automatically use the network IP or domain the user is connected to
    const API_URL = '/api/v1/query';

    const res = await fetch(API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    box.removeChild(typing);
    appendMsg('ai', 'QurexAI', data.answer || "I couldn't process that.");
    saveToHistory(q, data.answer || "");
    removeAttachment(); // Clear attachment after send
  } catch (err) {
    if (box.contains(typing)) box.removeChild(typing);
    appendMsg('ai', 'System', 'Backend not connected. Please start the server with: python main.py');
  }
}

/* ---------------- SIDEBAR & UI CONTROLS ---------------- */

let chatHistory = JSON.parse(localStorage.getItem('qurexHistory')) || [];

// Migrate legacy flat history to session structure if needed
if (chatHistory.length > 0 && !chatHistory[0].id) {
  chatHistory = [{
    id: Date.now(),
    title: chatHistory[0].q || "Legacy Session",
    messages: chatHistory
  }];
  localStorage.setItem('qurexHistory', JSON.stringify(chatHistory));
}

let currentSessionId = chatHistory.length > 0 ? chatHistory[chatHistory.length - 1].id : Date.now();

function saveToHistory(q, a) {
  let session = chatHistory.find(s => s.id === currentSessionId);
  if (!session) {
    session = { id: currentSessionId, title: q, messages: [] };
    chatHistory.push(session);
  }
  session.messages.push({ q, a, time: new Date().toISOString() });
  localStorage.setItem('qurexHistory', JSON.stringify(chatHistory));
  renderHistory();
}

function renderHistory() {
  const list = document.getElementById('historyList');
  if (chatHistory.length === 0) {
    list.innerHTML = `
      <div class="history-empty">
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
        </svg>
        <p>No sessions yet</p>
      </div>`;
  } else {
    list.innerHTML = '';
    // Show newest first
    [...chatHistory].reverse().forEach(session => {
      if (!session.messages || session.messages.length === 0) return;
      
      const el = document.createElement('div');
      el.className = 'history-item';
      const latestMsg = session.messages[session.messages.length - 1];
      const d = latestMsg.time ? new Date(latestMsg.time) : new Date();
      
      let displayTitle = session.title || session.messages[0].q || "Conversation";
      displayTitle = displayTitle.trim();
      
      if (displayTitle.startsWith('{') || displayTitle.startsWith('[')) {
          displayTitle = "System Dataset Upload";
      } else if (displayTitle.length > 35) {
          displayTitle = displayTitle.substring(0, 35) + "...";
      }
      
      el.innerHTML = `
        <div class="hist-icon">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" /></svg>
        </div>
        <div class="hist-text">
          <div class="hist-q">${escapeHtml(displayTitle)}</div>
          <div class="hist-meta">${session.messages.length} msg(s) • ${d.toLocaleDateString()} ${d.toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}</div>
        </div>
      `;
      list.appendChild(el);
    });
  }
  updateStats();
}

function updateStats() {
  const statMsgs = document.getElementById('statMsgs');
  const statSessions = document.getElementById('statSessions');
  const statTokens = document.getElementById('statTokens');
  
  let totalMsgs = 0;
  let tokens = 0;
  
  chatHistory.forEach(s => {
    if (s.messages) {
      totalMsgs += s.messages.length * 2;
      s.messages.forEach(m => {
        tokens += Math.floor(((m.q || "").length + (m.a || "").length) / 4);
      });
    }
  });
  
  if (statMsgs) statMsgs.textContent = totalMsgs;
  if (statSessions) statSessions.textContent = chatHistory.length;
  if (statTokens) statTokens.textContent = tokens;
}

function toggleSidebar() {
  document.getElementById('sidebar').classList.toggle('collapsed');
}

function newChat() {
  document.getElementById('messages').innerHTML = '';
  document.getElementById('sessionTitle').textContent = 'New Conversation';
  currentSessionId = Date.now();
  
  // Show welcome screen again
  const welcome = document.getElementById('welcomeScreen');
  if (welcome) welcome.classList.remove('hidden');
  
  showToast('New conversation started');
}

function clearChat() {
  document.getElementById('messages').innerHTML = '';
  document.getElementById('sessionTitle').textContent = 'New Conversation';
  
  // Show welcome screen again
  const welcome = document.getElementById('welcomeScreen');
  if (welcome) welcome.classList.remove('hidden');
  
  showToast('Chat cleared');
}

function selectModel(btn, modelName) {
  document.querySelectorAll('.model-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('modelName').textContent = modelName;
  showToast(`Switched to ${modelName}`);
}

function clearHistory() {
  if (confirm('Clear all chat history?')) {
    chatHistory = [];
    localStorage.removeItem('qurexHistory');
    renderHistory();
    showToast('History cleared');
  }
}

function copyConversation() {
  const messages = document.getElementById('messages').innerText;
  navigator.clipboard.writeText(messages).then(() => {
    showToast('Conversation copied to clipboard');
  });
}

function exportChat() {
  const data = {
    timestamp: new Date().toISOString(),
    messages: Array.from(document.querySelectorAll('.message-group')).map(m => ({
      role: m.classList.contains('user') ? 'user' : 'assistant',
      content: m.querySelector('.msg-bubble').innerText
    }))
  };

  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `qurexai-chat-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  showToast('Chat exported');
}

function toggleTheme() {
  document.body.classList.toggle('dark');
  const isDark = document.body.classList.contains('dark');
  localStorage.setItem('theme', isDark ? 'dark' : 'light');
  showToast(isDark ? 'Dark mode enabled' : 'Light mode enabled');
}

/* ---------------- SEARCH ---------------- */

let currentSearchTerm = '';

function openSearch() {
  const searchBar = document.getElementById('searchBar');
  searchBar.classList.add('open');
  document.getElementById('searchInput').focus();
}

function closeSearch() {
  const searchBar = document.getElementById('searchBar');
  searchBar.classList.remove('open');
  document.getElementById('searchInput').value = '';
  currentSearchTerm = '';

  // Restore original HTML for all bubbles
  document.querySelectorAll('.msg-bubble').forEach(bubble => {
    if (bubble.dataset.originalHtml) {
      bubble.innerHTML = bubble.dataset.originalHtml;
    }
  });
  document.getElementById('searchCount').textContent = '';
}

function searchMessages() {
  const term = document.getElementById('searchInput').value.toLowerCase().trim();
  currentSearchTerm = term;
  let matchCount = 0;

  document.querySelectorAll('.msg-bubble').forEach(bubble => {
    // Always restore original HTML first, then highlight on top
    const original = bubble.dataset.originalHtml || bubble.innerHTML;
    
    if (!term) {
      bubble.innerHTML = original;
      return;
    }

    const text = bubble.textContent;
    if (text.toLowerCase().includes(term)) {
      matchCount++;
      // Highlight in the original HTML (safe approach using text content)
      const regex = new RegExp(`(${term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi');
      bubble.innerHTML = original.replace(regex, '<span class="highlight">$1</span>');
    } else {
      bubble.innerHTML = original;
    }
  });

  document.getElementById('searchCount').textContent = term ? `${matchCount} found` : '';
}

/* ---------------- MODE & TOOLS ---------------- */

function setMode(mode, btn) {
  document.querySelectorAll('.tool-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('modeTag').textContent = mode.charAt(0).toUpperCase() + mode.slice(1);
}

function updateTemp(val) {
  document.getElementById('tempVal').textContent = (val / 100).toFixed(1);
}

/* ---------------- ATTACHMENTS & VOICE ---------------- */

function triggerFileInput() {
  document.getElementById('fileInput').click();
}

function handleFileAttach(e) {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = function(event) {
    currentImageBase64 = event.target.result; // Data URL format
    document.getElementById('attachName').textContent = file.name;
    document.getElementById('attachmentPreview').style.display = 'block';
    showToast(`Attached: ${file.name}`);
  };
  reader.readAsDataURL(file);
}

function removeAttachment() {
  currentImageBase64 = null;
  document.getElementById('attachmentPreview').style.display = 'none';
  document.getElementById('fileInput').value = '';
}

function toggleVoice() {
  const btn = document.getElementById('voiceBtn');
  btn.classList.toggle('recording');
  if (btn.classList.contains('recording')) {
    showToast('Voice input started (demo)');
    // In real app: start speech recognition
  } else {
    showToast('Voice input stopped');
  }
}

function useChip(el) {
  const inp = document.getElementById('queryInput');
  inp.value = el.textContent;
  handleInput(inp);
  sendQuery();
}

/* ---------------- INIT ---------------- */

document.addEventListener('DOMContentLoaded', () => {
  const inp = document.getElementById('queryInput');
  if (inp) {
    inp.addEventListener('input', () => handleInput(inp));
  }

  // Load saved theme
  if (localStorage.getItem('theme') === 'dark') {
    document.body.classList.add('dark');
  }

  // Load history
  renderHistory();

  // Time greeting
  const hour = new Date().getHours();
  let greeting = 'day';
  if (hour < 12) greeting = 'morning';
  else if (hour < 17) greeting = 'afternoon';
  else greeting = 'evening';
  document.getElementById('timeGreeting').textContent = greeting;

  // Ctrl+F keyboard shortcut for search
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'f') {
      e.preventDefault();
      openSearch();
    }
    if (e.key === 'Escape') {
      closeSearch();
    }
  });

  showToast('QurexAI Nexus Pro ready', 1800);
});