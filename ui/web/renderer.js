/* ============================
   QurexAI Nexus — renderer.js (FIXED & COMPLETED)
   ============================ */

let currentMode = 'chat';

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

/* ---------------- MARKDOWN PARSER (Enhanced with Rich Tables) ---------------- */

function parseMarkdown(text) {
  let safe = text;

  // 1. Fix backend HTML quotes
  safe = safe.replace(/&#x27;/g, "'").replace(/&#039;/g, "'").replace(/&quot;/g, '"');

  // 1.5 Completely hide <think>, <thought>, or <|thinking|> blocks from the UI, and swallow any trailing newlines
  safe = safe.replace(/<think>([\s\S]*?)<\/think>[\r\n]*/gi, '');
  safe = safe.replace(/<think>([\s\S]*)$/gi, '');
  safe = safe.replace(/<thought>([\s\S]*?)<\/thought>[\r\n]*/gi, '');
  safe = safe.replace(/<thought>([\s\S]*)$/gi, '');
  safe = safe.replace(/<\|thinking\|>([\s\S]*?)<\|/gi, '<|'); // Nemotron often uses <|thinking|>...<|text|> or similar
  safe = safe.replace(/<\|thinking\|>([\s\S]*)$/gi, '');
  
  // Trim any lingering leading whitespace/newlines from the start of the message
  safe = safe.replace(/^\s+/, '');

  // 1.9 Detect Gantt Charts (robust line-by-line parsing to catch blocks without backticks)
  safe = extractAndRenderGantt(safe);

  // 2. Code blocks (```code```)
  safe = safe.replace(/```(\w*)\n?([\s\S]*?)```/g, function(match, lang, code) {
    const escapedCode = escapeHtml(code.trim());
    return `<div style="position: relative; margin: 16px 0; border-radius: 12px; overflow: hidden; box-shadow: var(--shadow-sm); border: 1px solid var(--glass-border);">
              <div style="background: rgba(0,0,0,0.4); padding: 8px 14px; font-size: 11px; color: var(--tx-2); display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border);">
                <span style="text-transform: uppercase; letter-spacing: 0.5px;">${lang || 'text'}</span>
                <button onclick="navigator.clipboard.writeText(decodeURIComponent('${encodeURIComponent(code.trim())}')); showToast('Code copied!')" style="background: var(--accent); border: none; color: white; cursor: pointer; font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 6px; transition: opacity 0.2s;">Copy</button>
              </div>
              <pre style="background: var(--surface-3); margin: 0; padding: 16px; overflow-x: auto; font-family: var(--mono); font-size: 13.5px; line-height: 1.6; color: var(--tx-1);"><code>${escapedCode}</code></pre>
            </div>`;
  });

  // 3. Detect and render markdown tables as rich components
  safe = renderMarkdownTables(safe);

  // 4. Inline code (`code`)
  safe = safe.replace(/`([^`]+)`/g, '<code style="background: var(--surface-3); padding: 2px 6px; border-radius: 4px; font-family: var(--mono); font-size: 13px;">$1</code>');

  // 5. Headers (### h3, ## h2, # h1)
  safe = safe.replace(/^### (.+)$/gm, '<h3 style="margin: 10px 0 5px; font-size: 1.05em; color: var(--accent);">$1</h3>');
  safe = safe.replace(/^## (.+)$/gm, '<h2 style="margin: 12px 0 6px; font-size: 1.15em; color: var(--tx-1);">$1</h2>');
  safe = safe.replace(/^# (.+)$/gm, '<h1 style="margin: 14px 0 8px; font-size: 1.25em; color: var(--tx-1);">$1</h1>');

  // 6. Bold (**text**)
  safe = safe.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

  // 7. Italic (*text*)
  safe = safe.replace(/\*([^*]+)\*/g, '<em>$1</em>');

  // 8. Numbered lists (1. item)
  safe = safe.replace(/^(\d+)\. (.+)$/gm, '<div style="margin-left: 16px; margin-bottom: 2px;"><strong>$1.</strong> $2</div>');

  // 9. Bullet lists (- item)
  safe = safe.replace(/^[-•] (.+)$/gm, '<div style="margin-left: 16px; margin-bottom: 2px;">• $1</div>');

  // 10. Line breaks
  safe = safe.replace(/\n/g, '<br>');

  // 11. Markdown Images
  safe = safe.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, '<div class="img-wrapper" style="margin: 14px 0;"><img src="$2" alt="$1" style="max-width: 100%; border-radius: 8px; border: 1px solid var(--glass-border); box-shadow: var(--shadow-sm);"></div>');

  return safe;
}

/* ---------------- GANTT CHART RENDERING ---------------- */

let _ganttCounter = 0;

function extractAndRenderGantt(text) {
  // First, handle explicit code blocks just in case they are used correctly
  text = text.replace(/```[^\n]*\n([\s\S]*?)```/gi, function(match, code) {
    const codeLower = code.toLowerCase();
    const matchLower = match.toLowerCase();
    if (codeLower.includes('timeunit:') || codeLower.includes('totaltime:')) {
      return renderGanttChart(code);
    }
    if (matchLower.startsWith('```gantt')) {
      return renderGanttChart(code);
    }
    return match;
  });
  
  // Now, find fallback blocks starting with TimeUnit:
  const lines = text.split('\n');
  let result = [];
  let ganttLines = [];
  let inGantt = false;
  
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();
    
    // Ignore lines inside existing rich components we just rendered in the regex step
    if (trimmed.startsWith('<div class="rich-component"')) {
      if (inGantt) {
        result.push(renderGanttChart(ganttLines.join('\n')));
        inGantt = false;
        ganttLines = [];
      }
      result.push(line);
      continue;
    }
    
    if (!inGantt && trimmed.toLowerCase().startsWith('timeunit:')) {
      inGantt = true;
      ganttLines.push(line);
    } else if (inGantt) {
      // Check if line is part of Gantt
      const isGanttData = trimmed === '' || 
                          trimmed.toLowerCase().startsWith('totaltime:') || 
                          trimmed.startsWith('#') || 
                          trimmed.toLowerCase().startsWith('type,') || 
                          trimmed.toLowerCase().startsWith('phase,') || 
                          trimmed.toLowerCase().startsWith('task,') || 
                          trimmed.toLowerCase().startsWith('milestone,');
                          
      if (isGanttData) {
        ganttLines.push(line);
      } else {
        // We've hit a line that breaks the Gantt block
        result.push(renderGanttChart(ganttLines.join('\n')));
        result.push(line);
        inGantt = false;
        ganttLines = [];
      }
    } else {
      result.push(line);
    }
  }
  
  if (inGantt) {
    result.push(renderGanttChart(ganttLines.join('\n')));
  }
  
  return result.join('\n');
}

function renderGanttChart(code) {
  _ganttCounter++;
  const chartId = 'gantt_' + _ganttCounter + '_' + Date.now();
  const lines = code.trim().split('\n');
  
  let timeUnit = 'Month';
  let totalTime = 12;
  const data = [];
  
  lines.forEach(line => {
    line = line.trim();
    if (!line || line.startsWith('#')) return;
    
    if (line.toLowerCase().startsWith('timeunit:')) {
      timeUnit = line.split(':')[1].trim();
      return;
    }
    if (line.toLowerCase().startsWith('totaltime:')) {
      totalTime = parseInt(line.split(':')[1].trim()) || 12;
      return;
    }
    
    const parts = line.split(',').map(p => p.trim());
    if (parts.length >= 2) {
      data.push({
        type: parts[0].toLowerCase(),
        name: parts[1],
        start: parseFloat(parts[2]) || null,
        end: parseFloat(parts[3]) || null,
        style: parts[4] || ''
      });
    }
  });

  let html = `<div class="rich-component" id="${chartId}">`;
  
  // Toolbar
  html += `<div class="rich-component-toolbar">`;
  html += `<span style="margin-right: auto; font-size: 11px; color: var(--tx-2); font-weight: 500; margin-left: 10px;">${timeUnit}s: 1 to ${totalTime}</span>`;
  html += `<button class="download-pdf-btn" onclick="downloadAsPDF('${chartId}')" title="Download as PDF">`;
  html += `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>`;
  html += `PDF</button>`;
  html += `</div>`;

  html += `<div class="gantt-wrapper"><table class="gantt-table">`;
  
  // Header
  html += `<thead><tr>`;
  html += `<th>#</th><th>Task / Phase</th>`;
  for (let i = 1; i <= totalTime; i++) {
    html += `<th>${timeUnit.charAt(0)}${i}</th>`;
  }
  html += `</tr></thead><tbody>`;

  // Body
  let index = 1;
  data.forEach(row => {
    if (row.type === 'phase') {
      html += `<tr class="gantt-phase-row">`;
      html += `<td></td><td colspan="${totalTime + 1}">${escapeHtml(row.name)}</td>`;
      html += `</tr>`;
    } else if (row.type === 'task' || row.type === 'milestone') {
      html += `<tr>`;
      html += `<td>${index++}</td>`;
      html += `<td>${escapeHtml(row.name)}</td>`;
      
      const start = Math.round(Math.max(1, Math.min(row.start || 1, totalTime)));
      const end = Math.round(Math.max(start, Math.min(row.end || start, totalTime)));
      
      for (let i = 1; i <= totalTime; i++) {
        if (i >= start && i <= end) {
          if (i === start) {
            const colspan = (end - start + 1);
            html += `<td colspan="${colspan}" class="gantt-cell">`;
            if (row.type === 'milestone') {
              html += `<div class="gantt-milestone-diamond"></div>`;
            } else {
              const styleClass = row.style ? row.style : 'gbar-eng';
              html += `<div class="gantt-bar ${styleClass}"></div>`;
            }
            html += `</td>`;
            i = end; // Skip to end of span
          }
        } else {
          html += `<td></td>`;
        }
      }
      html += `</tr>`;
    }
  });

  html += `</tbody></table></div></div>`;
  return html;
}


/* ---------------- RICH TABLE DETECTION & RENDERING ---------------- */

let _richTableCounter = 0;

/**
 * Detects markdown tables in text and replaces them with rich HTML table components.
 * A markdown table is identified by rows starting with | and a separator row with |---|
 */
function renderMarkdownTables(text) {
  // Split into lines for analysis
  const lines = text.split('\n');
  let result = [];
  let tableLines = [];
  let inTable = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    const isTableRow = /^\|(.+)\|$/.test(line);
    const isSeparator = /^\|[\s:]*-{2,}[\s:]*/.test(line);

    if (isTableRow || isSeparator) {
      tableLines.push(line);
      inTable = true;
    } else {
      if (inTable && tableLines.length >= 3) {
        // We have a complete table — render it
        result.push(buildRichTable(tableLines));
        tableLines = [];
        inTable = false;
      } else if (inTable) {
        // Not enough lines for a real table, flush as plain text
        result.push(...tableLines);
        tableLines = [];
        inTable = false;
      }
      result.push(lines[i]);
    }
  }

  // Handle table at end of text
  if (inTable && tableLines.length >= 3) {
    result.push(buildRichTable(tableLines));
  } else if (tableLines.length > 0) {
    result.push(...tableLines);
  }

  return result.join('\n');
}

/**
 * Builds a rich HTML table from an array of markdown table lines.
 */
function buildRichTable(tableLines) {
  _richTableCounter++;
  const tableId = 'richTable_' + _richTableCounter + '_' + Date.now();

  // Parse header row
  const headerLine = tableLines[0];
  const headers = parseTableRow(headerLine);

  // Find separator line index (usually line 1)
  let sepIdx = 1;
  for (let i = 1; i < tableLines.length; i++) {
    if (/^\|[\s:]*-{2,}/.test(tableLines[i])) {
      sepIdx = i;
      break;
    }
  }

  // Parse data rows (everything after separator)
  const dataRows = [];
  for (let i = sepIdx + 1; i < tableLines.length; i++) {
    const line = tableLines[i].trim();
    if (/^\|(.+)\|$/.test(line)) {
      dataRows.push(parseTableRow(line));
    }
  }

  // Build HTML
  let html = `<div class="rich-component" id="${tableId}">`;
  
  // Toolbar with download button
  html += `<div class="rich-component-toolbar">`;
  html += `<button class="download-pdf-btn" onclick="downloadAsPDF('${tableId}')" title="Download as PDF">`;
  html += `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>`;
  html += `PDF</button>`;
  html += `</div>`;

  // Table content
  html += `<div class="rich-table-wrap">`;
  html += `<table class="rich-table">`;
  
  // Header
  html += `<thead><tr>`;
  headers.forEach(h => {
    html += `<th>${formatCellContent(h)}</th>`;
  });
  html += `</tr></thead>`;

  // Body
  html += `<tbody>`;
  dataRows.forEach((row, rowIdx) => {
    // Detect total/summary rows
    const isTotalRow = row.some(cell => /total|sum|grand|overall/i.test(cell));
    html += `<tr${isTotalRow ? ' class="total-row"' : ''}>`;
    row.forEach((cell, colIdx) => {
      // Detect numeric cells
      const isNumeric = /^[\d,.\-–—+%$£€¥\s\/()LlMm]+$/.test(cell.trim()) && cell.trim().length > 0;
      html += `<td${isNumeric ? ' class="num"' : ''}>${formatCellContent(cell)}</td>`;
    });
    // Pad if fewer columns than header
    for (let pad = row.length; pad < headers.length; pad++) {
      html += `<td></td>`;
    }
    html += `</tr>`;
  });
  html += `</tbody>`;
  html += `</table></div></div>`;

  return html;
}

/**
 * Parses a markdown table row into an array of cell values.
 */
function parseTableRow(line) {
  // Remove leading/trailing pipes and split
  let trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.substring(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.substring(0, trimmed.length - 1);
  return trimmed.split('|').map(cell => cell.trim());
}

/**
 * Formats cell content — applies bold, tags, and other inline formatting.
 */
function formatCellContent(cell) {
  let out = cell;
  
  // Bold
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  
  // Inline code
  out = out.replace(/`([^`]+)`/g, '<code style="background: var(--surface-3); padding: 1px 5px; border-radius: 3px; font-family: var(--mono); font-size: 11px;">$1</code>');

  return out;
}

/* ---------------- PDF DOWNLOAD ---------------- */

/**
 * Downloads a rich component (table/chart) as a PDF file.
 * Uses html2canvas to capture the visual and jsPDF to generate the PDF.
 */
async function downloadAsPDF(elementId) {
  const element = document.getElementById(elementId);
  if (!element) {
    showToast('Error: Element not found');
    return;
  }

  // Find the button and show loading state
  const btn = element.querySelector('.download-pdf-btn');
  if (btn) {
    btn.classList.add('downloading');
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>Generating...`;
  }

  try {
    // Check if libraries are loaded
    if (typeof html2canvas === 'undefined' || typeof jspdf === 'undefined') {
      showToast('PDF libraries not loaded. Check your internet connection.');
      return;
    }

    // ── Create a clone to capture FULL expanded content safely ──
    const clone = element.cloneNode(true);
    
    // Hide toolbar in the clone
    const cloneToolbar = clone.querySelector('.rich-component-toolbar');
    if (cloneToolbar) cloneToolbar.style.display = 'none';
    
    // Force all scroll wrappers to expand fully
    const scrollContainers = clone.querySelectorAll('.gantt-wrapper, .rich-table-wrapper');
    scrollContainers.forEach(container => {
      container.style.overflow = 'visible';
      container.style.overflowX = 'visible';
      container.style.overflowY = 'visible';
      container.style.width = 'auto';
      container.style.height = 'auto';
      container.style.maxWidth = 'none';
      container.style.maxHeight = 'none';
    });
    
    // Place clone off-screen but let it expand to full scroll width
    clone.style.position = 'absolute';
    clone.style.top = '-9999px';
    clone.style.left = '0';
    // IMPORTANT: Force width to the actual unclipped width of the table
    const scrollContainer = element.querySelector('.gantt-wrapper, .rich-table-wrap');
    const scrollWidth = scrollContainer ? scrollContainer.scrollWidth : element.scrollWidth;
    clone.style.width = (scrollWidth > 800 ? scrollWidth + 40 : 800) + 'px'; 
    clone.style.maxWidth = 'none';
    clone.style.overflow = 'visible';
    clone.style.background = getComputedStyle(document.body).getPropertyValue('--surface').trim() || '#ffffff';
    
    document.body.appendChild(clone);

    // Capture the clone
    const canvas = await html2canvas(clone, {
      scale: 2,
      useCORS: true,
      backgroundColor: clone.style.background,
      logging: false,
      windowWidth: scrollWidth + 100
    });

    // Clean up
    document.body.removeChild(clone);

    // Calculate PDF dimensions
    const imgWidth = canvas.width;
    const imgHeight = canvas.height;
    
    // Use landscape if the table is very wide
    const isLandscape = imgWidth > imgHeight * 1.3;
    const { jsPDF } = jspdf;
    const pdf = new jsPDF({
      orientation: isLandscape ? 'landscape' : 'portrait',
      unit: 'mm',
      format: 'a4'
    });

    const pageWidth = pdf.internal.pageSize.getWidth();
    const pageHeight = pdf.internal.pageSize.getHeight();
    const margin = 10;
    const availableWidth = pageWidth - (margin * 2);

    // Scale image to fit page width
    const scaleFactor = availableWidth / imgWidth;
    const scaledHeight = imgHeight * scaleFactor;

    // Add header text
    pdf.setFontSize(8);
    pdf.setTextColor(150, 150, 150);
    pdf.text('QurexAI — Generated Output', margin, 6);
    pdf.text(new Date().toLocaleString(), pageWidth - margin, 6, { align: 'right' });

    // If content fits on one page
    if (scaledHeight <= pageHeight - margin * 2 - 10) {
      const imgData = canvas.toDataURL('image/png');
      pdf.addImage(imgData, 'PNG', margin, 10, availableWidth, scaledHeight);
    } else {
      // Multi-page: slice the canvas into page-sized chunks
      const pageContentHeight = (pageHeight - margin * 2 - 10) / scaleFactor;
      let yOffset = 0;
      let pageNum = 0;

      while (yOffset < imgHeight) {
        if (pageNum > 0) pdf.addPage();
        
        const sliceHeight = Math.min(pageContentHeight, imgHeight - yOffset);
        
        // Create a temporary canvas for this slice
        const sliceCanvas = document.createElement('canvas');
        sliceCanvas.width = imgWidth;
        sliceCanvas.height = sliceHeight;
        const ctx = sliceCanvas.getContext('2d');
        ctx.drawImage(canvas, 0, yOffset, imgWidth, sliceHeight, 0, 0, imgWidth, sliceHeight);
        
        const sliceData = sliceCanvas.toDataURL('image/png');
        const sliceScaledHeight = sliceHeight * scaleFactor;
        pdf.addImage(sliceData, 'PNG', margin, 10, availableWidth, sliceScaledHeight);
        
        yOffset += sliceHeight;
        pageNum++;
      }
    }

    // Generate filename
    const timestamp = new Date().toISOString().slice(0, 16).replace(/[T:]/g, '-');
    pdf.save(`qurexai-output-${timestamp}.pdf`);
    showToast('PDF downloaded successfully!');
  } catch (err) {
    console.error('PDF generation error:', err);
    showToast('Failed to generate PDF. Try again.');
  } finally {
    if (btn) {
      btn.classList.remove('downloading');
      btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>PDF`;
    }
  }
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

let currentAttachments = [];

let currentAbortController = null;

function stopQuery() {
  if (currentAbortController) {
    currentAbortController.abort();
    currentAbortController = null;
  }
}

/* ---------------- SEND QUERY ---------------- */

async function sendQuery() {
  const inp = document.getElementById('queryInput');
  const q = inp.value.trim();
  if (!q && currentAttachments.length === 0) return;

  const sendBtn = document.getElementById('sendBtn');
  const stopBtn = document.getElementById('stopBtn');
  if (sendBtn) sendBtn.style.display = 'none';
  if (stopBtn) stopBtn.style.display = 'flex';

  if (currentAbortController) {
    currentAbortController.abort();
  }
  currentAbortController = new AbortController();

  // User message
  let displayMsg = q;
  if (currentAttachments.length > 0) {
    currentAttachments.forEach(att => {
      if (att.type === 'application/pdf' || (att.name && att.name.toLowerCase().endsWith('.pdf'))) {
        displayMsg += `\n[PDF Attached: ${att.name}]`;
      } else {
        displayMsg += `\n[Image Attached: ${att.name}]`;
      }
    });
  }
  appendMsg('user', 'You', displayMsg);

  inp.value = '';
  inp.style.height = 'auto';

  // Reset char counter
  const cc = document.getElementById('charCounter');
  if (cc) cc.textContent = '0 / 4000';

  const modelSelect = document.getElementById('modelSelect');
  const responderName = "QurexAI";

  // Typing indicator
  const typing = document.createElement('div');
  typing.className = 'message-group ai typing-group';
  typing.innerHTML = `
    <div class="msg-header">
      <div class="msg-avatar">Q</div>
      <div class="msg-who">${responderName}</div>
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

  let fullText = "";

  try {
    const tempVal = document.getElementById('tempSlider');
    const modelSelect = document.getElementById('modelSelect');
    const payload = { 
      question: q,
      session_id: String(currentSessionId),
      mode: currentMode,
      temperature: tempVal ? parseFloat(tempVal.value) / 100 : 0.7,
      model_source: modelSelect ? modelSelect.value : "local"
    };
    if (currentAttachments.length > 0) {
      payload.images_base64 = currentAttachments.map(a => a.base64);
      payload.image_base64 = currentAttachments[0].base64; // backwards compatibility
      payload.filenames = currentAttachments.map(a => a.name);
    }

    // Set stream to true
    payload.stream = true;

    // Automatically use the network IP or domain the user is connected to
    const API_URL = '/api/v1/query';

    const res = await fetch(API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: currentAbortController.signal
    });

    if (!res.ok) throw new Error("Backend error");

    const contentType = res.headers.get('content-type');
    if (contentType && contentType.includes('application/json')) {
        const data = await res.json();
        box.removeChild(typing);
        appendMsg('ai', responderName, data.answer || "I couldn't process that.");
        saveToHistory(q, data.answer || "");
        removeAttachment();
        return;
    }

    // Streaming Path
    box.removeChild(typing);
    
    const msgEl = document.createElement('div');
    msgEl.className = `message-group ai`;
    msgEl.innerHTML = `
      <div class="msg-header">
        <div class="msg-avatar">Q</div>
        <div class="msg-who">${responderName}</div>
        <div class="msg-time">${getTime()}</div>
      </div>
      <div class="msg-bubble streaming"><span class="animated-dots"></span></div>
    `;
    box.appendChild(msgEl);
    scrollToBottom();
    
    const bubble = msgEl.querySelector('.msg-bubble');
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    
    let lastUpdateTime = 0;
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = decoder.decode(value, { stream: true });
        fullText += chunk;
        
        const now = Date.now();
        if (now - lastUpdateTime > 80) { // Throttle updates to ~12 FPS to prevent UI freezing
            let renderText = fullText;
            // Auto-close markdown code blocks to prevent layout breaking during generation
            const codeBlockCount = (renderText.match(/```/g) || []).length;
            if (codeBlockCount % 2 !== 0) {
                renderText += '\n```';
            }
            bubble.innerHTML = parseMarkdown(renderText) + '<span class="animated-dots"></span>';
            scrollToBottom();
            lastUpdateTime = now;
        }
    }
    
    bubble.classList.remove('streaming');
    const finalHtml = parseMarkdown(fullText);
    bubble.innerHTML = finalHtml;
    bubble.dataset.originalHtml = finalHtml;
    
    if (window.renderMathInElement) {
        try {
            renderMathInElement(msgEl, {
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
    
    saveToHistory(q, fullText);
    removeAttachment(); // Clear attachment after send
  } catch (err) {
    if (err.name === 'AbortError') {
      console.log('Query stopped by user.');
      if (box.contains(typing)) box.removeChild(typing);
      const activeBubble = box.querySelector('.msg-bubble.streaming');
      if (activeBubble) {
        activeBubble.classList.remove('streaming');
        const dots = activeBubble.querySelector('.animated-dots');
        if (dots) dots.remove();
        if (fullText) saveToHistory(q, fullText);
      }
      return;
    }
    console.error(err);
    if (box.contains(typing)) box.removeChild(typing);
    appendMsg('ai', 'System', 'Backend not connected. Please start the server with: python main.py');
  } finally {
    const sendBtn = document.getElementById('sendBtn');
    const stopBtn = document.getElementById('stopBtn');
    if (sendBtn) sendBtn.style.display = 'flex';
    if (stopBtn) stopBtn.style.display = 'none';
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

function loadSession(id) {
  const session = chatHistory.find(s => s.id === id);
  if (!session) return;
  
  currentSessionId = id;
  document.getElementById('messages').innerHTML = '';
  
  const titleEl = document.getElementById('sessionTitle');
  if (titleEl) titleEl.textContent = session.title || "Conversation";
  
  session.messages.forEach(msg => {
    if (msg.q) appendMsg('user', 'You', msg.q);
    if (msg.a) appendMsg('ai', 'QurexAI', msg.a);
  });
  
  showToast('Session loaded');
  
  if (window.innerWidth <= 768) {
    const sidebar = document.getElementById('sidebar');
    if (sidebar) sidebar.classList.add('collapsed');
  }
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
      el.onclick = () => loadSession(session.id);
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
  currentMode = mode;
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

function renderAttachments() {
  const preview = document.getElementById('attachmentPreview');
  if (currentAttachments.length === 0) {
    preview.style.display = 'none';
    return;
  }
  preview.style.display = 'flex';
  preview.innerHTML = '';
  currentAttachments.forEach((att, index) => {
    const chip = document.createElement('div');
    chip.className = 'attach-chip';
    chip.innerHTML = `
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
      </svg>
      <span>${att.name}</span>
      <button onclick="removeAttachment(${index})">✕</button>
    `;
    preview.appendChild(chip);
  });
}

function handleFileAttach(e) {
  const files = e.target.files;
  if (!files || files.length === 0) return;

  Array.from(files).forEach(file => {
    const reader = new FileReader();
    reader.onload = function(event) {
      currentAttachments.push({
        name: file.name,
        type: file.type,
        base64: event.target.result
      });
      renderAttachments();
      showToast(`Attached: ${file.name}`);
    };
    reader.readAsDataURL(file);
  });
}

function removeAttachment(index) {
  if (typeof index === 'number') {
    currentAttachments.splice(index, 1);
  } else {
    currentAttachments = [];
  }
  renderAttachments();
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
  if (chatHistory.length > 0) {
    loadSession(currentSessionId);
  }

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