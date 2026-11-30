"""Activity pane layout for the Chat tab: CSS, splitter JS, hop HTML.

Why this exists
---------------
A local LLM turn is several invisible units of work (classify → RAG →
search → synthesis), each taking seconds.  From the user's chair a single
question looks like a hang.  The activity pane sits **between the
conversation and the composer**: while a task runs it expands upward (the
chat viewport shrinks, the composer stays put); when the task finishes it
collapses and the chat reclaims the space.  A draggable splitter lets the
user override the default height.

Content is a stage chip (from :mod:`src.core.progress`) plus the recent
LLM hops from :mod:`src.llm.llm_trace` — truncated prompt/reply heads so
you can see *iteration* without reading a transcript.

This module is presentation only: pure functions over already-captured
data, plus static CSS/JS.  No skill, orchestrator, or LLM imports.
"""

from __future__ import annotations

import html
from typing import Any

#: Default expanded height of the activity pane (px).  The splitter drag
#: overwrites ``--cora-activity-h`` on the document root; this is the
#: starting value before the user has ever dragged.
DEFAULT_ACTIVITY_H = 220
#: Floor for a manual drag — below this the hop text is unreadable.
MIN_ACTIVITY_H = 96
#: Ceiling so the conversation never gets squeezed out of existence.
MAX_ACTIVITY_H = 520


def _esc(text: Any) -> str:
    return html.escape(str(text if text is not None else ""), quote=True)


def _fmt_elapsed(seconds: float) -> str:
    try:
        secs = float(seconds or 0.0)
    except (TypeError, ValueError):
        secs = 0.0
    if secs < 60:
        return f"{secs:.1f}s"
    minutes, rest = divmod(secs, 60)
    return f"{int(minutes)}m{rest:04.1f}s" if rest < 10 else f"{int(minutes)}m{int(rest)}s"


def render_activity(
    hops: list[dict],
    stage_html: str = "",
    *,
    turn_elapsed: float | None = None,
    turn_total: float | None = None,
) -> str:
    """Build the activity pane body.

    ``hops`` is :func:`src.llm.llm_trace.activity_snapshot` output (oldest
    first).  ``stage_html`` is the already-rendered progress badge (may be
    empty).  ``turn_elapsed``/``turn_total`` feed the mock's
    ``processing | 48.5/138.1s`` footer when a total budget is known.
    """
    parts: list[str] = ['<div class="cora-activity-body">']

    if stage_html:
        parts.append(f'<div class="cora-activity-stage">{stage_html}</div>')

    if not hops:
        if not stage_html:
            parts.append('<div class="cora-activity-empty">Waiting…</div>')
        parts.append("</div>")
        return "".join(parts)

    parts.append('<div class="cora-activity-hops">')
    # Newest at the bottom — matches "most recent always shown" and the
    # console reading order; the container autoscrolls via CSS/JS.
    for hop in hops[-12:]:
        status = str(hop.get("status") or "waiting")
        n = hop.get("n")
        label = _esc(hop.get("label") or "llm")
        model = _esc(hop.get("model") or "")
        elapsed = _fmt_elapsed(hop.get("elapsed_s") or 0.0)
        waiting = status == "waiting"
        cls = "cora-hop cora-hop-waiting" if waiting else "cora-hop cora-hop-done"
        icon = "⏳" if waiting else "✅"
        meta = f'<span class="cora-hop-n">#{_esc(n)}</span> {icon} <b>{label}</b>'
        if model:
            meta += f' <span class="cora-hop-model">{model}</span>'
        meta += f' <span class="cora-hop-time">{elapsed}</span>'
        parts.append(f'<div class="{cls}"><div class="cora-hop-meta">{meta}</div>')
        prompt = str(hop.get("prompt") or "")
        if prompt:
            parts.append(f'<div class="cora-hop-prompt">{_esc(prompt)}</div>')
        reply = str(hop.get("reply") or "")
        if reply:
            parts.append(f'<div class="cora-hop-reply">{_esc(reply)}</div>')
        parts.append("</div>")
    parts.append("</div>")

    footer_bits = []
    if turn_elapsed is not None:
        left = _fmt_elapsed(turn_elapsed)
        if turn_total is not None:
            footer_bits.append(f"processing | {left}/{_fmt_elapsed(turn_total)}")
        else:
            footer_bits.append(f"processing | {left}")
    if footer_bits:
        parts.append(f'<div class="cora-activity-foot">{_esc(footer_bits[0])}</div>')

    parts.append("</div>")
    return "".join(parts)


#: CSS applied via ``demo.launch(css=...)``.  Layout contract:
#: ``#cora_chat_col`` is a fixed-height flex column; the chatbot flexes;
#: the splitter and activity pane are fixed/variable height at the bottom
#: so the composer never moves when the pane expands.
CHAT_PANE_CSS = f"""
:root {{
  --cora-activity-h: {DEFAULT_ACTIVITY_H}px;
}}

/* ── Expert selection: no chat controls until a context is chosen ──── */
#cora_expert_loading {{
  flex: 0 0 auto !important;
  min-height: 0 !important;
  margin: 0 0 8px 0 !important;
}}
#cora_expert_loading .html-container,
#cora_expert_loading .prose {{
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
}}
.cora-expert-loading {{
  display: flex;
  align-items: center;
  gap: 8px;
  min-height: 42px;
  padding: 8px 12px;
  border: 1px solid var(--border-color-primary, #d1d5db);
  border-radius: 8px;
  background: var(--background-fill-secondary, #f7f7f8);
  color: var(--body-text-color, #374151);
}}
.cora-expert-loading::before {{
  content: "";
  width: 12px;
  height: 12px;
  border-radius: 50%;
  border: 2px solid var(--border-color-primary, #d1d5db);
  border-top-color: var(--primary-500, #4f46e5);
  animation: cora-expert-spin 0.8s linear infinite;
}}
@keyframes cora-expert-spin {{
  to {{ transform: rotate(360deg); }}
}}

/* ── Chat tab column: conversation flexes, composer pinned ───────────── */
#cora_chat_col {{
  display: flex;
  flex-direction: column;
  min-height: 0;
  box-sizing: border-box;
  /* Viewport minus app chrome (header, tabs, page title, footer).
     Overflow hidden so a tall activity pane cannot push the composer
     below the fold — the chatbot shrinks instead. */
  height: calc(100vh - 210px);
  overflow: hidden !important;
}}

#cora_chat_col .block, #cora_chat_col form {{
  min-height: 0;
}}

/* Mode badge: never a flex participant. */
#cora_mode_badge {{
  flex: 0 0 auto !important;
}}

/* Conversation viewport: yields space to the activity pane.
   flex-basis 0 + min-height 0 so it can actually shrink; without that
   the open pane overflows the column and crops the composer. */
#cora_chatbot {{
  flex: 1 1 0 !important;
  min-height: 0 !important;
  height: auto !important;
  overflow: hidden !important;
}}
/* When the pane is open, keep a thin conversation strip but let it go
   smaller than the idle minimum so the composer stays fully on screen. */
#cora_chat_col:has(#cora_activity.cora-activity-open) #cora_chatbot {{
  min-height: 72px !important;
}}
/* Gradio's chatbot sets an inline height on its inner scroller — force
   it to fill the flex box so shrinking the pane shrinks the viewport. */
#cora_chatbot > div,
#cora_chatbot .wrapper,
#cora_chatbot [data-testid="chatbot"] {{
  height: 100% !important;
  max-height: 100% !important;
  min-height: 0 !important;
}}

/* Composer: fixed height, never shrink, never clip. */
#cora_composer {{
  flex: 0 0 auto !important;
  min-height: 48px !important;
  max-height: 48px !important;
  overflow: visible !important;
}}
#cora_composer textarea {{
  min-height: 40px !important;
  max-height: 40px !important;
}}
#cora_composer_row,
#cora_expert_composer_row {{
  flex: 0 0 auto !important;
  height: 48px !important;
  min-height: 48px !important;
  max-height: 48px !important;
  align-items: center !important;
  gap: 6px !important;
  overflow: visible !important;
}}
#cora_attachment_add,
#cora_expert_attachment_add {{
  flex: 0 0 44px !important;
  width: 44px !important;
  min-width: 44px !important;
  max-width: 44px !important;
  height: 40px !important;
}}
#cora_attachment_add button,
#cora_expert_attachment_add button {{
  width: 44px !important;
  min-width: 44px !important;
  height: 40px !important;
  padding: 0 !important;
  border-radius: 12px !important;
  font-size: 20px !important;
}}
.cora-drop-active {{
  outline: 2px dashed rgba(74, 144, 226, 0.95) !important;
  outline-offset: -6px !important;
  background: rgba(74, 144, 226, 0.08) !important;
}}
/* Choice picker rows sit above the composer and also must not shrink. */
#cora_chat_col .block:has(#stay_choice_picker),
#cora_chat_col #stay_choice_picker {{
  flex: 0 0 auto !important;
}}

/* ── Splitter: thin drag handle between conversation and activity ────── */
/* ⚠️ Gradio wraps every gr.HTML in a themed ``.html-container`` (dark
   rounded box in the default theme) even when the value is empty.  That
   box was showing up as a phantom "break" strip above the real handle —
   strip the chrome off every HTML shell in the chat column. */
#cora_chat_col .html-container {{
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  border-radius: 0 !important;
  padding: 0 !important;
}}
#cora_chat_col .html-container .prose {{
  padding: 0 !important;
  margin: 0 !important;
}}

#cora_splitter {{
  flex: 0 0 10px !important;
  height: 10px !important;
  min-height: 10px !important;
  margin: 2px 0 0 0 !important;
  padding: 0 !important;
  cursor: row-resize;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  position: relative;
  z-index: 5;
}}
/* Hide the empty inner prose node — the grip lives on the outer shell. */
#cora_splitter > div {{
  height: 0 !important;
  overflow: hidden !important;
}}
#cora_splitter:hover,
#cora_splitter.dragging {{
  background: transparent !important;
}}
#cora_splitter:hover::after,
#cora_splitter.dragging::after {{
  content: "";
  position: absolute;
  left: 0; right: 0; top: 4px;
  height: 2px;
  background: var(--primary-500, #4f46e5);
  border-radius: 1px;
  z-index: 1;
}}
#cora_splitter::after {{
  content: "";
  position: absolute;
  left: 40%; right: 40%; top: 4px;
  height: 2px;
  background: var(--border-color-primary, #d1d5db);
  border-radius: 1px;
  transition: left .15s, right .15s, background .15s;
  z-index: 1;
}}

/* ── Activity pane: 0 when idle, var height while a task runs ────────── */
#cora_activity {{
  flex: 0 0 auto !important;
  height: 0 !important;
  min-height: 0 !important;
  max-height: 0 !important;
  overflow: hidden !important;
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  border-radius: 0 !important;
  transition: height .28s ease, max-height .28s ease;
}}
#cora_activity.cora-activity-open {{
  height: var(--cora-activity-h, {DEFAULT_ACTIVITY_H}px) !important;
  max-height: var(--cora-activity-h, {DEFAULT_ACTIVITY_H}px) !important;
  margin: 0 0 4px 0 !important;
  padding: 0 !important;
  border: 1px solid var(--border-color-primary, #d1d5db) !important;
  border-radius: 8px;
  background: var(--background-fill-secondary, #f7f7f8) !important;
  overflow: hidden !important;
  position: relative;
}}
/* Pin every layer of the Gradio HTML wrapper to the pane box.  A broken
   height chain lets the body *grow* instead of scroll — then the outer
   overflow clips it and there is no scrollbar at all (looks like a
   one-shot scroll).  Absolute fill makes scrollHeight well-defined. */
#cora_activity .html-container,
#cora_activity .prose {{
  position: absolute;
  inset: 0;
  height: auto !important;
  max-height: none !important;
  overflow: hidden !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
}}
.cora-activity-body {{
  position: absolute;
  inset: 0;
  box-sizing: border-box;
  height: auto;
  overflow-y: auto;
  overscroll-behavior: contain;
  padding: 6px 10px 4px 10px;
  font-size: 12px;
  line-height: 1.45;
}}
.cora-activity-stage {{
  margin-bottom: 4px;
}}
.cora-activity-empty {{
  opacity: .6;
  font-style: italic;
  padding: 4px 0;
}}
.cora-activity-hops {{
  display: flex;
  flex-direction: column;
  gap: 4px;
}}
.cora-hop {{
  padding: 3px 6px;
  border-radius: 6px;
  background: var(--background-fill-primary, #fff);
  border: 1px solid var(--border-color-primary, #e5e7eb);
}}
.cora-hop-waiting {{
  border-color: color-mix(in srgb, var(--primary-500, #4f46e5) 35%, transparent);
}}
.cora-hop-meta {{
  color: var(--body-text-color, #374151);
  font-weight: 600;
}}
.cora-hop-model {{
  font-weight: 400;
  opacity: .7;
  margin-left: .35em;
}}
.cora-hop-time {{
  float: right;
  font-weight: 400;
  opacity: .75;
  font-variant-numeric: tabular-nums;
}}
.cora-hop-prompt,
.cora-hop-reply {{
  margin-top: 2px;
  white-space: pre-wrap;
  word-break: break-word;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px;
  opacity: .9;
}}
.cora-hop-reply {{
  opacity: .75;
  border-left: 2px solid var(--border-color-primary, #d1d5db);
  padding-left: 6px;
}}
.cora-activity-foot {{
  margin-top: 6px;
  text-align: right;
  opacity: .7;
  font-variant-numeric: tabular-nums;
  font-size: 11px;
}}

/* Shopping Expert workspace */
#shopping_workspace_panel {{
  margin: 8px 0 12px;
}}
.cora-shopping-overview {{
  display: grid;
  grid-template-columns: repeat(4, minmax(120px, 1fr));
  gap: 8px;
  margin-bottom: 10px;
}}
.cora-shopping-overview > div {{
  border: 1px solid var(--border-color-primary, #d1d5db);
  border-radius: 8px;
  padding: 8px 10px;
}}
.cora-shopping-overview span {{
  display: block;
  opacity: .72;
  font-size: 12px;
}}
.cora-shopping-overview strong {{
  display: block;
  margin-top: 2px;
}}
.cora-shopping-table {{
  width: 100%;
  border-collapse: collapse;
}}
.cora-shopping-table th,
.cora-shopping-table td {{
  text-align: left;
  border-bottom: 1px solid var(--border-color-primary, #d1d5db);
  padding: 6px 8px;
}}
.cora-shopping-comparison {{
  display: grid;
  grid-auto-flow: column;
  grid-auto-columns: minmax(220px, 1fr);
  gap: 10px;
  overflow-x: auto;
  padding: 4px 2px 8px;
}}
.cora-shopping-card {{
  border: 1px solid var(--border-color-primary, #d1d5db);
  border-radius: 10px;
  padding: 12px;
  background: var(--block-background-fill, rgba(127,127,127,.04));
}}
.cora-shopping-card h3 {{
  margin: 0 0 6px;
}}
.cora-shopping-card h4 {{
  margin: 10px 0 4px;
}}
.cora-shopping-card ul {{
  margin: 0;
  padding-left: 18px;
}}
.cora-shopping-price {{
  font-size: 18px;
  font-weight: 700;
}}
.cora-shopping-rating,
.cora-shopping-availability {{
  opacity: .78;
  margin-top: 2px;
}}
@media (max-width: 900px) {{
  .cora-shopping-overview {{
    grid-template-columns: repeat(2, minmax(120px, 1fr));
  }}
}}
"""

#: Page-load JS: wire the splitter drag and activity-pane autoscroll.
#: Height lives in ``--cora-activity-h`` on the document root so the CSS
#: drives both the pane and the flexed conversation viewport.  Runs when
#: the Gradio page loads (``launch(js=...)``).
CHAT_PANE_JS = f"""
(function () {{
  var MIN = {MIN_ACTIVITY_H};
  var MAX = {MAX_ACTIVITY_H};
  function clamp(h) {{ return Math.max(MIN, Math.min(MAX, h)); }}

  // ── autoscroll state ───────────────────────────────────────────────
  // The old check measured "near bottom?" *after* content grew, so a new
  // hop (>48px) always failed the gap test and scrolled once then froze.
  // Track stickiness from scroll events *before* mutations instead.
  var stick = true;
  var lastBody = null;
  var lastHtml = '';

  function activityBody() {{
    var root = document.getElementById('cora_activity');
    if (!root) return null;
    return root.querySelector('.cora-activity-body');
  }}

  function onBodyScroll() {{
    var body = lastBody;
    if (!body) return;
    var gap = body.scrollHeight - body.scrollTop - body.clientHeight;
    stick = gap < 48;
  }}

  function bindBody() {{
    var body = activityBody();
    if (!body) return null;
    if (body !== lastBody) {{
      if (lastBody) lastBody.removeEventListener('scroll', onBodyScroll);
      body.addEventListener('scroll', onBodyScroll);
      lastBody = body;
      // New node: treat as "at bottom" until the reader says otherwise.
      stick = true;
      lastHtml = '';
    }}
    return body;
  }}

  function scrollToBottom(force) {{
    var body = bindBody();
    if (!body) return;
    if (force || stick) {{
      body.scrollTop = body.scrollHeight;
      stick = true;
    }}
  }}

  function noteHtmlChange() {{
    var body = bindBody();
    if (!body) return;
    if (body.innerHTML !== lastHtml) {{
      lastHtml = body.innerHTML;
      scrollToBottom(false);
    }}
  }}

  function initSplitter() {{
    var splitter = document.getElementById('cora_splitter');
    if (!splitter || splitter.dataset.coraWired) return;
    splitter.dataset.coraWired = '1';

    var startY = 0;
    var startH = 0;

    function currentH() {{
      var raw = getComputedStyle(document.documentElement)
        .getPropertyValue('--cora-activity-h');
      var n = parseFloat(raw);
      return isNaN(n) ? {DEFAULT_ACTIVITY_H} : n;
    }}

    function onMove(ev) {{
      // Dragging the splitter UP increases the activity pane (it grows
      // upward from the composer, per the mock).
      var delta = startY - ev.clientY;
      var h = clamp(startH + delta);
      document.documentElement.style.setProperty('--cora-activity-h', h + 'px');
      ev.preventDefault();
    }}

    function onUp(ev) {{
      splitter.classList.remove('dragging');
      document.removeEventListener('mousemove', onMove);
      document.removeEventListener('mouseup', onUp);
      ev.preventDefault();
    }}

    splitter.addEventListener('mousedown', function (ev) {{
      startY = ev.clientY;
      startH = currentH();
      splitter.classList.add('dragging');
      document.addEventListener('mousemove', onMove);
      document.addEventListener('mouseup', onUp);
      ev.preventDefault();
    }});

    // Double-click restores the default expanded height.
    splitter.addEventListener('dblclick', function () {{
      document.documentElement.style.setProperty(
        '--cora-activity-h', '{DEFAULT_ACTIVITY_H}px'
      );
    }});
  }}

  // ── resident model warm-up ──────────────────────────────────────
  var lastWarmRequest = 0;
  var warmDelayMs = 45000;

  function requestModelWarm() {{
    if (document.hidden || !document.hasFocus()) return;
    var selectedTab = document.querySelector('[role="tab"][aria-selected="true"]');
    var tabName = selectedTab ? (selectedTab.textContent || '').trim() : '';
    var isExpert = tabName === 'Experts';
    var composerId = isExpert ? 'cora_expert_composer' : 'cora_composer';
    var warmId = isExpert ? 'cora_expert_model_warm' : 'cora_model_warm';
    var composer = document.getElementById(composerId);
    if (!composer || composer.offsetParent === null) return;
    var now = Date.now();
    if (now - lastWarmRequest < warmDelayMs) return;
    lastWarmRequest = now;

    var shell = document.getElementById(warmId);
    var button = shell ? shell.querySelector('button') : null;
    if (button) button.click();
  }}

  function initModelWarm() {{
    ['cora_composer', 'cora_expert_composer'].forEach(function (composerId) {{
      var composer = document.getElementById(composerId);
      if (!composer || composer.dataset.coraWarmWired) return;
      composer.dataset.coraWarmWired = '1';

      var textarea = composer.querySelector('textarea');
      if (textarea) {{
        textarea.addEventListener('input', requestModelWarm, {{ passive: true }});
      }}
    }});
  }}

  function initAttachmentDrop() {{
    [
      {{
        targetId: 'cora_chat_col',
        uploadId: 'cora_attachment_add',
      }},
      {{
        targetId: 'cora_expert_col',
        uploadId: 'cora_expert_attachment_add',
      }},
    ].forEach(function (config) {{
      var target = document.getElementById(config.targetId);
      if (!target || target.dataset.coraDropWired) return;
      target.dataset.coraDropWired = '1';

      function addActive() {{
        target.classList.add('cora-drop-active');
      }}

      function clearActive() {{
        target.classList.remove('cora-drop-active');
      }}

      target.addEventListener('dragenter', function (ev) {{
        if (!ev.dataTransfer || !ev.dataTransfer.types.includes('Files')) return;
        ev.preventDefault();
        addActive();
      }}, false);

      target.addEventListener('dragover', function (ev) {{
        if (!ev.dataTransfer || !ev.dataTransfer.types.includes('Files')) return;
        ev.preventDefault();
        ev.dataTransfer.dropEffect = 'copy';
        addActive();
      }}, false);

      target.addEventListener('dragleave', function (ev) {{
        if (!target.contains(ev.relatedTarget)) clearActive();
      }}, false);

      target.addEventListener('drop', function (ev) {{
        ev.preventDefault();
        clearActive();
        if (!ev.dataTransfer || !ev.dataTransfer.files.length) return;

        var shell = document.getElementById(config.uploadId);
        var input = shell
          ? shell.querySelector('input[type="file"]')
          : null;
        if (!input) return;

        var transfer = new DataTransfer();
        Array.from(ev.dataTransfer.files).forEach(function (file) {{
          transfer.items.add(file);
        }});
        input.files = transfer.files;
        input.dispatchEvent(new Event('change', {{ bubbles: true }}));
        input.dispatchEvent(new Event('input', {{ bubbles: true }}));
      }}, false);
    }});
  }}

  window.addEventListener('focus', requestModelWarm);
  document.addEventListener('visibilitychange', function () {{
    if (!document.hidden) requestModelWarm();
  }});

  function initAutoscroll() {{
    var pane = document.getElementById('cora_activity');
    if (!pane) return;
    if (pane.dataset.coraScrollWired) {{
      // Already wired for *this* node — just re-bind if Gradio swapped
      // the inner body element underneath us.
      noteHtmlChange();
      return;
    }}
    pane.dataset.coraScrollWired = '1';
    bindBody();

    var observer = new MutationObserver(noteHtmlChange);
    observer.observe(pane, {{
      childList: true,
      subtree: true,
      characterData: true,
    }});

    var wasOpen = false;
    var classObs = new MutationObserver(function () {{
      var open = pane.classList.contains('cora-activity-open');
      if (open && !wasOpen) {{
        // Pane just opened: jump to the newest hop once.
        stick = true;
        scrollToBottom(true);
      }}
      wasOpen = open;
    }});
    classObs.observe(pane, {{ attributes: true, attributeFilter: ['class'] }});
  }}

  // Gradio may remount the HTML component (new node → observers die with
  // the old one). Re-check forever, cheaply; also catch late first mount.
  function wireAll() {{
    initSplitter();
    initAutoscroll();
    initModelWarm();
    initAttachmentDrop();
  }}

  if (document.readyState === 'loading') {{
    document.addEventListener('DOMContentLoaded', wireAll);
  }} else {{
    wireAll();
  }}
  setInterval(wireAll, 400);
  setInterval(requestModelWarm, 60000);
}})();
"""
