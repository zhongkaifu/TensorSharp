// ============================================================================
// TensorAgent — the phone client.
//
// It speaks the same loopback API the desktop Web UI speaks, so every capability
// the app has is still reachable; what is different is the shape of the surface
// around it. Written as one file with no dependencies because it is served from
// the app bundle over 127.0.0.1 and a build step for a single page would be a
// cost with no return.
// ============================================================================
(function () {
  'use strict';

  // ---- the interface's strings ---------------------------------------------
  // /i18n.js, served ahead of this script, holds them in the language the app is
  // showing and has already translated the markup (data-i18n). Every word this
  // script puts on screen comes from there: t(key, { name: value }), and
  // tn(key, count) for text that counts, with keys from page.json. Text the model
  // reads, or that is compared with what it wrote, stays English.
  var I18N = window.TensorAgentI18n;
  var t = I18N && I18N.t ? I18N.t : function (key) { return key; };
  var tn = I18N && I18N.tn ? I18N.tn : function (key) { return key; };
  // The same language for the numbers and dates this script formats itself.
  var LANG = (I18N && I18N.lang) || 'en';

  var $ = function (id) { return document.getElementById(id); };
  var chat = $('chat'), text = $('text'), send = $('send'), busy = $('busy');
  var modelBtn = $('model'), hold = $('hold'), abc = $('abc');

  var state = {
    model: null, arch: null, backend: null, video: null, image: null, contextTokens: 0,
    modelContextTokens: 0, visionReady: false,
    acceptsVisionProjector: true,
    visionChecking: false,
    session: null, conversation: null,
    history: [],            // {role, content, attachments}
    attachments: [],        // /api/upload responses
    maskEditing: false,
    skills: [],             // selected skill names
    knowledgeCollections: [], // explicit scope for this conversation; empty searches nothing
    skillSelectionExplicit: false, // distinguishes untouched discovery from deselect-all
    catalogSkills: [],
    conversations: [],      // the saved chats, for the menu
    generating: false,
    interrupted: false,
    abort: null,
    readerVersion: 0,
    // The id of the generation the HOST is running for this conversation. It is not
    // the same thing as `abort`, and that is the whole point: aborting stops this
    // page reading, while the turn keeps going and can be attached to again.
    turn: null,
    liveView: null,         // the assistant bubble a turn is being rendered into
    resuming: false,
    resumingSince: 0,       // when the lookup behind `resuming` started; a hung one is retried
    lastByteAt: 0,          // when the attached stream last delivered anything, keep-alives included
    modelInfo: null,        // { id, name, state, loading, error } from /api/agent/engine
    modelWatch: 0,
    maxTokens: 2048,
    speech: '',            // BCP-47 for dictation; empty follows the device
    settings: null,
    native: false,         // true when the page is inside the app, not a browser
    knowledgeDirectory: false, // host can choose and recursively index a folder
    dictation: false,      // native pickers can exist without a speech recogniser
    sound: null,           // where the app's own microphone and loudspeaker are, if its web view has none
    composerHint: t('page.composer.message'),
    netMsg: '',            // the host's own wording for a network refusal
    voice: false,          // the composer is the hold-to-talk button
    // Whether the model reasons before answering. It used to be a switch under the
    // composer; it is a Settings choice now ("Show reasoning by default"), because a
    // permanent control for something a user decides once is a poor trade for the only
    // row of chrome a phone composer has. Re-read whenever the chat comes back to the
    // front, so changing it in Settings applies to the very next message.
    think: false,
    // The chat's reasoning-effort level: low, medium, high or xhigh, or '' for the model's
    // default. Seeded from Settings ("Reasoning effort") like `think`, kept with the chat,
    // and sent as reasoning_effort only while reasoning is on.
    effort: '',
    // Spoken replies (a model that speaks: LFM3-Omni with its projector). /api/models'
    // speechOutput when it is available, else null; the switch is shown only then.
    speechOutput: null,
    // A recording sent alone is what the user says to this model (/api/models' spokenTurns).
    spokenTurns: false,
    // The model can be called (/api/models' calls when they are available, else null).
    calls: null,
    speakReplies: false,
    speechVoice: null,
  };

  // ---- tiny helpers --------------------------------------------------------
  function el(tag, cls, txt) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (txt != null) n.textContent = txt;
    return n;
  }
  // A non-2xx is a failure. fetch RESOLVES for 403 and 500 -- only a dropped
  // connection rejects -- so a caller that just fires this off cannot tell a refused
  // request from a delivered one. That is survivable for a telemetry ping and not for
  // the menu, where the whole effect of the tap is this request arriving.
  // Retried ONCE when the failure is the transport's, not the host's. The one time that
  // happens for real is the first request after the app comes back from the background:
  // the host closes idle keep-alive connections after 15 s, iOS reclaims a suspended
  // app's sockets, and CFNetwork replays a GET on a fresh connection but never a POST
  // (QA1941) -- so the POST is the one that surfaces as "Load failed" while the GETs
  // around it quietly succeed. Every caller of this is idempotent or a nudge: claiming
  // a share peeks, stopping a turn twice stops it once, and the settings are a whole
  // document. The chat request itself does not go through here.
  function post(url, body, retried) {
    return fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {}),
    }).then(function (r) {
      if (!r.ok) throw new Error(t('page.error.httpStatus', { url: url, status: r.status }));
      return r;
    }, function (e) {
      throw transportError(e);
    }).catch(function (e) {
      if (retried || !networkFailure(e)) throw e;
      note('post-retry', url + ': ' + ((e && e.message) || e));
      return delay(300).then(function () { return post(url, body, true); });
    });
  }
  /**
   * A request that the TRANSPORT failed -- fetch() rejecting, or a stream's read()
   * rejecting -- as opposed to anything that went wrong with what came back. WebKit
   * reports both with a TypeError, so the type alone cannot tell "Load failed" from a
   * bug in this file; the boundary at which the error arose can, and marks it.
   */
  function transportError(e) {
    if (e && e.transport) return e;
    var t = new Error((e && e.message) || 'Load failed');
    t.name = (e && e.name) || 'TypeError';
    t.transport = true;
    return t;
  }
  function networkFailure(e) { return !!e && e.transport === true && e.name !== 'AbortError'; }
  function delay(ms) { return new Promise(function (ok) { setTimeout(ok, ms); }); }
  /** A GET with a deadline, for the lookups that must not be able to wedge a flag forever. */
  function fetchTimed(url, ms) {
    var ctrl = new AbortController();
    var timer = setTimeout(function () { try { ctrl.abort(); } catch (e) {} }, ms);
    return fetch(url, { signal: ctrl.signal }).then(function (r) {
      clearTimeout(timer);
      return r;
    }, function (e) {
      clearTimeout(timer);
      throw transportError(e);
    });
  }

  // ---- what happened, for the app to read back ----------------------------
  //
  // The page cannot log anywhere the app can see: its console is gone the moment the
  // app is backgrounded, which is when the things worth knowing happen. So it keeps a
  // short record of its own transport events -- visibility changes, streams ending,
  // requests failing, recoveries -- and the app pulls it over the bridge into
  // logs/background.log when the app comes back to the front. Kinds and ids only,
  // never message text.
  var diag = [];
  function note(kind, detail) {
    diag.push({ t: Date.now(), k: kind, d: detail == null ? '' : String(detail).slice(0, 160) });
    if (diag.length > 120) diag.shift();
  }
  /** Whether the chat's last line is in view, give or take `px` (90: a line or two). */
  function atBottom(px) { return chat.scrollHeight - chat.scrollTop - chat.clientHeight < (px == null ? 90 : px); }
  // Where this page last scrolled the chat itself: the scroll event that follows is not the user's.
  var scrolledTo = -1;
  function toBottom() {
    // Never under a finger: a drag or its momentum is the user's, and moving the chat
    // beneath it is what made it shake and spring back to the bottom mid-answer.
    if (touching) return;
    chat.scrollTop = chat.scrollHeight;
    scrolledTo = chat.scrollTop;
    paintJump();
  }

  // ---- the layout follows the VISIBLE viewport ----------------------------
  // The single most important line in this file for a phone. Without it the
  // keyboard pushes the composer below the fold and WebKit scrolls the document
  // to chase it, taking the conversation off the top of the screen.
  var vv = window.visualViewport, pendingVh = 0;
  function applyVh() {
    document.documentElement.style.setProperty('--vh', (vv ? vv.height : window.innerHeight) + 'px');
    if (window.scrollY !== 0) window.scrollTo(0, 0);
  }
  function scheduleVh() {
    if (pendingVh) return;
    pendingVh = requestAnimationFrame(function () { pendingVh = 0; applyVh(); });
  }
  if (vv) { vv.addEventListener('resize', scheduleVh); vv.addEventListener('scroll', scheduleVh); }
  window.addEventListener('orientationchange', function () { setTimeout(applyVh, 200); });
  applyVh();

  // ---- following the newest line ------------------------------------------
  //
  // The chat follows its newest line while the user is at the bottom, and stops the
  // moment the user scrolls away from it -- by touch, wheel or key -- until they come back
  // to the bottom, or tap the arrow that offers the way back. It used to decide on every
  // scroll event, its own included, that "within 90 px of the bottom" meant following:
  // a drag upward during an answer was taken back on the next paint, over and over, so the
  // chat shook under the finger and could not be scrolled up while the model wrote.
  var stickBottom = true, touching = false, lastInputAt = 0;
  function userInput() { lastInputAt = Date.now(); }
  function userScrolled() {
    // The user's own scroll, or the momentum of one: follow again only at the very bottom.
    stickBottom = atBottom(24);
    paintJump();
  }
  chat.addEventListener('touchstart', function (e) {
    touching = true; userInput();
    speechLogScroll(e && e.isTrusted === false ? 'touch-synthetic' : 'touch');
  }, { passive: true });
  chat.addEventListener('touchmove', function () { userInput(); stickBottom = false; paintJump(); }, { passive: true });
  function touchEnded() { touching = false; userInput(); if (atBottom(24)) { stickBottom = true; paintJump(); } }
  chat.addEventListener('touchend', touchEnded, { passive: true });
  chat.addEventListener('touchcancel', touchEnded, { passive: true });
  chat.addEventListener('wheel', function (e) {
    userInput();
    speechLogScroll('wheel');
    if (e && e.deltaY < 0) { stickBottom = false; paintJump(); }
  }, { passive: true });
  document.addEventListener('keydown', function (e) {
    if (!e || ['PageUp', 'PageDown', 'ArrowUp', 'ArrowDown', 'Home', 'End', ' '].indexOf(e.key) < 0) return;
    var target = e.target && e.target.tagName;
    if (target === 'TEXTAREA' || target === 'INPUT' || target === 'SELECT') return;
    userInput();
  });
  chat.addEventListener('scroll', function () {
    speechLogScroll('scroll');
    if (chat.scrollTop === scrolledTo) return; // this page's own, or the content growing under it
    scrolledTo = -1;
    // A finger on the glass, or the glide after it, or a wheel or key a moment ago.
    // Nothing else turns following back on: iOS moves a scroll view by itself now and then
    // (measured on the phone: a chat held 80 px up drifted back down and started following).
    if (touching || Date.now() - lastInputAt < 1500) userScrolled();
  });

  // The way back to the newest line, while the user is reading above it.
  var jump = null;
  function paintJump() {
    if (!jump) return;
    var away = !stickBottom && !atBottom(24);
    if (jump.hidden === !away) return;
    jump.hidden = !away;
  }
  (function () {
    var composer = $('composer');
    if (!composer) return;
    jump = el('button', 'jump-latest', '↓');
    jump.type = 'button';
    jump.hidden = true;
    jump.title = t('page.chat.jumpToLatest');
    jump.setAttribute('aria-label', jump.title);
    jump.addEventListener('click', function () {
      stickBottom = true;
      touching = false;
      toBottom();
    });
    composer.appendChild(jump);
  })();
  if (vv) vv.addEventListener('resize', function () { if (stickBottom) setTimeout(toBottom, 60); });
  text.addEventListener('focus', function () { if (stickBottom) { setTimeout(toBottom, 60); setTimeout(toBottom, 350); } });

  // ---- markdown ------------------------------------------------------------
  // Deliberately small: fenced code, inline code, bold/italic, links, headings
  // and lists. Everything is escaped first, so a model that emits HTML cannot
  // put nodes into this page -- quotes included, because a link or an image puts
  // the model's text inside a double-quoted attribute, and an unescaped quote there
  // let an answer containing ![x" onerror="...](y) run script in the page that holds
  // the launch token (found 2026-09-30; any page, file or text the model repeats
  // could carry it).
  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  // Where a link the model wrote may point: the web, mail, or a path on this origin
  // (a generated file). Anything else -- javascript:, data:, another scheme -- stays
  // text. An image may only come from this origin: one from anywhere else would be
  // fetched the moment the answer rendered, whatever the network setting says.
  var LINK_OK = /^(https?:\/\/|mailto:|\/(?!\/))/i;
  var IMAGE_OK = /^\/(?!\/)/;
  function render(md) {
    var out = '', rest = String(md == null ? '' : md), fence = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)(?:```|$)/;
    var m;
    while ((m = fence.exec(rest))) {
      out += inline(rest.slice(0, m.index));
      out += '<pre><code>' + esc(m[2]) + '</code></pre>';
      rest = rest.slice(m.index + m[0].length);
    }
    return out + inline(rest);
  }
  function inline(s) {
    var t = esc(s);
    t = t.replace(/`([^`\n]+)`/g, function (_, c) { return '<code>' + c + '</code>'; });
    t = t.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    t = t.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
    // Images before links: an image is a link with a bang in front of it. Both work
    // on the escaped text, so what lands in an attribute cannot close it.
    t = t.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, function (all, alt, src) {
      if (IMAGE_OK.test(src)) return '<img alt="' + alt + '" src="' + src + '">';
      return LINK_OK.test(src) ? '<a href="' + src + '" target="_blank" rel="noopener">' + (alt || src) + '</a>' : all;
    });
    t = t.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, function (all, label, href) {
      return LINK_OK.test(href) ? '<a href="' + href + '" target="_blank" rel="noopener">' + label + '</a>' : all;
    });
    t = t.replace(/^### (.*)$/gm, '<strong>$1</strong>');
    t = t.replace(/^## (.*)$/gm, '<strong>$1</strong>');
    t = t.replace(/^# (.*)$/gm, '<strong>$1</strong>');
    return t.split(/\n{2,}/).map(block).join('');
  }
  // A GitHub-style table -- a header row, a row of dashes with the same number of
  // cells, then body rows -- becomes a <table>; the lines around it stay a paragraph.
  // Models answer comparisons with tables, and this page printed them as rows of
  // pipes. It runs on text inline() has already escaped and marked up.
  var TABLE_RULE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
  function cells(row) {
    var s = row.trim();
    if (s.charAt(0) === '|') s = s.slice(1);
    if (s.charAt(s.length - 1) === '|') s = s.slice(0, -1);
    return s.split('|').map(function (c) { return c.trim(); });
  }
  function block(p) {
    var lines = p.split('\n');
    for (var i = 0; i + 1 < lines.length; i++) {
      if (lines[i].indexOf('|') < 0 || lines[i + 1].indexOf('-') < 0 || !TABLE_RULE.test(lines[i + 1])) continue;
      var head = cells(lines[i]);
      if (cells(lines[i + 1]).length !== head.length) continue;
      var end = i + 2;
      while (end < lines.length && lines[end].indexOf('|') >= 0) end++;
      var html = '<table><thead><tr>' + head.map(function (c) { return '<th>' + c + '</th>'; }).join('') + '</tr></thead><tbody>';
      for (var r = i + 2; r < end; r++) {
        var row = cells(lines[r]);
        html += '<tr>' + head.map(function (_, c) { return '<td>' + (row[c] || '') + '</td>'; }).join('') + '</tr>';
      }
      return (i > 0 ? paragraph(lines.slice(0, i)) : '') + html + '</tbody></table>'
        + (end < lines.length ? block(lines.slice(end).join('\n')) : '');
    }
    return paragraph(lines);
  }
  function paragraph(lines) {
    return '<p>' + lines.join('<br>') + '</p>';
  }

  // ---- an answer, rendered as it is written ----------------------------------
  //
  // An answer used to be rendered whole into its bubble at every read: the cost of a paint
  // grew with the answer, so a long reply's paints took more and more of the one thread that
  // also schedules its speech, and laid the whole bubble out again each time. What render()
  // makes of text before a blank line outside a code fence does not depend on what follows,
  // so those settled blocks are rendered once, appended, and only the block still being
  // written is rendered again (render(a + '\n\n' + b) is render(a) + render(b) there).

  /** The last blank-line run of `md` that later text cannot change: [its start, its end], or null. */
  function settledCut(md) {
    // The same fences render() finds, in the same order.
    var fence = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)(?:```|$)/g, gap = /\n{2,}/g;
    var cut = null, from = 0, m;
    function runsBefore(end) {
      gap.lastIndex = from;
      for (var g = gap.exec(md); g && g.index < end; g = gap.exec(md))
        if (g.index + g[0].length <= end) cut = [g.index, g.index + g[0].length];
    }
    while ((m = fence.exec(md))) {
      runsBefore(m.index);
      // A fence still open runs to the end: nothing from its opening on is settled.
      if (m[0].slice(-3) !== '```') return cut;
      from = m.index + m[0].length;
      fence.lastIndex = from;
    }
    runsBefore(md.length);
    return cut;
  }

  /**
   * Show `md` in the view's bubble: the blocks that have settled since the last paint are
   * appended, and the block still growing replaces itself. A text that is not the last one
   * continued (a replace, a retraction), or a bubble something else has written into, is
   * rendered again from the top. `whole` renders it in one piece, as a finished answer is.
   * The text lives in a box of its own at the top of the bubble, so the picture, clip or
   * spoken-reply player under it is left alone.
   */
  function renderAnswer(view, md, whole) {
    var s = view.md;
    if (!s || s.box.parentNode !== view.bubble) {
      var box = el('div', 'md');
      view.bubble.insertBefore(box, view.bubble.children[0] || null);
      s = view.md = { box: box, parts: null, tail: null };
    }
    if (whole) {
      s.box.innerHTML = render(md);
      s.parts = s.tail = null;
      return;
    }
    if (!s.parts || s.parts.parentNode !== s.box || s.tail.parentNode !== s.box
        || md.length < s.done || md.slice(0, s.done) !== s.text) {
      s.box.innerHTML = '';
      s.parts = el('div', 'md');
      s.tail = el('div', 'md');
      s.box.appendChild(s.parts);
      s.box.appendChild(s.tail);
      // done/text: the settled text; run: where the blank-line run after it starts; from: where the next block starts.
      s.done = 0; s.run = -1; s.from = 0; s.text = ''; s.html = ''; s.tailHtml = null;
    }
    var cut = settledCut(md);
    if (cut && cut[0] > s.run) {
      // A new blank line: the block before it is settled (an empty one too: render('') is a paragraph).
      var part = el('div', 'md md-part'), html = render(md.slice(s.from, cut[0]));
      part.innerHTML = html;
      s.parts.appendChild(part);
      s.html += html;
      s.done = cut[0];
      s.run = cut[0];
      s.text = md.slice(0, cut[0]);
    }
    // The same run, perhaps grown by another newline: the live block starts after it.
    if (cut && cut[0] === s.run) s.from = cut[1];
    var tail = render(md.slice(s.from));
    if (tail !== s.tailHtml) { s.tail.innerHTML = tail; s.tailHtml = tail; }
  }

  /** The finished answer, exactly as render() makes it: kept as it is when the pieces add up to that. */
  function settleAnswer(view, md) {
    var s = view.md;
    if (s && s.box.parentNode === view.bubble && s.parts && s.parts.parentNode === s.box
        && md.slice(0, s.done) === s.text && s.html + render(md.slice(s.from)) === render(md)) {
      renderAnswer(view, md);
      return;
    }
    renderAnswer(view, md, true);
  }

  // ---- attachments, as the transcript holds them ---------------------------
  //
  // An attachment survives a chat being closed only if what is saved is enough to
  // rebuild it, and for a long time it was not: the page sent the model its file
  // paths and told the transcript nothing, so reopening a chat gave back the words
  // and a blank where the photo had been. What is saved now is the chip itself —
  // the stored name, the name the user knows it by, what kind of thing it is — and
  // every URL is derived from the stored name rather than remembered, so a saved
  // chat cannot point at an address that has moved.

  /** Where the loopback server serves an upload from, by its stored name. */
  function uploadUrl(name) {
    return name ? '/uploads/' + encodeURIComponent(name) : '';
  }
  /** The stored name out of a /uploads/ URL, for a reply that gave us one. */
  function uploadName(url) {
    if (!url) return '';
    try { return decodeURIComponent(String(url).split('/').pop()); } catch (e) { return String(url).split('/').pop(); }
  }
  /** The file itself: the original the user attached. */
  function fileUrlOf(a) { return a.url || uploadUrl(a.file); }
  /** What to SHOW. A HEIC has a PNG beside it because no browser renders HEIC. */
  function previewOf(a) {
    return a.previewUrl || (a.previewFile ? uploadUrl(a.previewFile) : fileUrlOf(a));
  }
  /** Editing coordinates must use the full-size conversion, never a HEIC thumbnail. */
  function editImageOf(a) {
    return a.editUrl || (a.editFile ? uploadUrl(a.editFile) : previewOf(a));
  }
  function imageSelectionUnavailable(a) {
    if (a.editUnavailableReason) return a.editUnavailableReason;
    if (/\.(heic|heif)$/i.test(a.file || '') || /\.(heic|heif)$/i.test(a.fileName || '')) {
      if (!a.editUrl && !a.editFile) return t('page.imageSelection.reattachHeic');
    }
    return '';
  }
  // The name a picture the image model made is attached under when it is picked up to be
  // edited. English whatever the interface speaks: an attachment's name is also the name
  // its file is given where the model's code can open it, and the transcript keeps it.
  var GENERATED_IMAGE = 'Generated image';
  /** The name to SHOW for an attachment: the generated picture's in the interface's language. */
  function shownName(a) {
    return a.fileName === GENERATED_IMAGE ? t('page.chips.generatedImage') : a.fileName;
  }
  /** The chip, reduced to what has to survive: no page-session URLs, no file text. */
  function chipOf(a) {
    var chip = {
      file: a.file,
      fileName: a.fileName || a.file,
      mediaType: a.mediaType || 'text',
    };
    var preview = a.previewFile || (a.previewUrl ? uploadName(a.previewUrl) : '');
    if (preview) chip.previewFile = preview;
    var edit = a.editFile || (a.editUrl ? uploadName(a.editUrl) : '');
    if (edit) chip.editFile = edit;
    if (a.editUnavailableReason) chip.editUnavailableReason = a.editUnavailableReason;
    if (Number.isInteger(a.videoFrameIndex)) chip.videoFrameIndex = a.videoFrameIndex;
    if (typeof a.videoStrength === 'number') chip.videoStrength = a.videoStrength;
    if (a.frames && a.frames.length) chip.frames = a.frames.slice();
    if (a.fileBacked === true) chip.fileBacked = true;
    if (typeof a.pageCount === 'number') chip.pageCount = a.pageCount;
    if (typeof a.extractedPageCount === 'number') chip.extractedPageCount = a.extractedPageCount;
    if (typeof a.renderedAsImages === 'boolean') chip.renderedAsImages = a.renderedAsImages;
    if (a.maskPath) {
      chip.maskPath = a.maskPath; chip.maskMode = a.maskMode || 'grayscale';
      chip.maskFeather = a.maskFeather || 0; chip.maskCrop = !!a.maskCrop;
      if (a.maskInvert) chip.maskInvert = true;
      if (typeof a.maskCropPadding === 'number') chip.maskCropPadding = a.maskCropPadding;
      setSelectionTransparency(chip, a);
    }
    return chip;
  }

  /** The transparency a selection asks for: the source's own alpha kept, a matte's, or (neither) the model's. */
  function setSelectionTransparency(target, from) {
    delete target.maskPreserveSourceAlpha; delete target.maskForegroundMattePath;
    if (from && from.maskPreserveSourceAlpha) target.maskPreserveSourceAlpha = true;
    else if (from && from.maskForegroundMattePath) target.maskForegroundMattePath = from.maskForegroundMattePath;
  }

  function clearImageSelection(attachment) {
    delete attachment.maskPath; delete attachment.maskMode; delete attachment.maskFeather; delete attachment.maskCrop;
    delete attachment.maskInvert; delete attachment.maskCropPadding;
    setSelectionTransparency(attachment, null);
  }

  function imageSource(attachments) {
    return attachments.filter(function (a) { return a.mediaType === 'image'; })[0];
  }

  function hasActiveImageSelection(attachment) {
    return attachment && attachment.maskPath && attachment._maskActive !== false;
  }

  function promoteImageSource(attachment) {
    var index = state.attachments.indexOf(attachment);
    if (index > 0) state.attachments.unshift(state.attachments.splice(index, 1)[0]);
  }

  function deactivateImageSelections() {
    state.attachments.forEach(function (a) { if (a.mediaType === 'image') a._maskActive = false; });
  }

  /**
   * What the user typed, out of a message that also carries a file's content.
   *
   * A text upload is sent to the model as "[File: notes.md] … [End of file]" in front
   * of the question, because that is how the model reads it. Rendering that back into
   * the bubble on a resumed chat would show the user a wall of their own file where
   * their sentence used to be. Mirrors Conversation.StripFileEnvelopes on the host.
   */
  function displayText(content) {
    var text = content == null ? '' : String(content);
    if (text.indexOf('[File: ') !== 0) return text;
    var end = text.lastIndexOf('[End of file]');
    return end < 0 ? text : text.slice(end + '[End of file]'.length).replace(/^\s+/, '');
  }

  // ---- the transcript ------------------------------------------------------
  function clearEmpty() { var e = $('empty'); if (e) e.remove(); }

  /** One attachment, rendered as the thing it is rather than as a paperclip. */
  function attachmentNode(a) {
    var kind = a.mediaType || 'text';
    if (kind === 'image') {
      var img = document.createElement('img');
      img.src = previewOf(a); img.alt = shownName(a) || t('page.attachment.imageAlt');
      img.loading = 'lazy';
      return img;
    }
    if (kind === 'audio') {
      var audio = document.createElement('audio');
      audio.controls = true; audio.preload = 'none'; audio.src = fileUrlOf(a);
      return audio;
    }
    if (kind === 'video') {
      var video = document.createElement('video');
      video.controls = true; video.preload = 'none'; video.playsInline = true;
      if (a.frames && a.frames.length) video.poster = uploadUrl(a.frames[0]);
      video.src = fileUrlOf(a);
      return video;
    }
    // A document is a link, not a label. It was a label, and a user who reopened a
    // chat could see that they had attached a PDF and had no way to open it.
    var link = document.createElement('a');
    link.className = 'filechip';
    link.href = fileUrlOf(a);
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = (kind === 'pdf' ? '📕 ' : '📄 ') + (a.fileName || a.file);
    return link;
  }

  /**
   * The clip a video model made, and its soundtrack when the host kept that as a file
   * of its own. Built the same way for a turn as it finishes and for a reopened chat.
   */
  function clipNode(src) {
    var video = document.createElement('video');
    // Inline, or an iPhone takes it fullscreen the moment it plays. Looped, because a
    // generated clip lasts only seconds and a single play is easy to miss.
    // 'metadata' rather than an attachment's 'none': the header of a clip a few seconds
    // long costs next to nothing to read, and with it read the controls can show the
    // clip's length before it plays.
    video.controls = true; video.playsInline = true; video.loop = true;
    video.preload = 'metadata';
    if (src) video.src = src;
    return video;
  }
  function soundNode(src) {
    var audio = document.createElement('audio');
    audio.controls = true; audio.preload = 'metadata';
    if (src) audio.src = src;
    return audio;
  }

  // ---- spoken replies ------------------------------------------------------
  //
  // A model that speaks streams its reply as text and as 80 ms PCM16 chunks, in the
  // order it makes them. The chunks play as they arrive through one AudioContext,
  // created and resumed inside the tap that sends (a WebView starts audio only from a
  // user gesture); the finished reply is a WAV under /uploads that the turn keeps as a
  // player and a Save link, in a reopened chat too.

  /** The names the page shows for the voices the host lists (any other shows as sent). */
  var VOICE_NAMES = { female: 'page.speech.voiceFemale', male: 'page.speech.voiceMale' };

  function speaksReplies() { return !!state.speechOutput && state.speakReplies && !activeCall; }

  /** The voice that is shown as picked: the user's, if the loaded model has it, else its first. Null where there is no choice. */
  function pickedVoice() {
    var voices = (state.speechOutput && state.speechOutput.voices) || [];
    return voices.length < 2 ? null : voices.indexOf(state.speechVoice) >= 0 ? state.speechVoice : voices[0];
  }

  /** Speaks in this voice from now on, after the next launch too. */
  function pickVoice(name) {
    state.speechVoice = name || null;
    if (!state.settings) return;
    state.settings = Object.assign({}, state.settings, { speechVoice: name || '' });
    post('/api/agent/settings', state.settings).catch(function (e) { note('voice-not-kept', (e && e.message) || e); });
  }

  /** The request's `speech`: true, or the picked voice when the model has several. */
  function speechField() {
    var voice = pickedVoice();
    return voice ? { voice: voice } : true;
  }

  function paintSpeech() {
    var bar = $('speechbar'), toggle = $('speech-toggle'), picker = $('speech-voice');
    if (!bar || !toggle || !picker) return;
    bar.style.display = state.speechOutput ? '' : 'none';
    toggle.checked = speaksReplies();
    toggle.setAttribute('aria-checked', speaksReplies() ? 'true' : 'false');
    var voices = (state.speechOutput && state.speechOutput.voices) || [];
    picker.innerHTML = '';
    voices.forEach(function (name) {
      var option = el('option', null, VOICE_NAMES[name] ? t(VOICE_NAMES[name]) : name);
      option.value = name;
      picker.appendChild(option);
    });
    picker.value = pickedVoice() || '';
    // A call speaks in this voice too, so nobody has to turn the switch on to find it.
    picker.style.display = (speaksReplies() || state.calls && !activeCall) && voices.length > 1 ? '' : 'none';
    $('speech-voices').style.display = state.speechOutput && state.speechOutput.cloning && !activeCall ? '' : 'none';
  }

  /**
   * Ask WebKit to play this page's sound as playback ('playback') or as it chooses
   * ('auto'). Left to itself, WebKit plays Web Audio under the ambient audio-session
   * category, which the iPhone's Silent mode (the Ring/Silent switch, or the Action
   * button) mutes, while an <audio> element plays as media and is heard: so on a phone
   * set to silent a reply's live chunks played into nothing and only the finished
   * reply's player could be heard. The Audio Session API (navigator.audioSession,
   * WebKit) is how a page asks for playback; where it is absent this does nothing.
   *
   * Playback does not mix: it pauses the user's music or podcast. So it is asked for
   * only for a spoken reply -- from the tap that sends it and again with each of its
   * chunks -- and given back ('auto') once that reply's audio has finished playing,
   * which lets the other audio come back after every reply.
   */
  function speechSession(type) {
    var session = navigator.audioSession;
    if (!session || (recording && type !== 'auto')) return;
    try { if (session.type !== type) session.type = type; }
    catch (e) { note('speech-session-failed', (e && e.message) || e); }
  }

  /**
   * A voice is being recorded (voice.js). No reply is spoken meanwhile: it would be heard
   * in the recording, and WebKit gives a page that has asked for playback no microphone.
   */
  var recording = false;
  document.addEventListener('ts-recording', function (e) {
    recording = e.detail;
    if (recording) { stopLiveSpeech(); speechSession('auto'); }
  });

  var speechContext = null;
  /**
   * Create or resume the AudioContext inside a tap, so a reply's chunks may play;
   * `forReply` (the send) also asks for playback, before the context resumes under it.
   * The switch primes the context without it: an idle context must not pause the
   * user's music.
   */
  function primeSpeech(forReply) {
    if (!speaksReplies()) return null;
    var Context = window.AudioContext || window.webkitAudioContext;
    if (!Context) return null;
    if (forReply) speechSession('playback');
    try {
      if (!speechContext || speechContext.state === 'closed') {
        var context = speechContext = new Context();
        context.onstatechange = function () {
          note('speech-context', context.state);
          if (context === speechContext) speechLogState('statechange');
        };
      }
      wakeSpeech();
    } catch (e) {
      note('speech-context-failed', (e && e.message) || e);
      speechContext = null;
    }
    return speechContext;
  }

  /**
   * Resume the AudioContext when it is not running: 'suspended', or WebKit's
   * 'interrupted' -- a call, Siri, dictation, or the app in the background, any of which
   * can happen while a reply is being spoken. The send primes it, but a reply outlives
   * the tap that sent it, and a chunk scheduled on a context that is not running is never
   * heard. The app's WebView lets audio start without a gesture, so a resume here works
   * there; a browser that still wants a tap leaves it suspended until the next one.
   */
  function wakeSpeech() {
    var context = speechContext;
    if (!context || context.state === 'running' || context.state === 'closed' || !context.resume) return;
    try {
      var resumed = context.resume();
      if (resumed && resumed.catch) resumed.catch(function (e) { note('speech-resume-failed', (e && e.message) || e); });
    } catch (e) {
      note('speech-resume-failed', (e && e.message) || e);
    }
  }

  /**
   * The spoken replies are over for now: give the category back and let the context
   * rest, so WebKit can end its audio session and the user's music or podcast resumes.
   * Not while a reply is still sounding, nor while a spoken turn is still being answered
   * (its chunks would only take both back). The next send, or chunk, wakes it.
   */
  function releaseSpeech(why) {
    if (activeCall || liveSpeech && liveSpeech.speaking()) return;
    if (state.generating && speaksReplies()) return;
    speechSession('auto');
    var context = speechContext;
    if (context && context.state === 'running' && context.suspend) {
      try {
        var suspended = context.suspend();
        if (suspended && suspended.catch) suspended.catch(function () {});
      } catch (e) { /* a context that will not rest is only a context left running */ }
    }
    speechLogState(why || 'released');
  }

  /** Base64 PCM16 little-endian mono to float samples. */
  function pcm16Floats(base64) {
    var bytes = atob(base64), count = bytes.length >> 1;
    var samples = new Float32Array(count);
    for (var i = 0; i < count; i++) {
      var v = bytes.charCodeAt(2 * i) | (bytes.charCodeAt(2 * i + 1) << 8);
      if (v >= 0x8000) v -= 0x10000;
      samples[i] = v / 32768;
    }
    return samples;
  }

  /** The next display frame (a timer where there is none, as in a test), and its cancel. */
  function nextFrame(fn) {
    return window.requestAnimationFrame ? window.requestAnimationFrame(fn) : setTimeout(fn, 0);
  }
  function cancelFrame(id) {
    if (window.cancelAnimationFrame) window.cancelAnimationFrame(id); else clearTimeout(id);
  }
  function clock() { return window.performance && performance.now ? performance.now() : Date.now(); }

  // What the newest spoken turn did, for the app's device check: when its text and each
  // chunk of its speech reached this page, when the player scheduled the chunk, how much
  // speech was queued ahead of the playhead then (lead) and any silence before it (a gap:
  // the queue ran dry), the AudioContext's states, and what the paints cost. Milliseconds
  // since the send.
  var speechLog = null;
  function speechLogStart() {
    speechLog = {
      t0: Date.now(), firstText: -1, lastText: -1, texts: 0, done: -1,
      chunkAt: [], startAt: [], leadAt: [], gaps: [], noPlayer: 0, states: [],
      paints: 0, paintMs: 0, paintMaxMs: 0, scrolls: [],
    };
    speechLogState('send');
  }
  /** Every scroll event of a spoken turn, [ms, why, scrollTop, scrollHeight, clientHeight, following] (the last 300). */
  function speechLogScroll(why) {
    if (!speechLog) return;
    speechLog.scrolls.push([speechLogAt(), why, Math.round(chat.scrollTop), chat.scrollHeight, chat.clientHeight, stickBottom ? 1 : 0]);
    if (speechLog.scrolls.length > 300) speechLog.scrolls.shift();
  }
  function speechLogPaint(ms) {
    if (!speechLog || speechLog.done >= 0) return;
    speechLog.paints++;
    speechLog.paintMs += ms;
    if (ms > speechLog.paintMaxMs) speechLog.paintMaxMs = ms;
  }
  function speechLogAt() { return speechLog ? Date.now() - speechLog.t0 : -1; }
  function speechLogState(when) {
    if (!speechLog) return;
    var s = speechContext ? speechContext.state : 'none';
    var session = navigator.audioSession ? navigator.audioSession.type + '/' + navigator.audioSession.state : 'n/a';
    var last = speechLog.states[speechLog.states.length - 1];
    if (!last || last[2] !== s || last[3] !== session) speechLog.states.push([speechLogAt(), when, s, session]);
  }

  var liveSpeech = null;
  function stopLiveSpeech() {
    if (liveSpeech) liveSpeech.stop();
    liveSpeech = null;
  }

  /**
   * Plays one reply's chunks back to back as they arrive; stop() silences it. onDrained
   * is called once, when the reply has ended (end(), its turn is over; or stop()) and
   * nothing it scheduled is still sounding.
   */
  function speechPlayer(context, onPlaying, onDrained) {
    var sources = [], nextAt = 0, stopped = false, ended = false, drained = false;
    function drain() {
      if (drained || !ended || sources.length) return;
      drained = true;
      if (onDrained) onDrained();
    }
    return {
      push: function (base64, rate) {
        if (stopped || !base64 || !(rate > 0)) return;
        var samples = pcm16Floats(base64);
        if (!samples.length) return;
        var buffer = context.createBuffer(1, samples.length, rate);
        buffer.getChannelData(0).set(samples);
        var source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        // Silence before this chunk: the previous one has already finished playing.
        var gap = nextAt > 0 && nextAt < context.currentTime ? context.currentTime + 0.05 - nextAt : 0;
        nextAt = Math.max(nextAt, context.currentTime + 0.05);
        source.start(nextAt);
        var startsIn = nextAt - context.currentTime;
        nextAt += buffer.duration;
        sources.push(source);
        source.onended = function () {
          var at = sources.indexOf(source);
          if (at >= 0) sources.splice(at, 1);
          if (!sources.length) { onPlaying(false); drain(); }
        };
        onPlaying(true);
        return { startsIn: startsIn, lead: nextAt - context.currentTime, gap: gap };
      },
      /** Whether some of the reply is still scheduled to sound. */
      speaking: function () { return !stopped && sources.length > 0; },
      /** The reply's turn is over: no more chunks will come. */
      end: function () { ended = true; drain(); },
      stop: function () {
        stopped = true;
        sources.forEach(function (source) { try { source.stop(); } catch (e) {} });
        sources = [];
        onPlaying(false);
        ended = true;
        drain();
      },
    };
  }

  /** The box under a reply's text that holds its player, its Save link and its Stop; put
   * back after a repaint of the bubble's text, which replaces its children. */
  function speechBoxOf(view) {
    if (!view.speechBox) view.speechBox = el('div', 'spoken-reply');
    if (view.speechBox.parentNode !== view.bubble) view.bubble.appendChild(view.speechBox);
    return view.speechBox;
  }

  /** A finished spoken reply: the whole of it to play again, and to save. */
  function spokenReplyNode(view, url, seconds) {
    var box = speechBoxOf(view);
    box.querySelectorAll('audio').forEach(function (n) { n.remove(); });
    box.querySelectorAll('.speech-download').forEach(function (n) { n.remove(); });
    box.appendChild(soundNode(url));
    var save = el('a', 'filechip speech-download', typeof seconds === 'number' && isFinite(seconds)
      ? t('page.speech.saveWithLength', { seconds: seconds.toFixed(1) }) : t('page.speech.save'));
    save.href = url;
    save.download = uploadName(url);
    save.setAttribute('download', save.download);
    // A browser downloads the same-origin link; the app's WebView has no download
    // manager, so the app exports the file through its own save picker.
    save.addEventListener('click', function (ev) {
      if (!state.native || ev.defaultPrevented || ev.button) return;
      ev.preventDefault();
      post('/api/agent/events', { type: 'save-audio', url: url, name: save.download })
        .catch(function (error) {
          notice(t('page.speech.saveFailed', { error: (error && error.message) || error }), 'error');
        });
    });
    box.appendChild(save);
    return box;
  }

  function addTurn(role, content, attachments, extra) {
    clearEmpty();
    var turn = el('div', 'turn ' + (role === 'user' ? 'me' : 'bot'));
    var b = el('div', 'bubble');
    if (attachments && attachments.length) {
      attachments.forEach(function (a) {
        if (a && a.file) b.appendChild(attachmentNode(a));
      });
    }
    if (content) {
      var body = el('div');
      body.innerHTML = render(content);
      b.appendChild(body);
    }
    var entry = extra && extra.entry;
    if (extra && extra.imageUrl) {
      var made = document.createElement('img');
      made.src = extra.imageUrl; made.alt = t('page.image.generatedAlt');
      b.appendChild(made);
      imageActions(b, made, extra.imageUrl, entry, newestImageRequest());
    }
    if (extra && extra.videoUrl) {
      b.appendChild(clipNode(extra.videoUrl));
      if (extra.audioUrl) b.appendChild(soundNode(extra.audioUrl));
    } else if (extra && extra.audioUrl) {
      // A spoken reply: the whole of it, to play again or save.
      spokenReplyNode({ bubble: b }, extra.audioUrl, entry && entry.audioSeconds);
    }
    turn.appendChild(b);
    chat.appendChild(turn);
    turn.entry = entry;
    if (entry && entry.call) showCall(turn, entry.call);
    // The files this turn produced, put back the way the live turn showed them.
    // They are the point of the turn far more often than the prose is.
    if (extra && extra.artifacts) extra.artifacts.forEach(function (f) { fileLine({ turn: turn, bubble: b }, f); });
    var view = { turn: turn, bubble: b, entry: entry };
    if (role === 'assistant' && entry && entry.thinking) {
      var reasoning = el('details', 'think');
      reasoning.appendChild(el('summary', null, t('page.turn.reasoning')));
      reasoning.appendChild(el('div', 'body', entry.thinking));
      turn.insertBefore(reasoning, b);
    }
    if (role === 'assistant' && extra && extra.stats) showTurnStats(view, extra.stats);
    if (role === 'assistant' && entry && entry.knowledgeSources) showKnowledgeSources(view, entry.knowledgeSources, content);
    // What a picture was made from, and on the newest turn the other readings of its
    // request -- or, for a turn that asked instead of guessing, the readings it offered.
    if (entry && extra.imageUrl && entry.imagePlan) {
      showImagePlan(view, entry.imagePlan, entry.imageSources, entry.imagePlanReason, newestImageRequest(), !!extra.latest);
    }
    if (entry && entry.imageChoices && extra.latest) showImageChoices(view, entry.imageChoices, newestImageRequest());
    if (stickBottom) toBottom();
    return view;
  }

  // These are the engine's terminal counters, including reasoning and tool-call
  // generations. Counting the answer fragments here would under-report both tokens
  // and decode speed. Older transcripts and synthetic error frames have no counters.
  function statsOf(s) {
    function number(n) { return typeof n === 'number' && isFinite(n) && n >= 0; }
    function count(n) { return number(n) && Math.floor(n) === n && n <= 2147483647; }
    if (!s || !count(s.tokenCount) || !number(s.elapsed) || !number(s.tokPerSec)) return null;
    var stats = { tokenCount: s.tokenCount, elapsed: s.elapsed, tokPerSec: s.tokPerSec };
    ['promptTokens', 'kvReusedTokens'].forEach(function (key) {
      if (count(s[key])) stats[key] = s[key];
    });
    if (number(s.kvReusePercent)) stats.kvReusePercent = s.kvReusePercent;
    if (s.aborted === true) stats.aborted = true;
    if (s.truncated === true) stats.truncated = true;
    return stats;
  }

  function showTurnStats(view, value) {
    var stats = statsOf(value);
    if (!stats) return;
    var line = t('page.turn.stats', {
      tokens: stats.tokenCount, seconds: stats.elapsed.toFixed(1), speed: stats.tokPerSec.toFixed(1),
    });
    if (stats.promptTokens > 0) {
      var reused = stats.kvReusedTokens || 0;
      var percent = typeof stats.kvReusePercent === 'number'
        ? stats.kvReusePercent : 100 * reused / stats.promptTokens;
      line += ' · ' + t('page.turn.kvStats', { reused: reused, prompt: stats.promptTokens, percent: percent.toFixed(0) });
    }
    if (stats.truncated) line += ' · ' + t('page.turn.truncated');
    if (stats.aborted) line += ' · ' + t('page.turn.aborted');
    if (!view.stats || view.stats.parentNode !== view.turn) {
      view.stats = el('div', 'turn-stats');
      view.turn.appendChild(view.stats);
    }
    view.stats.textContent = line;
  }

  // What the assistant is doing, and what it did.
  //
  // The desktop page shows a live activity block and DELETES it when the step
  // finishes, which suits a wide screen you are watching. On a phone the useful
  // thing is the opposite: a short trace that stays, so a user who looked away can
  // see that it read a skill, ran a script and edited a file, without scrolling
  // through the raw output of each. Live status while it runs; one line per step
  // once it is done.
  //
  // One entry per tool the host can report progress for. The host names each by its
  // declared name (an alias it accepts, such as str_replace or apply-patch, is reported
  // as the tool it runs). edit_file is no longer declared to the model, but the host
  // still runs it for a model that reaches for it anyway, so its frames still come.
  // Each pair is two keys: the label while the call is being written, and while it runs.
  var TOOL_LABEL = {
    shell: ['page.tool.shell.writing', 'page.tool.shell.running'],
    apply_patch: ['page.tool.applyPatch.writing', 'page.tool.applyPatch.running'],
    read_file: ['page.tool.readFile.writing', 'page.tool.readFile.running'],
    edit_file: ['page.tool.editFile.writing', 'page.tool.editFile.running'],
    write_file: ['page.tool.writeFile.writing', 'page.tool.writeFile.running'],
    skills_list: ['page.tool.skillsList.writing', 'page.tool.skillsList.running'],
    skills_read: ['page.tool.skillsRead.writing', 'page.tool.skillsRead.running'],
    skills_run: ['page.tool.skillsRun.writing', 'page.tool.skillsRun.running'],
    skills_search: ['page.tool.skillsSearch.writing', 'page.tool.skillsSearch.running'],
    skills_inspect: ['page.tool.skillsInspect.writing', 'page.tool.skillsInspect.running'],
    skills_install: ['page.tool.skillsInstall.writing', 'page.tool.skillsInstall.running'],
    spawn_agent: ['page.tool.spawnAgent.writing', 'page.tool.spawnAgent.running'],
    wait_agent: ['page.tool.waitAgent.writing', 'page.tool.waitAgent.running'],
    send_input: ['page.tool.sendInput.writing', 'page.tool.sendInput.running'],
    close_agent: ['page.tool.closeAgent.writing', 'page.tool.closeAgent.running'],
    list_agents: ['page.tool.listAgents.writing', 'page.tool.listAgents.running'],
  };
  function labelFor(tool, phase) {
    var pair = TOOL_LABEL[tool];
    var writing = phase === 'writing';
    if (pair) return t(pair[writing ? 0 : 1]);
    if (!tool) return writing ? t('page.tool.unnamed.writing') : t('page.tool.unnamed.running');
    // An MCP server's tool, mcp__<server>__<tool>: its own name, and the server it belongs to.
    var mcp = /^mcp__(.+?)__(.+)$/.exec(String(tool));
    if (mcp) {
      var args = { tool: mcp[2].replace(/_/g, ' '), server: mcp[1] };
      return writing ? t('page.tool.mcp.writing', args) : t('page.tool.mcp.running', args);
    }
    var name = String(tool).replace(/_/g, ' ');
    return writing ? t('page.tool.unlisted.writing', { tool: name }) : t('page.tool.unlisted.running', { tool: name });
  }

  // ---- what it is doing RIGHT NOW ------------------------------------------
  //
  // A turn can spend a minute between the question and the first word of the
  // answer: reading a skill, writing a program, running it, reading the output.
  // For all of that the bubble is empty, and an empty bubble on a phone is
  // indistinguishable from an app that has died. So the turn carries a live
  // panel — the step it is on, and the last few lines of whatever text it is
  // producing, be that its reasoning or the command it is typing — which is
  // taken down the moment the answer exists. Shown by default: it is not detail
  // for the curious, it is the only evidence the app is working.
  var TAIL_LINES = 3, TAIL_CHARS = 400;

  /** The last few non-blank lines of a growing text, bounded so a single unbroken
   *  paragraph cannot push the composer off the screen. */
  function tailOf(text) {
    var lines = String(text == null ? '' : text).split('\n');
    var kept = [];
    for (var i = lines.length - 1; i >= 0 && kept.length < TAIL_LINES; i--) {
      if (lines[i].trim().length) kept.unshift(lines[i]);
    }
    var s = kept.join('\n');
    return s.length > TAIL_CHARS ? '…' + s.slice(s.length - TAIL_CHARS) : s;
  }

  // Both of these are called once per TOKEN, so both compare before they write.
  // Setting the same textContent again is a style recalculation and a scroll on every
  // token of a two-thousand-token answer, on the device with the least to spare.
  //
  // The panel is ONE element pinned under the message box, not one per turn. It began
  // inside the turn, which is where the activity happens — and that is exactly why it
  // did not work: by the time a program has been written and run, the answer is
  // streaming and the top of the turn is several screens up, so the user had to scroll
  // away from the words arriving to find out whether anything was happening. Under the
  // thumb, above the keyboard, it is the same information without the scroll.
  var activity = $('activity');
  var activityLabel = activity.querySelector('.label');
  var activityTail = activity.querySelector('.tail');
  var shownLabel = null, shownTail = null, shownClass = null;

  function progress(label, kind) {
    var cls = 'on' + (kind ? ' ' + kind : '');
    if (shownClass !== cls) { shownClass = cls; activity.className = cls; }
    if (label && shownLabel !== label) {
      shownLabel = label;
      activityLabel.textContent = label;
    }
    return activity;
  }
  function progressTail(text) {
    var tail = tailOf(text);
    if (shownTail === tail) return;
    shownTail = tail;
    activityTail.textContent = tail;
  }
  function progressDone() {
    shownLabel = shownTail = null;
    shownClass = '';
    activity.className = '';
    activityLabel.textContent = '';
    activityTail.textContent = '';
  }

  /** One line's worth of a longer string: collapsed, trimmed, elided. */
  function shorten(s, n) {
    var t = String(s == null ? '' : s).replace(/\s+/g, ' ').trim();
    return t.length > n ? t.slice(0, n - 1) + '…' : t;
  }

  function stepLine(view, cls, text) {
    var line = el('div', 'step ' + cls);
    line.appendChild(el('span', 'dot'));
    line.appendChild(el('span', 'txt', text));
    view.turn.insertBefore(line, view.bubble);
    if (stickBottom) toBottom();
    return line;
  }

  // A file a skill script or a command produced. Rendered from the frame rather
  // than from the model's answer, because a small model repeats a download link
  // erratically and the file is the thing the user actually asked for.
  function fileLine(view, file) {
    if (!file || !file.url) return;
    var line = el('div', 'step file');
    line.appendChild(el('span', 'dot'));
    var a = document.createElement('a');
    a.href = file.url;
    a.target = '_blank';
    a.rel = 'noopener';
    a.textContent = '📄 ' + (file.name || t('page.trace.unnamedFile'))
      + (file.bytes ? ' · ' + t('page.trace.kilobytes', { size: Math.max(1, Math.round(file.bytes / 1024)) }) : '');
    line.appendChild(a);
    view.turn.insertBefore(line, view.bubble);
    if (stickBottom) toBottom();
  }

  // One kept line per finished step, and the live label while a step runs. The
  // desktop deletes its activity block when the step ends and renders no history
  // at all; on a phone the trace IS the answer to "what did it just do for 40
  // seconds", so it stays — and it names the thing rather than the category: which
  // skill was read, which file was edited, which command was run.
  function trace(view, f) {
    var phase = String(f.tool_progress || '');
    if (f.tool) view.tool = String(f.tool);
    var tool = view.tool || '';

    if (phase === 'finished') {
      var secs = Math.round(Number(f.seconds) || 0);
      var step = view.step || {};
      // Best first: the skill and resource the host recorded, then the command the
      // model actually ran, then the frame's own detail, then just the label.
      var what = step.skill
        ? step.skill + (step.detail ? ' · ' + step.detail : '')
        : (step.detail || view.detail || f.detail || '');
      var text = labelFor(tool, 'running')
        + (what ? ' · ' + shorten(what, 70) : '')
        + (secs ? ' · ' + t('page.trace.seconds', { seconds: secs }) : '');
      // An install is never shortened: which package, from where, at which commit is
      // the whole point of showing it (the host's provenance line is the detail).
      if (tool === 'skills_install' && step.ok !== false && step.detail) {
        text = t('page.trace.installed', { what: step.detail });
      }

      stepLine(view, step.ok === false ? 'fail' : 'done', text);
      (step.files || []).forEach(function (file) { fileLine(view, file); });

      view.tool = '';
      view.step = null;
      view.detail = '';
      // The strip keeps saying what just finished until the next thing starts. A
      // generation between two tool calls is silent for many seconds, and "Working…"
      // over a blank line says less than the step that has just come back.
      progress(text, step.ok === false ? 'fail' : 'done');
      progressTail('');
      return;
    }
    if (phase !== 'writing' && phase !== 'running') return;
    if (phase === 'running' && f.detail) view.detail = String(f.detail);
    // The elapsed seconds tick once a second while a command runs, which is the
    // difference between "it is doing something" and "it has stopped".
    var elapsed = phase === 'running' ? Math.round(Number(f.seconds) || 0) : 0;
    progress(elapsed
      ? t('page.activity.stepElapsed', { label: labelFor(tool, phase), seconds: elapsed })
      : t('page.activity.step', { label: labelFor(tool, phase) }));
  }

  // What the host did on the model's behalf, recorded as it happened: which skill it
  // read, which script it ran, whether that worked, and what it produced. The frame
  // arrives just before the tool's `finished`, so it is held and used to write that
  // one line rather than adding a second one saying the same thing twice.
  function skillStep(view, f) {
    view.step = {
      skill: f.skill ? String(f.skill) : '',
      detail: f.detail ? String(f.detail) : '',
      ok: f.ok !== false,
      files: f.files || null,
    };
    // Chat installs update the same library as the Skills sheet. Refresh its
    // cached roster immediately, preserving the user's explicit selection.
    if (f.skill_step === 'skills_install' && f.ok === true) {
      loadSkills().catch(function (error) {
        skillsError(t('page.nav.skillsFailed', { error: (error && error.message) || error }));
      });
    }
  }

  function addCopy(turn, getText) {
    var c = el('button', 'copy', t('page.turn.copy'));
    c.addEventListener('click', function () {
      var copied = getText();
      if (navigator.clipboard) navigator.clipboard.writeText(copied);
      c.textContent = t('page.turn.copied'); setTimeout(function () { c.textContent = t('page.turn.copy'); }, 1200);
    });
    turn.appendChild(c);
  }

  function notice(msg, kind) {
    clearEmpty();
    var n = el('div', 'notice' + (kind === 'error' ? ' error' : ''), msg);
    chat.appendChild(n);
    if (stickBottom) toBottom();
    return n;
  }

  // A refusal the user can act on, rather than prose about a switch they have to go
  // and find. The research skill's failure is the case this exists for: it needs the
  // network, the network is off by default, and "network access is disabled by the
  // user" told the reader what happened without telling them what to do about it.
  function noticeWithAction(msg, label, run) {
    var n = notice(msg, 'error');
    var b = el('button', 'notice-action', label);
    b.type = 'button';
    b.addEventListener('click', function () {
      b.disabled = true;
      Promise.resolve(run()).then(function (ok) {
        b.textContent = ok === false ? t('page.action.failed') : t('page.action.done');
      });
    });
    n.appendChild(document.createElement('br'));
    n.appendChild(b);
    return n;
  }

  function turnNetworkOn() {
    var next = Object.assign({}, state.settings || {}, { allowNetwork: true });
    return post('/api/agent/settings', next)
      .then(function (r) { return r.json(); })
      .then(function (s) {
        state.settings = s;
        notice(t('page.network.on'));
        return true;
      })
      .catch(function () { return false; });
  }

  // Offered at most once a turn: a skill that retries three times must not stack
  // three identical buttons.
  function offerNetworkIfRefused(textSeen, offered) {
    if (offered || !state.netMsg) return offered;
    if (String(textSeen).indexOf(state.netMsg) < 0) return offered;
    if (state.settings && state.settings.allowNetwork) return offered;
    noticeWithAction(t('page.network.refused'), t('page.action.turnOnNetwork'), turnNetworkOn);
    return true;
  }

  // ---- calls ---------------------------------------------------------------
  //
  // A live spoken conversation (voice.js) whose voice has this chat's agent work for it. What is said on one stays in the
  // chat as messages with call: 'said', and what the agent is asked for with call: 'task'; /api/chat reads them as such.

  var activeCall = null;
  // The chat that is open. A call holds on to its own, which has: `called`, once there was one; `left`, once another chat was
  // opened instead, with the `turn` that the agent goes on with there; `unkept`, while the host does not have all that was
  // said; `drafts`, what was typed on calls, to give it back if it is refused; `shares`, what of that came from another app,
  // until the host knows that it was sent.
  var here = { drafts: [] };

  /**
   * The turn the agent is in, or null, as a call follows it: { asked, request, session, since, progress, finished } (voice.js). It is the
   * same one until the agent has ended it, also while this page has lost the connection to it.
   */
  var agentTurn = null;
  function newTurn(asked, session, since) {
    var turn = { asked: asked, request: asked ? displayText(asked.content) : '', session: session, since: since, progress: window.TensorSharpVoice.progress() };
    turn.finished = new Promise(function (resolve) { turn.end = resolve; });
    return turn;
  }
  function beginTurn(asked, session, since) { agentTurn = newTurn(asked, session, since); }
  /** What the turn came to: { answer }, with `cut` if it reached the limit of a reply, { error }, { stopped } or, in a chat that this page has left, only that
   *  it is over: { left }. */
  function answered(outcome) {
    var turn = agentTurn;
    agentTurn = null;
    if (turn) turn.end(outcome);
  }

  /** What the agent is still to answer in a chat: its newest message but for what was only said on a call. */
  function unanswered(messages) {
    var last = messages.filter(function (m) { return m.call !== 'said'; }).pop();
    return last && last.role === 'user' ? last : null;
  }

  /** A message as the chat has it: itself or, where the chat was read from the host again since, the one that says the same. */
  function find(message) {
    if (!message || state.history.indexOf(message) >= 0) return message || null;
    return state.history.filter(function (m) {
      return m.role === message.role && m.content === message.content && (m.call || null) === (message.call || null);
    }).pop() || null;
  }

  /** Puts a message behind another one, or at the end where that is not there. */
  function insertBehind(earlier, message, messages) {
    var all = messages || state.history, now = all.indexOf(message);
    if (now >= 0) all.splice(now, 1);
    var at = all.indexOf(earlier);
    all.splice(at < 0 ? all.length : at + 1, 0, message);
  }

  /** Where a message stands in the page. */
  function nodeOf(message) {
    return Array.prototype.filter.call(chat.children, function (n) { return message && n.entry === message; })[0] || null;
  }
  function placeBehind(earlier, node) {
    var before = nodeOf(earlier);
    chat.insertBefore(node, before ? before.nextSibling : null);
  }

  /** Shows what a message is to the agent: something 'said' on a call, a 'task' from one, or (null) a message like any other. */
  function showCall(turn, call) {
    var bubble = turn.querySelector('.bubble'), who = turn.querySelector('.call-who');
    turn.classList.remove('call-said');
    turn.classList.remove('call-task');
    if (who) who.remove();
    if (call) turn.classList.add('call-' + call);
    if (call === 'task') bubble.insertBefore(el('span', 'call-who', t('call.task') + ' '), bubble.firstChild);
  }
  function markCall(message, call) {
    if (call) message.call = call; else delete message.call;
    var node = nodeOf(message);
    if (node) showCall(node, call);
  }

  function paintCall() {
    var button = $('call');
    if (state.calls && !button.firstChild) window.TensorSharpVoice.icon(button, 'call', t('call.start'));
    button.style.display = state.calls && !activeCall ? '' : 'none';
    document.body.classList.toggle('on-call', !!activeCall);
  }

  function startCall() {
    // (While a chat is being opened the history is still that of the one before it.)
    if (activeCall || !state.calls || conversationOpening) return;
    stopLiveSpeech();
    if (state.voice) setVoice(false);
    var mine = here;
    mine.called = true;
    /** The call's chat, if another one is open now. What is still to be done for the call is done there. */
    function away() {
      return mine.left && (conversationOpening || state.conversation !== mine.left.conversation) ? mine.left : null;
    }
    /** What was said is to be kept: by openConversation, where the call ends because another chat is opened, and what comes later here. */
    function changed() {
      var left = away();
      if (!left) { keepCall(); return; }
      mine.unkept = true;
      setTimeout(function () { if (mine.unkept) keep(mine, leftBody(left)); }, 0);
    }
    /** A message of the call in the chat that is open. */
    function own(message) {
      var known = find(message);
      if (known) return known;
      state.history.push(message);
      addTurn('user', displayText(message.content), message.attachments, { entry: message });
      return message;
    }
    activeCall = window.TensorSharpVoice.call({
      mount: $('callbar'),
      sound: state.sound,
      choices: function () {
        var body = chatBody(), choices = {}, voice = pickedVoice();
        if (voice) choices.voice = voice;
        ['skills', 'skills_discovery'].forEach(function (key) { if (key in body) choices[key] = body[key]; });
        return choices;
      },
      history: function () { return state.history; },
      caption: function (role) {
        var entry = { role: role, content: '', call: 'said' }, view = addTurn(role, '', null, { entry: entry }), words = el('div');
        // (What follows the user's words in the chat is shown once there are some.)
        if (role === 'user') view.turn.classList.add('wordless');
        view.bubble.appendChild(words);
        state.history.push(entry);
        return {
          set: function (said, whole) {
            entry.content = words.textContent = said;
            if (said) view.turn.classList.remove('wordless');
            if (whole && !said) {
              state.history = state.history.filter(function (m) { return m !== entry; });
              view.turn.remove();
            }
            if (whole) changed();
            if (stickBottom) toBottom();
          },
        };
      },
      working: function () { var left = away(); return left ? left.turn : agentTurn; },
      show: function (request, message) {
        var left = away();
        if (message) {
          if (!left) message = own(message);
          markCall(message, 'task');
        } else {
          message = { role: 'user', content: request, call: 'task' };
          (left ? left.messages : state.history).push(message);
          if (!left) addTurn('user', request, null, { entry: message });
        }
        changed();
        return message;
      },
      ask: function (message) {
        var left = away();
        if (left) askElsewhere(left, message); else ask(own(message));
      },
      told: function (turn, message) {
        var left = away();
        if (left) { // (The host has put it there itself.)
          insertBehind(turn.asked, message, left.messages);
          turn.asked = message;
          return;
        }
        var asked = find(turn.asked);
        message = own(message);
        if (asked) {
          insertBehind(asked, message);
          placeBehind(asked, nodeOf(message));
          if (agentTurn && agentTurn.asked === asked) agentTurn.asked = message;
        }
        turn.asked = message;
        keepCall();
      },
      // (The next message is a new one, not guidance for the turn that was stopped.)
      stop: function () { stop(); state.interrupted = false; },
      doing: function () { return activityLabel.textContent; },
      unheard: function (messages) {
        var left = away();
        messages.forEach(function (message) { markCall(message, null); });
        changed();
        // One answer to them all, and to what the agent was asked for behind them.
        var last = unanswered(left ? left.messages : state.history) || messages[messages.length - 1];
        if (left) { askElsewhere(left, last); return; }
        if (state.generating) retireResponse();
        ask(last);
      },
      note: function (said) { notice(said, 'error'); },
      changed: function (on, error) {
        if (!on) {
          activeCall = null;
          if (here.unkept) keepCall();
        }
        paintCall();
        paintSpeech();
        if (error) notice(t('call.ended', { error: error }), 'error');
      },
    });
    paintCall();
    paintSpeech();
  }

  /** Has the agent answer a message that stands in the chat already. */
  function ask(message) {
    state.interrupted = false;
    stream(chatBody(message), here.drafts.filter(function (d) { return d.message === message; })[0], message);
    keepCall();
  }

  /**
   * ... or in a chat that was left since, as if it were typed there. Nobody reads the answer here: the host keeps it in that
   * chat, whose saved transcript is also what the agent reads (`steer`), as this page does not know what came there meanwhile.
   */
  function askElsewhere(left, message) {
    // (Where the agent is still at work, this takes the place of that and of all that waits for its end.)
    if (left.turn) left.turn.end({ stopped: true });
    left.turn = newTurn(message, left.body.sessionId, Date.now());
    // (Once all that was said there is kept.)
    delay(0).then(function () { return keeping; }).then(function () {
      return fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(Object.assign(leftBody(left, message), { steer: true })),
      });
    }).then(function (res) {
      note('asked-elsewhere', res.status);
      if (res.body && res.body.cancel) res.body.cancel();
      // (It is open again.)
      if (!conversationOpening && state.conversation === left.conversation) resumeTurn();
    }).catch(function (e) { note('ask-elsewhere-failed', (e && e.message) || e); })
      .then(function () { followElsewhere(left); });
  }
  /** What a call has asked for may wait until the agent is free in a chat that was left: the host is asked whether it is. */
  function followElsewhere(left) {
    var turn = left.turn;
    if (!turn) return;
    delay(1000).then(function () {
      return fetchTimed('/api/agent/turns?conversation=' + encodeURIComponent(left.conversation), 10000);
    }).then(function (r) { return r.json(); }).then(function (d) {
      return !(d.turn && d.turn.running);
    }).catch(function () { return false; }).then(function (over) {
      if (left.turn !== turn) return;
      if (!over) { followElsewhere(left); return; }
      left.turn = null;
      turn.end({ left: true });
    });
  }
  function leftBody(left, last) {
    return Object.assign({}, left.body, { messages: sentMessages(left.messages, last) });
  }

  /** What is typed during a call. The voice takes words, and pictures if it sees; other files go to the agent. */
  function sayOnCall(typed, atts, msg) {
    var pictures = atts.filter(function (a) { return a.mediaType === 'image'; });
    msg.call = 'said';
    state.history.push(msg);
    here.drafts.push({ text: typed, attachments: atts, message: msg, turn: addTurn('user', typed, atts, { entry: msg }).turn });
    if (appliedShareOrder.length) here.shares = appliedShareOrder.slice();
    clearDraft(typed, atts);
    keepCall();
    activeCall.say(typed, msg, pictures.map(editImageOf), atts.length > pictures.length);
  }

  var keepTimer = 0, keeping = null;
  /** The host is to keep what was said on a call by now, whether or not the agent works: its turn has only what it was asked for. */
  function keepCall(later) {
    here.unkept = true;
    clearTimeout(keepTimer);
    keepTimer = setTimeout(function () { keep(here, chatBody()); }, later || 0);
  }
  /** One after another, so that what was said last is what stays. */
  function keep(where, body) {
    where.unkept = false;
    if (where.shares) body.shareIds = where.shares;
    var mine = keeping = (keeping || Promise.resolve()).then(function () {
      return post('/api/agent/transcript', body);
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (!d.kept || !body.shareIds) return;
      forgetAppliedShares(body.shareIds);
      where.shares = null;
    }).catch(function (e) {
      note('call-not-kept', (e && e.message) || e);
      if (networkFailure(e) && here === where) keepCall(4000);
    }).then(function () { if (keeping === mine) keeping = null; });
  }

  // ---- model state ---------------------------------------------------------
  // Video Studio (studio.js) re-reads what the loaded model can make when this fires.
  function modelChanged() {
    try { window.dispatchEvent(new Event('tensorsharp:model-changed')); } catch (e) { /* An old WebView without Event(). */ }
  }

  function paintModel(d) {
    var previousModel = state.model;
    var previousVideo = state.video;
    state.model = (d && d.loaded) || null;
    state.arch = (d && d.architecture) || null;
    // What an image model takes (the host's image block; null for any other model or an older host).
    state.image = d && d.image ? Object.assign({}, d.image) : null;
    state.backend = (d && d.loadedBackend) || null;
    // loadedMmProj is retained as a compatibility fallback for an older host.
    // visionReady is authoritative: it is true only after the loaded model has
    // accepted a projector (or carries an integrated vision tower).
    state.visionReady = !!(d && (
      typeof d.visionReady === 'boolean' ? d.visionReady : d.loadedMmProj
    ));
    // Default conservatively for an older host: if vision is unavailable, keep the
    // image in the composer instead of assuming a text-only model/tool workflow.
    state.acceptsVisionProjector = !d || typeof d.acceptsVisionProjector !== 'boolean'
      ? true : d.acceptsVisionProjector;
    // A picture's other readings and a question's buttons re-send the request to the image
    // model; with another model loaded they would send it to that one instead.
    if (state.model && !makesImages()) retireImageRedo();
    state.contextTokens = (d && d.contextTokens) || 0;
    // Older hosts did not report the artifact limit. Their active window is
    // still usable, but must not be presented as a model capability.
    state.modelContextTokens = d && typeof d.modelContextTokens === 'number'
      ? d.modelContextTokens : 0;
    state.maxTokens = (d && d.defaultMaxTokens) || 2048;
    // What a video model can be given besides its description. The host reports it
    // for a video model and null for every other one.
    state.video = d && d.video ? Object.assign({}, d.video) : null;
    state.speechOutput = d && d.speechOutput && d.speechOutput.available === true ? d.speechOutput : null;
    if (!state.speechOutput) state.speakReplies = false;
    state.spokenTurns = !!(d && d.spokenTurns);
    state.calls = d && d.calls && d.calls.available === true ? d.calls : null;
    paintSpeech();
    paintCall();
    if (previousModel !== state.model) modelChanged();
    // A foreground capability refresh must not discard an unsent clip's
    // length or image semantics. A different checkpoint starts a fresh choice,
    // and a choice the refreshed checkpoint no longer offers is dropped: the
    // length while the clip still has one, references while it still takes them.
    if (previousModel === state.model && previousVideo) {
      if (takesClipLength(state.video) && takesClipLength(previousVideo)
          && Number.isInteger(previousVideo.clipFrames)) state.video.clipFrames = previousVideo.clipFrames;
      if (choosesReferences(state.video) && previousVideo.referenceMode) state.video.referenceMode = true;
    }
    paintComposerHint();
    paintModelButton();
    paintChips();
    if (previousModel !== state.model) {
      loraModelVersion++;
      state.loras = null;
      if ($('lora-sheet').classList.contains('on')) closeSheets();
    }
    paintLoraAccess();
    if (state.model && takesLoras() && !state.loras) loadLoras(true).catch(function () { /* retry when the model details are opened */ });
  }

  function paintComposerHint() {
    if (state.generating) { text.placeholder = t('page.composer.steerHint'); return; }
    // An image model takes a description, or a photo and what to change about it.
    text.placeholder = makesVideo() ? videoPlaceholder(state.video)
      : makesImages()
        ? t('page.composer.image')
        : state.native && !state.dictation ? state.composerHint : t('page.composer.messageOrTalk');
  }

  // An image model (Qwen-Image-2.1, MiniMax-H3-Image): the host turns a message into a picture
  // rather than an answer (ImageTurns), on the same /api/chat route and turn machinery as a
  // reply. Known by the capability the host reports; an older host reports none, and only
  // Qwen-Image's architecture then.
  function makesImages() { return !!state.image || state.arch === 'qwen_image' || state.arch === 'qwen-image'; }

  // MiniMax-H3: the host films the message instead (VideoTurns), the same way. Known by
  // the capability the host reports, not by an architecture name: the two checkpoints
  // share one architecture and take different things.
  function makesVideo() { return !!state.video; }

  // A model whose work LoRA plug-ins can apply to: pictures, or clips (MiniMax-H3's Turbo
  // plug-ins). Which plug-ins, if any, the host says (WebUiRoutes.MapLoras).
  function takesLoras() { return makesImages() || makesVideo(); }

  // A clip whose length the composer chooses: timed keyframes, or a load that can
  // either start on a photo or keep it as a reference (the length menu and videoFrames).
  function takesClipLength(v) {
    return !!v && (!!v.supportsKeyframeConditioning || choosesReferences(v));
  }

  // A load that offers both uses of a photo, so the composer asks which one.
  function choosesReferences(v) {
    return !!v && !!v.supportsImageConditioning && !!v.supportsReferenceConditioning;
  }

  // MiniMax-H3 can choose between its first/last-frame and reference denoisers without
  // changing the loaded model. LTX also offers the shared selector for timed guides.
  // Continuing a clip starts the take on its last frame, so only a checkpoint that
  // takes a first frame says it can (VideoTurns refuses the clip otherwise).
  function videoPlaceholder(v) {
    if (choosesReferences(v) && v.referenceMode) return t('page.composer.videoWithIdentityReferences');
    if ((v.family === 'minimax-h3' || v.family === 'ltx-2.5') && v.supportsImageConditioning) return t('page.composer.videoWithContinuations');
    if (v.supportsImageConditioning && v.supportsReferenceConditioning) return t('page.composer.videoWithKeyframes');
    if (v.supportsKeyframeConditioning) return t('page.composer.videoWithKeyframes');
    if (v.supportsReferenceConditioning) return t('page.composer.videoWithReferences');
    if (v.supportsImageConditioning) return t('page.composer.videoFromPhoto');
    return t('page.composer.video');
  }

  // Three states, not two. The app now loads the model the user last used by itself,
  // and reading four gigabytes off flash takes seconds -- during which "No model yet"
  // is not merely unhelpful, it is wrong, and it sends the user to a Models list to
  // choose the model they have already chosen and which is at that moment loading.
  function paintModelButton() {
    if (state.model) {
      modelBtn.className = '';
      modelBtn.textContent = pretty(state.model);
      var details = [];
      if (state.backend === 'ggml_metal') details.push('GPU');
      else if (state.backend === 'ggml_cpu') details.push('CPU');
      if (state.modelContextTokens > 0) {
        if (state.contextTokens > 0 && state.contextTokens !== state.modelContextTokens) {
          details.push(t('page.model.contextOfModel', { tokens: shortTokens(state.modelContextTokens) }));
          details.push(t('page.model.contextActive', { tokens: shortTokens(state.contextTokens) }));
        } else {
          details.push(t('page.model.contextWindow', { tokens: shortTokens(state.modelContextTokens) }));
        }
      } else if (state.contextTokens > 0) {
        details.push(t('page.model.contextActiveWindow', { tokens: shortTokens(state.contextTokens) }));
      }
      if (details.length) modelBtn.appendChild(el('span', 'sub', '  ' + details.join(' · ')));
    } else if (loadingModel()) {
      modelBtn.className = 'empty';
      modelBtn.textContent = state.modelInfo.name
        ? t('page.model.loading', { model: state.modelInfo.name })
        : t('page.model.loadingUnnamed');
    } else {
      modelBtn.className = 'empty';
      modelBtn.textContent = t('page.model.none');
    }
    send.disabled = state.visionChecking || shareDiscarding || (!state.model && !state.generating);
  }
  function loadingModel() {
    return !!(state.modelInfo && state.modelInfo.loading);
  }
  function pretty(file) {
    return String(file).replace(/\.gguf$/i, '').replace(/-(it|instruct)\b/i, '').replace(/[-_]/g, ' ');
  }
  function shortTokens(tokens) {
    if (tokens >= 1048576 && tokens % 1048576 === 0) return (tokens / 1048576) + 'M';
    return tokens >= 1024 && tokens % 1024 === 0 ? (tokens / 1024) + 'K' : String(tokens);
  }

  function refreshModel() {
    return fetchTimed('/api/models', 10000).then(function (r) { return r.json(); }).then(function (d) {
      paintModel(d);
      return d;
    }).catch(function (e) {
      note('refresh-model-failed', (e && e.message) || e);
      return null;
    });
  }

  // Loading may finish after the user returns from Models. The old model can still
  // be reported while its replacement loads, so follow the host's load status and
  // read capabilities after it, including on the last poll.
  function watchModelLoad() {
    if (state.modelWatch) return;
    var deadline = Date.now() + 5 * 60 * 1000;
    var refreshing = false;
    function stopWatching() {
      clearInterval(state.modelWatch);
      state.modelWatch = 0;
    }
    state.modelWatch = setInterval(function () {
      if (Date.now() > deadline) { stopWatching(); return; }
      if (refreshing) return;
      refreshing = true;
      refreshEngine().then(refreshModel).then(function (model) {
        if (model && !loadingModel()) stopWatching();
      }).finally(function () { refreshing = false; });
    }, 1500);
  }

  // ---- sessions and conversations -----------------------------------------
  function newSession(conversationId) {
    // Written as one literal rather than assembled, so the route this binds a
    // conversation with is greppable -- a test pins exactly this string, because a
    // session opened without a conversation silently loses the transcript.
    var url = conversationId
      ? '/api/sessions?conversation=' + encodeURIComponent(conversationId)
      : '/api/sessions?conversation=new';
    return post(url).then(function (r) { return r.json(); }).then(function (s) {
      state.session = s.sessionId || null;
      state.conversation = s.conversation || s.conversationId || conversationId || null;
      return s;
    });
  }

  function emptyState(line) {
    var e = el('div', null, '');
    e.id = 'empty';
    e.innerHTML = '<h1>TensorAgent</h1><p>' + esc(line) + '</p>';
    var b = el('button', 'cta', state.model || loadingModel() ? t('page.empty.manageModels') : t('page.empty.chooseModel'));
    b.type = 'button';
    b.addEventListener('click', function () { post('/api/agent/events', { type: 'open-models' }); });
    e.appendChild(b);
    chat.appendChild(e);
  }

  /**
   * Put a saved transcript back on the screen, and back into the history.
   *
   * Both halves matter and only the first one is visible. The message is pushed into
   * `state.history` WHOLE — its image paths, its audio, the names of the documents
   * whose text is inlined in it — because that array is what the next request is
   * built from and what the host saves over the top of the stored copy. Keeping only
   * the role and the text, which is what this did, meant a resumed chat lost every
   * attachment twice: the model could no longer see the photo being discussed, and
   * the next turn wrote a transcript with the photo missing from it.
   */
  function renderMessages(messages) {
    var list = messages || [];
    list.forEach(function (m, i) {
      state.history.push(m);
      // The message itself goes with it, so a picture shows what it was made from; only the
      // last turn can still be answered another way.
      addTurn(m.role, displayText(m.content), m.attachments,
        { artifacts: m.artifacts, imageUrl: m.imageUrl, videoUrl: m.videoUrl, audioUrl: m.audioUrl, stats: m.stats,
          entry: m, latest: i === list.length - 1 });
    });
  }

  /**
   * Show a saved chat, or start a new one, WITHOUT reloading the page.
   *
   * Reloading is what this used to do, and it cost more than it bought: the WebView
   * starts over, every fetch in flight is cut, and on a phone that includes the answer
   * the model is in the middle of writing. Rebuilding the three things a chat actually
   * consists of -- the transcript, the engine session, and whatever generation is still
   * running for it -- is both faster and the only version that can hand the user back a
   * turn that carried on while they were somewhere else.
   */
  function openConversation(conversationId, options) {
    var was = here;
    conversationOpening = true;
    was.left = { conversation: state.conversation, messages: state.history, body: chatBody(), turn: agentTurn };
    agentTurn = null;
    if (was.called) followElsewhere(was.left);
    here = { drafts: [] };
    if (activeCall) activeCall.hangUp();
    clearTimeout(keepTimer);
    if (was.unkept) keep(was, leftBody(was.left));
    // Another chat, or a new one, starts at its newest line and follows it.
    stickBottom = true;
    paintJump();
    detach();
    state.interrupted = false;
    // A durable shared draft follows the composer between chats (its text already
    // does), so its marker can never outlive the image/file chip it represents and
    // acknowledge missing content on an unrelated send. Preserve the entire draft in
    // that case; retain the established clear-on-switch behaviour for ordinary picks.
    // A chat being RE-OPENED under the user -- to pick up a transcript the host finished
    // while this page could not read it -- keeps whatever they had attached meanwhile.
    if (!appliedShareOrder.length && !(options && options.keepDraft)) state.attachments = [];
    paintChips();
    // The transcript on screen is NOT cleared here. It used to be, and then a session
    // request that failed at the transport -- the very failure this page now recovers
    // from -- left the user with an empty chat and an error line where their
    // conversation had been. What is on screen is the last thing known to be true;
    // it is replaced when there is something to replace it with.
    function open() { return newSession(conversationId); }
    // (What is still being kept may be of the same chat, and a chat in which nothing is kept is what the host opens as a new one.)
    return (keeping ? Promise.race([keeping, delay(3000)]).then(open) : open()).then(function (s) {
      var msgs = (s && s.messages) || [];
      state.history = [];
      chat.innerHTML = '';
      // Assigned in every case, never only when there is something to assign. A saved
      // chat with no skills means no skills; leaving the previous chat's selection in
      // place ran this one with a skill nobody chose for it, and then wrote that skill
      // into its saved record.
      var fresh = !msgs.length;
      state.think = !fresh && typeof s.think === 'boolean' ? s.think : thinkDefault();
      // A saved chat keeps its own level ('' when it ran at the model's default, as every
      // chat saved before the setting existed did); a new one starts from Settings.
      state.effort = !fresh ? (typeof s.reasoningEffort === 'string' ? s.reasoningEffort : '') : effortDefault();
      // A chat saved while skills were on remembers which ones. Re-selecting them
      // after the feature was turned off would be the saved chat overruling the
      // setting, which is the wrong way round.
      state.skills = !skillsOn() ? []
        : (!fresh && Array.isArray(s.skills) ? s.skills.slice() : defaultSkills());
      state.skillSelectionExplicit = !skillsOn() || state.skills.length > 0
        || (!fresh && s.skillsExplicit === true);
      state.knowledgeCollections = Array.isArray(s.knowledgeCollections) ? s.knowledgeCollections.slice() : [];
      paintKnowledgeCollections();
      paintKnowledgeChips();
      paintSkillChips();
      if (!fresh) {
        renderMessages(msgs);
        toBottom();
      } else {
        emptyState(state.model || loadingModel()
          ? t('page.empty.newChat')
          : t('page.empty.intro'));
      }
      // The answer a previous page left running here. Attached to, not restarted:
      // the tokens it produced while nobody was reading arrive first, then the rest
      // as they come.
      if (s && s.activeTurn) {
        if (s.activeTurn.running) attachTurn(s.activeTurn, msgs[s.unanswered]);
        // The host publishes a finished turn after recording its answer. Its
        // transcript is already on screen; a later native resume/pageshow must
        // not append the retained stream as another answer. A question-only
        // snapshot still needs replay if completion raced with session binding.
        else if (s.unanswered === null) rememberTurn(s.activeTurn.id);
      }
      return s;
    }).catch(function (e) {
      // The transcript is no longer cleared before this succeeds, so the chat still
      // shows whatever it had: say what went wrong instead of replacing it. Only a
      // chat with nothing in it gets the empty state.
      var why = t('page.chat.openFailed', { error: (e && e.message) || e });
      if (chat.querySelectorAll('.turn').length) notice(why, 'error');
      else emptyState(why);
      return null;
    }).then(function (result) {
      conversationOpening = false;
      if (shareDrainAgain && shareIntakeReady && !state.generating && !shareDiscarding)
        setTimeout(takePendingShare, 0);
      return result;
    });
  }

  /**
   * Open whichever chat this page coming up should be showing.
   *
   * Launching the app gets a clean one. Resuming the last conversation is right for a
   * page that is merely coming back -- WebKit kills the content process of a WebView
   * whose view left the window, and that reload lands in an app that never stopped,
   * sometimes with a turn still generating for the chat the user was reading -- and
   * wrong for the app being opened, where the previous chat is one tap away in the
   * menu and an empty composer is what was asked for. The page cannot tell those two
   * apart from inside, so it asks the host, which is the app and therefore knows.
   */
  function openAtLaunch() {
    return loadConversations().then(function (list) {
      return fetch('/api/agent/launch')
        .then(function (r) { return r.json(); })
        .catch(function () { return null; })
        .then(function (d) {
          // Unreachable or unreadable means start clean. Of the two ways to be wrong,
          // an unexpected blank chat is the one the user can fix with one tap; an
          // unexpected old chat is the thing they asked us to stop doing.
          var cold = !d || d.cold !== false;
          if (cold) return openConversation(null);
          // Coming back: to the chat the host says the page was in, NOT to the newest
          // saved one. They are usually different and the difference is the whole bug
          // -- the empty chat a launch opens is never in the list, since a chat with no
          // messages is not listed, so falling back to list[0] would hand the user
          // yesterday's conversation the first time the content process was reclaimed.
          // The id can name a chat deleted since; the host answers that with a fresh
          // one rather than an error.
          return openConversation(d.conversation || (list.length ? list[0].id : null));
        });
    });
  }

  // ---- content shared from another app -----------------------------------
  //
  // A share stays on the host until an accepted send (or explicit discard) acknowledges it. That separation is
  // deliberate: a cold launch has no page to push into yet, and WebKit can replace a
  // hidden content process at any time. Pulling only after the launch conversation is
  // open keeps openConversation() from racing the draft; retaining it after the
  // composer changes keeps a failed page load or content-process reclaim from eating it.
  var shareIntakeReady = false;
  var shareDrain = null;
  var shareDrainAgain = false;
  var appliedShareIds = Object.create(null);
  var appliedShareOrder = [];
  var appliedShareParts = Object.create(null);
  var shareDiscarding = false;
  var conversationOpening = false;

  /** Join at the boundary without trimming or otherwise rewriting either message. */
  function mergeSharedText(current, incoming) {
    current = current == null ? '' : String(current);
    incoming = incoming == null ? '' : String(incoming);
    if (!incoming) return current;
    if (!current) return incoming;

    // Preserve intentional line breaks. Horizontal whitespace at the join is merely a
    // separator, though, so collapse it to one space rather than producing glued words
    // or an expanding run every time another item is shared.
    var left = current.replace(/[\t ]+$/, '');
    var right = incoming.replace(/^[\t ]+/, '');
    if (/[\r\n]$/.test(left) || /^[\r\n]/.test(right)) return left + right;
    return left + ' ' + right;
  }

  function validSharedAttachment(a) {
    return !!a && typeof a === 'object' && a.ok === true
      && typeof a.file === 'string' && a.file.length > 0;
  }

  function rememberAppliedShare(id, parts) {
    if (appliedShareIds[id]) return;
    appliedShareIds[id] = true;
    appliedShareParts[id] = parts || {};
    appliedShareOrder.push(id);
    // This only bridges an acknowledgement retry in the CURRENT page. It must not be
    // sessionStorage: after a WebView reload the old DOM draft is gone, so the host's
    // still-pending item has to be applied again rather than acknowledged unseen.
    while (appliedShareOrder.length > 16)
    {
      var forgotten = appliedShareOrder.shift();
      delete appliedShareIds[forgotten];
      delete appliedShareParts[forgotten];
    }
  }

  function forgetAppliedShares(ids) {
    if (!Array.isArray(ids) || !ids.length) return;
    ids.forEach(function (id) {
      delete appliedShareIds[id];
      delete appliedShareParts[id];
    });
    appliedShareOrder = appliedShareOrder.filter(function (id) {
      return appliedShareIds[id] === true;
    });
    paintChips();
  }

  function removeTrackedSharedText(current, parts) {
    var before = parts && typeof parts.beforeText === 'string' ? parts.beforeText : '';
    var after = parts && typeof parts.afterText === 'string' ? parts.afterText : '';
    if (!after) return current;
    if (current === after) return before;
    // Text typed after (or before) the untouched share is user-owned and survives.
    // If the shared passage itself was edited, it is now user-owned too; do not guess
    // which characters to delete merely because the durable backing is discarded.
    if (current.indexOf(after) === 0) return before + current.slice(after.length);
    if (current.lastIndexOf(after) === current.length - after.length)
      return current.slice(0, current.length - after.length) + before;
    return current;
  }

  function discardAppliedShare(id, button) {
    if (!appliedShareIds[id] || shareDiscarding) return;
    if (state.visionChecking || state.generating) {
      notice(t('page.share.alreadySending'));
      return;
    }
    shareDiscarding = true;
    send.disabled = true;
    paintChips();
    post('/api/agent/share/discard', { id: id })
      .then(function (r) { return r.json(); })
      .then(function (body) {
        if (!body || body.ok !== true) throw new Error(t('page.share.retained'));
        var parts = appliedShareParts[id] || {};
        var sharedAttachments = Array.isArray(parts.attachments) ? parts.attachments : [];
        var previousSource = imageSource(state.attachments);
        state.attachments = state.attachments.filter(function (current) {
          return !sharedAttachments.some(function (shared) {
            return current === shared || (current && shared && current.file === shared.file);
          });
        });
        if (previousSource && state.attachments.indexOf(previousSource) < 0) deactivateImageSelections();
        text.value = removeTrackedSharedText(text.value, parts);
        forgetAppliedShares([id]);
        autoGrow();
        notice(t('page.share.removed'));
      })
      .catch(function (e) {
        notice(t('page.share.removeFailed', { error: (e && e.message) || e }), 'error');
      })
      .then(function () {
        shareDiscarding = false;
        send.disabled = state.visionChecking || (!state.model && !state.generating);
        paintChips();
        if (shareDrainAgain && !state.generating && !conversationOpening)
          setTimeout(takePendingShare, 0);
      });
  }

  /** Apply all parts of one host-prepared share as one composer update. */
  function applyPendingShare(share, mayOpenNewChat) {
    if (!share || typeof share !== 'object')
      return Promise.reject(new Error(t('page.share.empty')));
    var id = typeof share.id === 'string' ? share.id : '';
    if (!id) return Promise.reject(new Error(t('page.share.noId')));
    if (appliedShareOrder.length && !appliedShareIds[id])
      return Promise.reject(new Error(t('page.share.oneAtATime')));

    var incomingText = typeof share.text === 'string' ? share.text : '';
    var attachments = Array.isArray(share.attachments) ? share.attachments : [];
    var valid = [], problems = [];
    attachments.forEach(function (a) {
      if (validSharedAttachment(a)) valid.push(a);
      else problems.push((a && a.error) || t('page.share.fileNotAttached'));
    });
    var notices = Array.isArray(share.notices) ? share.notices.filter(function (n) {
      return typeof n === 'string' && n.length > 0;
    }) : [];

    var heldAttachments = state.attachments.slice();
    // One claimed envelope is one share action and always owns a fresh conversation.
    // Ignore the version-1 newChat flag: honoring false here allowed independently
    // shared items from older builds to accumulate in one conversation.
    var ready = mayOpenNewChat !== false
      ? openConversation(null).then(function (opened) {
          // openConversation reports its own useful error and resolves null. Turn that
          // into a rejection here so the share remains unacknowledged and retryable.
          if (!opened) {
            state.attachments = heldAttachments;
            paintChips();
            throw new Error(t('page.share.noNewChat'));
          }
          // An unsent attachment is part of the draft just as much as text is. Starting
          // the share's new chat must not silently discard it.
          state.attachments = heldAttachments;
        })
      : Promise.resolve();

    return ready.then(function () {
      var beforeText = text.value;
      text.value = mergeSharedText(text.value, incomingText);
      Array.prototype.push.apply(state.attachments, valid);
      rememberAppliedShare(id, {
        beforeText: beforeText,
        afterText: text.value,
        text: incomingText,
        attachments: valid.slice(),
        title: typeof share.title === 'string' ? share.title : '',
      });
      paintChips();
      notices.forEach(function (message) { notice(message); });
      problems.forEach(function (message) { notice(message, 'error'); });
      autoGrow();
      if (!state.voice) text.focus();

      // From here on the composer update succeeded. Sharing deliberately never sends
      // a model turn: a crash between send acceptance and durable ACK cannot be made
      // exactly-once, while a reviewable draft can always be reapplied safely.
      return id;
    });
  }

  function claimOneShare(mayOpenNewChat) {
    return post('/api/agent/share/claim', {})
      .then(function (r) { return r.json(); })
      .then(function (body) {
        var share = body && Object.prototype.hasOwnProperty.call(body, 'share')
          ? body.share : null;
        if (!share) return false;
        var id = typeof share.id === 'string' ? share.id : '';
        if (!id) throw new Error(t('page.share.noId'));

        // The host keeps returning the head until an accepted chat request consumes
        // it. Repeated visibility/pageshow nudges in this same page must therefore be
        // no-ops, while a fresh page (whose composer was lost) applies it again.
        var applied = appliedShareIds[id]
          ? Promise.resolve(id)
          : applyPendingShare(share, mayOpenNewChat);
        return applied.then(function () { return true; });
      });
  }

  /** Pull pending shares once, coalescing startup, visibility and native nudges. */
  function takePendingShare() {
    // pageshow and a native launch callback can both arrive while openAtLaunch is
    // still choosing a conversation. Remember the nudge; never let it race that open.
    if (!shareIntakeReady) {
      shareDrainAgain = true;
      return Promise.resolve();
    }
    // A second default-new-chat share arriving while the first answer streams must
    // wait. Applying it now would call openConversation(), detach this stream and pull
    // the user away from the answer they just requested.
    if (state.generating || conversationOpening || shareDiscarding) {
      shareDrainAgain = true;
      return Promise.resolve();
    }
    if (shareDrain) {
      shareDrainAgain = true;
      return shareDrain;
    }
    shareDrainAgain = false;
    // One at a time. The durable head stays leased until the user sends it, so claiming
    // again here would only rediscover the same draft; the next share is nudged in when
    // the accepted request releases this one.
    shareDrain = claimOneShare(true)
      .catch(function (e) {
        note('share-claim-failed', (e && e.message) || e);
        notice(t('page.share.openFailed', { error: (e && e.message) || e }), 'error');
      })
      .then(function (result) {
        shareDrain = null;
        if (shareDrainAgain) {
          shareDrainAgain = false;
          return takePendingShare();
        }
        return result;
      });
    return shareDrain;
  }

  function loadConversations() {
    return fetch('/api/agent/conversations').then(function (r) { return r.json(); }).then(function (d) {
      state.conversations = (d && d.conversations) || [];
      return state.conversations;
    }).catch(function () { return state.conversations; });
  }

  // ---- sending -------------------------------------------------------------
  function setGenerating(on) {
    state.generating = !!on;
    if (!on) answered({ stopped: true });
    // A turn that ended with nothing left to say (no speech, a refusal, a stop) gives the
    // audio back now; one whose reply is still sounding does when the reply has drained.
    if (!on) releaseSpeech('turn-ended');
    busy.className = on ? 'on' : '';
    paintSend();
    send.disabled = state.visionChecking || shareDiscarding || (!on && !state.model);
    paintChips();
    if (!on && shareDrainAgain && shareIntakeReady && !conversationOpening && !shareDiscarding)
      setTimeout(takePendingShare, 0);
  }

  function paintSend() {
    var stopping = state.generating && !text.value.trim() && !state.attachments.length;
    send.textContent = stopping ? '■' : '➤';
    send.className = 'round ' + (stopping ? 'stop' : 'send');
    send.title = stopping ? t('page.composer.stop')
      : state.generating ? t('page.composer.steer') : t('markup.composer.send');
    send.setAttribute('aria-label', send.title);
    if (state.generating) text.placeholder = t('page.composer.steerHint');
    else paintComposerHint();
  }

  function sendMessage() {
    if (state.generating && !text.value.trim() && !state.attachments.length) {
      note('send-is-stop', state.turn); stop(); return;
    }
    // Inside the tap: the only moment a WebView lets a spoken reply start playing.
    primeSpeech(true);
    if (speaksReplies()) speechLogStart();
    // Whoever sends wants to see the reply: follow the newest line again.
    stickBottom = true;
    paintJump();
    if (pendingUploadCount) {
      notice(t('page.send.waitForUploads'));
      return;
    }
    if (state.maskEditing) { notice(t('page.send.finishSelection')); return; }
    if (takesLoras() && loraChoice !== null) {
      notice(t('page.send.waitForLoras')); return;
    }
    var source = imageSource(state.attachments);
    if (!makesImages() && hasActiveImageSelection(source)) {
      noticeWithAction(
        t('page.send.selectionNeedsQwen'),
        t('page.action.openModels'), function () { openRoute('models'); return true; });
      return;
    }
    if (state.visionChecking) { note('send-refused', 'vision check in flight'); return; }
    if (shareDiscarding) {
      note('send-refused', 'share discard in flight');
      notice(t('page.send.waitForShareRemoval'));
      return;
    }
    var typed = text.value.trim();
    // A video is filmed from its description. Photos, clips and sounds are only what it
    // starts from or features, and sent alone their file names would be the script.
    if (makesVideo() && !typed) {
      note('send-refused', 'video without a description');
      notice(t('page.send.describeVideo'));
      return;
    }
    if (!typed && !state.attachments.length) { note('send-refused', 'nothing to send'); return; }
    // A photo with no words would send its file name as the edit instruction.
    if (makesImages() && !typed) {
      note('send-refused', 'image edit without an instruction');
      notice(t('page.send.describeEdit'));
      return;
    }
    if (!state.model) {
      note('send-refused', loadingModel() ? 'model loading' : 'no model');
      // Two different answers, because they ask for two different things. A model
      // that is loading needs a few seconds; no model at all needs a download.
      if (loadingModel()) notice(state.modelInfo.name
        ? t('page.send.modelLoading', { model: state.modelInfo.name })
        : t('page.send.modelLoadingUnnamed'));
      else openSheet('model-sheet');
      return;
    }

    var atts = state.attachments.slice();
    var msg = messageFor(typed, atts);
    var nextHistory = state.history.concat([msg]);

    // Capability can change while this long-lived WKWebView is hidden on the Models
    // page. Re-read it immediately before every image-bearing request, while the
    // composer is still intact. The server repeats this check authoritatively.
    // Not for an image or video model: a photo is what it edits or films from, not
    // something it has to see. The host refuses an edit itself when the vision file is
    // missing, and checks what a video was given against what its checkpoint takes.
    if (!makesImages() && !makesVideo() && nextHistory.some(function (m) { return m && m.imagePaths && m.imagePaths.length; })) {
      state.visionChecking = true;
      send.disabled = true;
      // Disable the shared marker in the same event turn as Send. The model-capability
      // refresh below is asynchronous and must not race a discard of its captured draft.
      paintChips();
      var conversation = state.conversation;
      refreshModel().then(function (modelState) {
        state.visionChecking = false;
        paintModelButton();
        paintChips();
        if (state.conversation !== conversation) return;
        // A refresh that could not reach the host says nothing about the model. The
        // host checks every request itself, so the last known answer stands rather
        // than sending the user to choose a model that is still loaded.
        var unreachable = modelState === null && !!state.model;
        if (!unreachable && (!modelState || !state.model)) {
          noticeWithAction(
            t('page.send.modelGone'),
            t('page.action.openModels'),
            function () { openRoute('models'); return true; });
          return;
        }
        var hostFileSkillCanDecide = !state.acceptsVisionProjector
          && skillsOn() && state.skills.length > 0;
        if (!state.visionReady && !hostFileSkillCanDecide) {
          var message = state.acceptsVisionProjector
            ? t('page.send.visionFileMissing')
            : t('page.send.noVision');
          noticeWithAction(
            message,
            t('page.action.openModels'),
            function () { openRoute('models'); return true; });
          return;
        }
        commitMessage(typed, atts, msg);
      });
      return;
    }

    commitMessage(typed, atts, msg);
  }

  function commitMessage(typed, atts, msg) {
    if (activeCall) { sayOnCall(typed, atts, msg); return; }
    var steering = state.generating || state.interrupted;
    if (state.generating) retireResponse();
    state.interrupted = false;
    // The turn above is no longer the newest, so it can no longer be answered another way.
    retireImageRedo();
    var userView = addTurn('user', typed, atts, { entry: msg });
    clearDraft(typed, atts);

    state.history.push(msg);

    var body = chatBody();
    if (steering) body.steer = true;

    // The host acknowledges these only after every request preflight passed and the
    // user turn was written to the durable conversation store. Until that point the
    // App Group envelope remains the crash-safe backing for this volatile composer.
    if (appliedShareOrder.length) body.shareIds = appliedShareOrder.slice();

    stream(body, {
      text: typed, attachments: atts, message: msg, turn: userView.turn,
      // So a recovery can tell the host's acknowledgement of this draft apart from a
      // request that never arrived: see resumeTurn.
      shareIds: body.shareIds,
    });
  }

  // A capability refresh is asynchronous. Preserve anything newly typed or
  // attached during that short check instead of clearing it with the sent draft.
  function clearDraft(typed, atts) {
    if (text.value.trim() === typed) text.value = '';
    autoGrow();
    state.attachments = state.attachments.filter(function (a) {
      return atts.indexOf(a) < 0;
    });
    paintChips();
  }

  /** What a turn came to goes behind the message it answers: on a call more has been said since. */
  function keepAnswer(view, entry) {
    insertBehind(agentTurn && agentTurn.asked, entry);
    view.entry = view.turn.entry = entry;
  }

  // Keep the visible fragment while a replacement is accepted. The host returns
  // its complete saved prefix, including any tokens this reader had not received.
  function retireResponse() {
    var view = state.liveView;
    if (view && view.partialEntry) {
      keepAnswer(view, view.partialEntry);
      if (view.partialEntry.content) addCopy(view.turn, function () { return view.partialEntry.content; });
    }
    answered({ stopped: true });
    var old = state.abort;
    state.abort = null;
    state.readerVersion++;
    state.resuming = false;
    state.resumingSince = 0;
    state.turn = null;
    state.liveView = null;
    cancelScheduledResume();
    stopWatchdog();
    recovery.sentDraft = null;
    recovery.attempts = 0;
    if (old) { try { old.abort(); } catch (e) {} }
  }

  /** What the agent is sent of a chat: all of it, or what stands in it up to a message; a caption that has no words yet says nothing. */
  function sentMessages(messages, last) {
    return messages.slice(0, messages.indexOf(last) + 1 || messages.length)
      .filter(function (m) { return m.call !== 'said' || m.content || m.attachments; });
  }

  /** The /api/chat body for the history as it stands, or up to a message of it, with this chat's settings. */
  function chatBody(last) {
    var body = {
      // The history AS IT IS, not a copy of it with the attachments removed. The
      // whole array used to be flattened to {role, content} on its way out, which
      // dropped every image path from every previous turn -- so the model could
      // answer a follow-up question about a photo it had been shown, and could not
      // see it any more.
      messages: sentMessages(state.history, last),
      maxTokens: state.maxTokens,
      think: !!state.think,
      knowledgeCollections: state.knowledgeCollections.slice(),
    };
    if (state.think && state.effort) body.reasoning_effort = state.effort;
    if (state.session) body.sessionId = state.session;
    if (speaksReplies()) body.speech = speechField();
    if (!skillsOn()) body.skills_discovery = false;
    else if (state.skills.length) body.skills = state.skills;
    else if (state.skillSelectionExplicit) {
      body.skills = [];
      body.skills_discovery = false;
    }
    return body;
  }

  /**
   * One user message, in the shape /api/chat reads and the transcript stores.
   *
   * The five path lists are not interchangeable and the server treats each
   * differently: `imagePaths` is what the vision encoder sees (a video's frames go in
   * here too), `stillImagePaths` is the pictures the user actually attached,
   * `videoFilePaths` and `audioPaths` are the media themselves, and `textFilePaths`
   * names text documents whether their prose is inline or their table is file-backed.
   * `attachments` is the sixth and it is the one the user sees: what the chips said,
   * so a reopened chat says it again -- and, on the host side, which files to stage
   * into the working directory of anything the model runs.
   */
  function messageFor(typed, atts) {
    // (Their file's name would be words of the user's.)
    var said = state.spokenTurns && atts.length && atts.every(function (a) { return a.mediaType === 'audio'; });
    var msg = { role: 'user', content: typed || (said ? '' : describe(atts)) };
    var imagePaths = [], stillImagePaths = [], videoFilePaths = [], audioPaths = [];
    var textFilePaths = [], textFileNames = [], textParts = [];
    var isVideo = false;

    atts.forEach(function (a) {
      var kind = a.mediaType || 'text';
      if (kind === 'image') {
        imagePaths.push(a.file);
        stillImagePaths.push(a.file);
        if (stillImagePaths.length === 1 && hasActiveImageSelection(a)) {
          msg.maskPath = a.maskPath; msg.maskMode = a.maskMode || 'grayscale';
          msg.maskFeather = a.maskFeather || 0; msg.maskCrop = !!a.maskCrop;
          if (a.maskInvert) msg.maskInvert = true;
          if (typeof a.maskCropPadding === 'number') msg.maskCropPadding = a.maskCropPadding;
          setSelectionTransparency(msg, a);
        }
      } else if (kind === 'video') {
        isVideo = true;
        if (a.file) videoFilePaths.push(a.file);
        (a.frames || []).forEach(function (f) { imagePaths.push(f); });
      } else if (kind === 'audio') {
        audioPaths.push(a.file);
      } else if (kind === 'text' && a.fileBacked === true) {
        // CSV rows stay in the uploaded file. Keep the structured path and display
        // name so the server can stage the complete table for its file/code tools;
        // deliberately do not manufacture an inline [File: ...] envelope.
        if (a.file) { textFilePaths.push(a.file); textFileNames.push(a.fileName || a.file); }
      } else if (a.textContent) {
        // Text and born-digital PDFs alike: the content goes in front of the
        // question, and the file is named so a program can open the whole of it.
        textParts.push('[File: ' + (a.fileName || a.file) + ']\n' + a.textContent + '\n[End of file]');
        if (a.file) { textFilePaths.push(a.file); textFileNames.push(a.fileName || a.file); }
      } else if (kind === 'pdf' && a.frames && a.frames.length) {
        // A scanned PDF has no text layer; its pages are pictures for a vision model.
        if (a.file) { textFilePaths.push(a.file); textFileNames.push(a.fileName || a.file); }
        a.frames.forEach(function (f) { imagePaths.push(f); });
      } else if (a.file) {
        textFilePaths.push(a.file); textFileNames.push(a.fileName || a.file);
      }
    });

    if (textParts.length) msg.content = textParts.join('\n\n') + '\n\n' + msg.content;
    if (imagePaths.length) msg.imagePaths = imagePaths;
    if (stillImagePaths.length) msg.stillImagePaths = stillImagePaths;
    if (takesClipLength(state.video) && state.video.clipFrames) msg.videoFrames = state.video.clipFrames;
    if (stillImagePaths.length && state.video && state.video.supportsImageConditioning
        && state.video.supportsReferenceConditioning && state.video.referenceMode) {
      msg.videoMode = 'ref';
    } else if (state.video && state.video.supportsKeyframeConditioning) {
      var conditions = videoImageConditions(atts, state.video.clipFrames || state.video.defaultPreviewFrames || 17);
      if (conditions) msg.imageConditions = conditions;
    }
    if (videoFilePaths.length) msg.videoFilePaths = videoFilePaths;
    if (audioPaths.length) msg.audioPaths = audioPaths;
    if (textFilePaths.length) msg.textFilePaths = textFilePaths;
    if (textFileNames.length) msg.textFileNames = textFileNames;
    if (isVideo) msg.isVideo = true;
    if (atts.length) {
      var source = imageSource(atts);
      msg.attachments = atts.map(function (a) {
        var chip = chipOf(a);
        // Other photos keep their selections in the draft, but only the source's
        // selection belongs to this edit and its saved conversation.
        if (a !== source || !hasActiveImageSelection(a)) clearImageSelection(chip);
        return chip;
      });
    }
    return msg;
  }
  function describe(atts) {
    return atts.map(function (a) { return (a.fileName || a.file); }).join(', ');
  }

  /**
   * Stop the model, which is a different act from stopping this page reading it.
   *
   * The turn belongs to the app now, so aborting the fetch would only leave it
   * generating for nobody. The Stop button has to say so out loud.
   */
  function stop() {
    var turn = state.turn;
    stopLiveSpeech();
    retireResponse();
    state.interrupted = true;
    if (turn) {
      post('/api/agent/turns/' + encodeURIComponent(turn) + '/stop')
        .catch(function (e) { notice(t('page.send.stopFailed', { error: (e && e.message) || e }), 'error'); });
      detach();
      return;
    }
    // The id has not arrived yet. It rides on the stream's headers, and those are held
    // back until the first frame so that a refusal can still be a status code -- which
    // means that for the whole of a prefill, which is the minute a user is most likely
    // to change their mind in, this page does not know what to stop. Ask the host what
    // this conversation is generating.
    var conversation = state.conversation;
    detach();
    var version = state.readerVersion;
    if (!conversation) return;
    fetch('/api/agent/turns?conversation=' + encodeURIComponent(conversation))
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (state.conversation !== conversation || state.readerVersion !== version) return;
        if (d && d.turn && d.turn.running) post('/api/agent/turns/' + encodeURIComponent(d.turn.id) + '/stop');
      })
      .catch(function () {});
  }

  /** Stop READING. The turn carries on; this is what leaving a chat does. */
  function detach() {
    state.readerVersion++;
    state.resuming = false;
    state.resumingSince = 0;
    if (state.abort) { try { state.abort.abort(); } catch (e) {} }
    state.abort = null;
    state.turn = null;
    state.liveView = null;
    // And the recovery with it. A timer left armed here fires minutes later against a
    // chat the user has left -- withdrawing a message the host DID take back into a
    // different composer, or attaching another conversation's turn.
    cancelScheduledResume();
    stopWatchdog();
    recovery.sentDraft = null;
    recovery.attempts = 0;
    progressDone();
    setGenerating(false);
  }

  /**
   * Pick the generation back up, if this page has lost hold of one.
   *
   * Called whenever the page becomes visible again, because that is exactly when it
   * may have missed something: WebKit suspends a WKWebView's content process the
   * moment its view leaves the window -- which is what opening any other screen in
   * this app does -- and a suspended process is not reading a stream. The turn itself
   * never stopped; it belongs to the host. This is how the page finds out what was
   * said while nobody was listening.
   *
   * A finished turn is attached to as well as a running one, and deliberately: an
   * answer that completed while the user was on another screen is replayed in full
   * rather than left as the half sentence they walked away from.
   */
  // ---- getting the answer back after the page could not read it -------------
  //
  // Four things end a page's view of a running turn without the turn ending: the
  // content process is suspended (any other screen, any other app), the app's sockets
  // are reclaimed while it is suspended, the host's listener is rebuilt, and a network
  // process that WebKit replaced underneath the page. None of them tell the page
  // anything it can act on at the time -- the stream simply rejects, ends early, or
  // says nothing ever again -- and the old rule, "a stream object exists, so nothing
  // needs doing", turned each of them into an answer that stayed half-written with a
  // Stop button that stopped nothing. So a stream is trusted only while it is
  // DELIVERING: the host writes a keep-alive every 5 s, which means an attached stream
  // that has said nothing for longer than that is presumed dead and replaced, and a
  // lookup that fails is retried with backoff rather than once.

  var RESUME_DELAYS = [800, 2000, 5000, 10000, 20000];
  // Every turn id this page has attached to or finished. The host's "what is this
  // conversation generating" answer is its LAST turn, and a finished turn is now kept
  // for an hour -- so for a page recovering a request whose turn it never learned the
  // id of, that answer is very often the PREVIOUS question's answer. Attaching to it
  // would render the old answer under the new question and then save both.
  var seenTurns = Object.create(null);
  function rememberTurn(id) { if (id) seenTurns[id] = 1; }
  // Longer than the host's 5 s keep-alive with room for a slow wake-up, and shorter
  // than anything a user would call "stuck".
  var STREAM_TRUST_MS = 8000;
  var PREFILL_TRUST_MS = 10 * 60 * 1000;
  var recovery = { attempts: 0, timer: 0, sentDraft: null };

  /** An attached stream that delivered something recently enough to be believed. */
  function streamLooksAlive() {
    if (!state.abort) return false;
    // Before the first frame there is nothing to deliver: the host holds the headers
    // back until the model has read the prompt, which is minutes for a long one, and
    // writes no keep-alive before them. A request still waiting for its headers is
    // trusted for as long as the prefill can take.
    var trust = state.abort.awaitingHeaders ? PREFILL_TRUST_MS : STREAM_TRUST_MS;
    return Date.now() - state.lastByteAt < trust;
  }

  /**
   * Stop reading the current stream without giving anything else up: the turn, the
   * bubble, and the fact that the model is working all stay. The reader's own
   * failure is ignored when it arrives, because it is no longer the reader.
   */
  function supersede(why) {
    var old = state.abort;
    if (!old) return false;
    // NEVER a request that has not been answered yet. Its headers carry the turn id,
    // and the host consumes a shared draft when it accepts the request -- so aborting
    // one loses both: the answer becomes unfindable and the share chip can never be
    // acknowledged, which makes every later send a 409. It is trusted for as long as a
    // prefill can take (streamLooksAlive), and if it dies it rejects and is recovered.
    if (old.awaitingHeaders) { note('supersede-declined', why); return false; }
    state.abort = null;
    stopWatchdog();
    try { old.abort(); } catch (e) {}
    note('supersede', why);
    return true;
  }

  function cancelScheduledResume() {
    if (recovery.timer) { clearTimeout(recovery.timer); recovery.timer = 0; }
  }

  // The watchdog. Everything above runs when something ASKS -- a visibility change,
  // the app's nudge, a stream that failed. A stream that simply stops delivering asks
  // nobody: the phone showed one that replayed its backlog after a restart and then
  // sat silent while the host went on producing, and nothing ever looked at it again.
  // A healthy stream is never quiet for long (the host writes a keep-alive every 5 s),
  // so a quiet one is checked on a timer and replaced.
  var WATCHDOG_MS = 4000;
  var watchdog = 0;
  /** Re-armed while a reader exists and stopped the moment one does not. */
  function armWatchdog() {
    if (watchdog || !state.abort) return;
    watchdog = setTimeout(function () {
      watchdog = 0;
      if (!state.abort) return;
      if (document.visibilityState !== 'visible' || streamLooksAlive()) { armWatchdog(); return; }
      note('watchdog', 'no bytes for ' + (Date.now() - state.lastByteAt) + 'ms');
      resumeTurn();
    }, WATCHDOG_MS);
  }
  function stopWatchdog() {
    if (watchdog) { clearTimeout(watchdog); watchdog = 0; }
  }

  /** Try again later, a little later each time; give up after a while and say so. */
  function scheduleResume(reason) {
    if (recovery.timer) return;
    var n = recovery.attempts++;
    if (n >= RESUME_DELAYS.length) { giveUpResuming(reason); return; }
    var ms = RESUME_DELAYS[n];
    note('resume-retry', n + 1 + ' in ' + ms + 'ms: ' + reason);
    recovery.timer = setTimeout(function () {
      recovery.timer = 0;
      // Not while hidden: nothing can be read there, and the next visibilitychange
      // asks again anyway.
      if (document.visibilityState === 'visible') resumeTurn();
    }, ms);
  }

  /**
   * The host could not be reached for long enough that waiting quietly has become
   * misleading. Hand the screen back with what was shown, and say why.
   */
  function giveUpResuming(reason) {
    note('resume-gave-up', reason);
    stopWatchdog();
    recovery.attempts = 0;
    // The message stays sent: whether the host took it cannot be known from here,
    // and taking it back would be claiming it was not.
    recovery.sentDraft = null;
    var view = state.liveView;
    if (view && view.answerSoFar) {
      // So the next request does not send a history with a hole where this answer
      // was and write that hole over the saved chat.
      var interrupted = { role: 'assistant', content: view.answerSoFar };
      if (view.knowledgeSources && view.knowledgeSources.length) interrupted.knowledgeSources = view.knowledgeSources;
      keepAnswer(view, interrupted);
    } else if (view && view.turn && view.turn.parentNode) {
      // Nothing ever arrived in it; an empty bubble under the question says less than
      // the notice below does.
      view.turn.remove();
    }
    state.abort = null;
    state.turn = null;
    state.liveView = null;
    progressDone();
    answered({ error: t('page.send.connectionLost') });
    setGenerating(false);
    notice(t('page.send.connectionLost'), 'error');
  }

  /**
   * The host has no turn to attach to any more, and this page was mid-answer. The
   * saved transcript is the record now -- the turn wrote it as it finished -- so the
   * chat is reopened from it rather than left as a fragment on the screen that the
   * next request would write over the finished answer.
   */
  function settleWithoutTurn(conversation) {
    note('settle-without-turn', conversation);
    stopWatchdog();
    recovery.attempts = 0;
    var draft = recovery.sentDraft;
    recovery.sentDraft = null;
    if (draft) {
      // The request itself was lost before the host took it: give the words back.
      withdrawSend(draft);
      answered({ error: t('page.send.connectionLost') });
      detach();
      return;
    }
    state.abort = null;
    state.turn = null;
    openConversation(conversation, { keepDraft: true });
  }

  /** Put a sent message back into the composer, and take it off the screen and out of the history. */
  function withdrawSend(sentDraft) {
    if (sentDraft.turn && sentDraft.turn.parentNode) sentDraft.turn.remove();
    if (state.liveView && state.liveView.turn && state.liveView.turn.parentNode) state.liveView.turn.remove();
    state.liveView = null;
    var messageIndex = state.history.lastIndexOf(sentDraft.message);
    if (messageIndex >= 0) state.history.splice(messageIndex, 1);
    if (sentDraft.text) {
      var newerText = text.value.trim();
      text.value = newerText && newerText !== sentDraft.text
        ? sentDraft.text + '\n' + text.value : sentDraft.text;
    }
    sentDraft.attachments.slice().reverse().forEach(function (attachment) {
      var alreadyPresent = state.attachments.some(function (current) {
        return current === attachment || (current && attachment && current.file === attachment.file);
      });
      if (!alreadyPresent) state.attachments.unshift(attachment);
    });
    autoGrow(); paintChips();
  }

  /**
   * Pick the generation back up, if this page has lost hold of one.
   *
   * Called whenever the page becomes visible again, because that is exactly when it
   * may have missed something: WebKit suspends a WKWebView's content process the
   * moment its view leaves the window -- which is what opening any other screen in
   * this app does, and what leaving the app does -- and the stream it was reading is
   * dead or stale when it wakes. Also called by the app after it has checked its own
   * side of the transport, and by the retry timer. Cheap and idempotent: a stream that
   * is demonstrably delivering is left alone, so a nudge on top of a nudge costs
   * nothing, and one lookup at a time.
   */
  function resumeTurn() {
    if (!state.conversation) return true;
    if (streamLooksAlive()) { note('resume-skip', 'the stream is delivering'); return true; }
    // One lookup at a time -- but a lookup that never came back must not be the
    // reason no other one is ever tried.
    if (state.resuming && Date.now() - state.resumingSince < 12000) return true;
    cancelScheduledResume();
    supersede('resume');

    // Which chat this lookup is FOR, held across the round trip. Coming back to the app
    // and opening a different saved chat are the same gesture a moment apart -- the app
    // asks the page to resume as the chat reappears, and the answer arrives after the
    // page has moved on -- so without this the previous chat's answer streams into the
    // one now on screen and is saved under it.
    var conversation = state.conversation;
    var version = state.readerVersion;
    state.resuming = true;
    state.resumingSince = Date.now();
    note('resume-lookup', conversation);
    fetchTimed('/api/agent/turns?conversation=' + encodeURIComponent(conversation), 10000)
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (state.conversation !== conversation || state.readerVersion !== version) return;
        state.resuming = false;
        var t = d && d.turn;
        note('resume-found', t ? t.id + (t.running ? ' running' : ' finished') : 'nothing');
        recovery.attempts = 0;
        // Mine, or one this page has never read. Anything else is the previous
        // question's answer, still retained by the host, and attaching to it would
        // put it under this question -- see seenTurns.
        var mine = !!(t && state.turn && t.id === state.turn);
        var unread = !!(t && !seenTurns[t.id]);
        if (t && (mine || unread)) {
          // The host took the request after all, so the shared draft it named went
          // with it: the chip has to go, or the next send is refused as a second
          // draft. Only on this branch -- withdrawSend below keeps it, because there
          // the request never arrived.
          if (recovery.sentDraft && recovery.sentDraft.shareIds) forgetAppliedShares(recovery.sentDraft.shareIds);
          recovery.sentDraft = null;
          attachTurn(t);
          return;
        }
        // Nothing to attach to. If this page was in the middle of an answer, the
        // finished transcript is on the host; otherwise there was nothing to resume.
        if (state.turn || state.liveView || recovery.sentDraft) settleWithoutTurn(conversation);
        else if (state.generating) { progressDone(); setGenerating(false); }
      })
      .catch(function (e) {
        if (state.conversation !== conversation || state.readerVersion !== version) return;
        state.resuming = false;
        note('resume-lookup-failed', (e && e.message) || e);
        if (state.turn || state.liveView || recovery.sentDraft) scheduleResume('the lookup failed');
        else if (state.generating) { progressDone(); setGenerating(false); }
      });
    return true;
  }

  function failed(view, e, sentDraft, ctrl) {
    // A reader that was replaced (resumeTurn's supersede, or the user's Stop through
    // detach) has nothing left to say: its rejection arrives after the page has
    // already moved on, and acting on it would flip the Send button and run the share
    // drain in the middle of the reader that replaced it.
    if (ctrl && state.abort !== ctrl) { note('stale-reader', (e && e.name) || e); return; }
    progressDone();
    state.abort = null;
    stopWatchdog();
    if (e && e.name === 'AbortError') { setGenerating(false); return; }
    // The model can change in the narrow interval between the capability refresh and
    // POST, and a selected skill may turn out not to own a host file reader. The
    // server is the final authority; on its vision refusal, put the exact draft back
    // instead of consuming an image that was never processed.
    var routedSetupRefusal = e && e.status === 503
      && e.code === 'routed_workflow_unavailable';
    if (e && (e.code === 'vision_not_ready' || e.code === 'network_disabled' || routedSetupRefusal) && sentDraft) {
      var networkRefusal = e.code === 'network_disabled';
      state.turn = null;
      if (view && view.turn && view.turn.parentNode) view.turn.remove();
      withdrawSend(sentDraft);
      var why = e.message || (networkRefusal
        ? t('page.send.needsNetwork')
        : routedSetupRefusal
          ? t('page.send.needsSetup')
          : t('page.send.cannotProcessImage'));
      answered({ error: why });
      noticeWithAction(
        why,
        networkRefusal ? t('page.action.turnOnNetwork')
          : routedSetupRefusal ? t('page.action.openSettings') : t('page.action.openModels'),
        networkRefusal
          ? turnNetworkOn
          : routedSetupRefusal
            ? function () { openRoute('settings'); return true; }
          : function () { openRoute('models'); return true; });
      setGenerating(false);
      state.liveView = null;
      return;
    }
    // A read that broke while a turn is still the app's is this page losing its
    // connection, not the model failing. Saying "The request failed" for that would be
    // telling the user their answer is gone while it is still being written. Take it
    // up again instead; the replay starts from the first frame either way. The model
    // stays "working" on this side meanwhile: Send keeps saying Stop, and the share
    // drain keeps waiting, because that is the truth of it.
    if (state.turn && networkFailure(e)) {
      note('stream-failed', (e && e.message) || e);
      scheduleResume('the stream failed');
      return;
    }
    // The same loss before the turn's id arrived -- during the prefill, which is the
    // minute a user is most likely to leave in. The host has very probably started the
    // turn; ask it which one rather than declaring the request failed and leaving an
    // empty bubble under the question. If nothing is running, the words go back into
    // the composer.
    if (networkFailure(e) && sentDraft && state.conversation) {
      note('send-lost-before-turn-id', (e && e.message) || e);
      recovery.sentDraft = sentDraft;
      scheduleResume('the request lost its stream before the turn was named');
      return;
    }
    answered({ error: (e && e.message) || t('page.send.failed') });
    if (offerNetworkIfRefused((e && e.message) || '', false)) {
      setGenerating(false);
      state.liveView = null;
      return;
    }
    notice((e && e.message) || t('page.send.failed'), 'error');
    setGenerating(false);
    state.liveView = null;
  }

  /**
   * The assistant turn a generation is being rendered into.
   *
   * Reused rather than added again when a stream is picked up after being interrupted,
   * because the replay starts at the very first frame: a second bubble would leave the
   * half-written one above it on the screen for good.
   */
  function liveView() {
    var live = state.liveView;
    if (agentTurn) agentTurn.progress = window.TensorSharpVoice.progress();
    if (live && live.turn.parentNode) {
      live.bubble.innerHTML = '';
      live.answerSoFar = '';
      showKnowledgeSources(live, []);
      if (live.stats) { live.stats.remove(); live.stats = null; }
      Array.prototype.slice.call(live.turn.querySelectorAll('.step, .think, .copy'))
        .forEach(function (n) { n.remove(); });
      // The replay sends the plan and the question again.
      if (live.plan) { live.plan.remove(); live.plan = null; }
      if (live.choices) { live.choices.remove(); live.choices = null; }
      live.step = null; live.tool = ''; live.detail = '';
      return live;
    }
    state.liveView = addTurn('assistant', '');
    // More has been said on a call since: the answer comes before that.
    var asked = agentTurn && agentTurn.asked;
    if (asked && asked !== state.history[state.history.length - 1]) placeBehind(asked, state.liveView.turn);
    return state.liveView;
  }

  /** `asked` is the message to answer, where that is not the newest. */
  function stream(body, sentDraft, asked) {
    state.liveView = null;
    answered({ stopped: true });
    beginTurn(asked || state.history[state.history.length - 1], state.session, Date.now());
    var view = liveView();
    setGenerating(true);
    // "Thinking…" (or "Drawing…", "Filming…") immediately, before a single byte comes
    // back: the gap between pressing send and the first frame is itself seconds long
    // on a phone.
    progress(makesVideo() ? t('page.activity.filming') : makesImages() ? t('page.activity.drawing') : t('page.activity.thinking'));

    var ctrl = new AbortController();
    ctrl.readerVersion = ++state.readerVersion;
    ctrl.awaitingHeaders = true;
    state.abort = ctrl;
    state.lastByteAt = Date.now();
    armWatchdog();
    note('send', state.conversation);
    fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    }).then(null, function (e) { throw transportError(e); }).then(function (res) {
      if (ctrl !== state.abort) return null;
      // The turn this stream is a view of. Held so the Stop button can stop the
      // model rather than merely stopping us listening to it.
      state.turn = res.headers.get('X-TensorAgent-Turn') || null;
      rememberTurn(state.turn);
      ctrl.awaitingHeaders = false;
      state.lastByteAt = Date.now();
      note('send-answered', res.status + ' ' + (state.turn || 'no turn id'));
      if (!res.ok) {
        return res.text().then(function (t) { throw responseError(t, res.status); });
      }
      forgetAppliedShares(body.shareIds);
      return read(res, view, ctrl);
    }).catch(function (e) { failed(view, e, sentDraft, ctrl); });
  }

  /**
   * Pick up a generation that is already running -- one this page did not start, or
   * started and then stopped watching.
   *
   * The host replays every frame from the beginning, so the answer is rebuilt exactly
   * as it would have been had nobody looked away, and then continues live.
   */
  /** Restart notices already shown, by turn id and ordinal; see read(). */
  var restartsSaid = {};
  /**
   * Error notices already shown, by turn id and ordinal. Same reason as the restarts
   * above and it matters more now: a re-attach replays every frame from the first, so
   * a turn whose tool hit a refusal would say so again on every glance at another
   * screen.
   */
  var errorsSaid = {};

  /** `described` is what the host says of the turn, and `asked` the message it answers, if that is known. */
  function attachTurn(described, asked) {
    var id = described.id, hadAnswer = !!(state.liveView && state.liveView.answerSoFar);
    if (!agentTurn) {
      beginTurn(asked || unanswered(state.history), described.session || state.session,
        Date.now() - 1000 * (described.seconds || 0));
    }
    var view = liveView();
    setGenerating(true);
    state.turn = id;
    rememberTurn(id);
    progress(t('page.activity.stillWorking'));
    note('attach', id);

    var ctrl = new AbortController();
    ctrl.readerVersion = ++state.readerVersion;
    state.abort = ctrl;
    state.lastByteAt = Date.now();
    armWatchdog();
    fetch('/api/agent/turns/' + encodeURIComponent(id), { signal: ctrl.signal })
      .then(null, function (e) { throw transportError(e); })
      .then(function (res) {
        if (ctrl !== state.abort) return null;
        if (!res.ok) {
          note('attach-refused', res.status);
          // The turn finished and was forgotten between being announced and being
          // asked for. The saved transcript is the record. A bubble that already had
          // words in it is the one case worth more than removing: the chat is reopened
          // from that transcript so the finished answer replaces the fragment.
          if (hadAnswer) { settleWithoutTurn(state.conversation); return null; }
          if (!view.bubble.innerHTML) view.turn.remove();
          state.abort = null;
          stopWatchdog();
          state.liveView = null;
          state.turn = null;
          progressDone();
          answered({ error: t('page.send.connectionLost') });
          setGenerating(false);
          return null;
        }
        return read(res, view, ctrl);
      })
      .catch(function (e) { failed(view, e, null, ctrl); });
  }

  /** The error sentence out of a JSON refusal body, or the body itself. */
  function reasonOf(text) {
    try {
      var b = JSON.parse(text);
      if (b && typeof b.error === 'string') return b.error;
    } catch (e) {}
    return text;
  }

  /** Preserve a structured refusal code while still presenting its readable error. */
  function responseError(text, status) {
    var error = new Error(reasonOf(text) || ('HTTP ' + status));
    error.status = status;
    try {
      var body = JSON.parse(text);
      if (body && typeof body.code === 'string') error.code = body.code;
    } catch (e) {}
    return error;
  }

  /**
   * What the strip says while a video model works, by the stage the host reports. A
   * clip takes minutes, so the denoising stage counts its steps and, once the host can
   * tell, says about how long is left (its eta is -1 until then).
   */
  function filmingLabel(f) {
    // With LoRA plug-ins the host names them on every step (VideoTurns.Translate).
    var loras = f.video_loras && f.video_loras.length ? f.video_loras.join(' + ') : null;
    switch (f.video_phase) {
      case 'text-encode': return t('page.activity.readingDescription');
      case 'denoise':
        if (loras !== null) {
          return (f.video_steps
            ? t('page.activity.filmingWithStep', { loras: loras, step: f.video_step, steps: f.video_steps })
            : t('page.activity.filmingWith', { loras: loras }))
            + timeLeft(Number(f.eta));
        }
        return (f.video_steps
          ? t('page.activity.filmingStep', { step: f.video_step, steps: f.video_steps })
          : t('page.activity.filming'))
          + timeLeft(Number(f.eta));
      case 'vae-decode': return t('page.activity.developingFrames');
      case 'audio-decode': return t('page.activity.addingSound');
      case 'encode': return t('page.activity.savingVideo');
      default: return t('page.activity.filming');
    }
  }
  /** Minutes past a minute and a half, whole seconds under it, nothing when unknown. */
  function timeLeft(s) {
    if (!(s > 0)) return '';
    return ' · ' + (s > 90 ? t('page.activity.minutesLeft', { minutes: Math.round(s / 60) })
      : t('page.activity.secondsLeft', { seconds: Math.max(1, Math.round(s)) }));
  }

  /**
   * Read one event stream into one assistant turn.
   *
   * Shared by the request that starts a generation and by a page attaching to one that
   * is already running, because those differ only in how the response was obtained --
   * every frame after that means the same thing, and two copies of this loop would be
   * two renderings of the same answer that stop agreeing.
   */
  function read(res, view, ctrl) {
    var answer = '', thinking = '', thinkBox = null, thinkBody = null;
    var steps = '', offered = false, draft = '', restarts = 0, errors = 0;
    // What this turn PRODUCED: the files its tools wrote, and a picture or a clip it
    // made. Kept so the history entry carries them, because the history is what the
    // next request rewrites the saved transcript from -- an entry that has forgotten
    // the PDF erases the PDF from a chat that had one.
    var made = [], madeSeen = {}, madeImage = null, madeVideo = null, madeAudio = null;
    // A spoken reply's id, WAV and length (its done frame), and the chunks this read has seen.
    var madeSpeech = null, chunksSeen = 0;
    // What the picture was made from, and the readings an image turn offered instead of
    // making one: the host plans the next picture turn from both.
    var madeFrom = null, madeChoices = null;
    var reader = res.body.getReader(), dec = new TextDecoder(), buf = '';
    // Whether the host said the turn was over. A stream that ends without it did not
    // end because the answer did: the connection went away underneath it.
    var terminal = false, stats = null;
    // Whether this reader has already asked for the turn again after an EOF that
    // carried no terminal frame; see ended().
    var reattached = false;
    // Painted at most once per display frame, after the reads it covers, rather than once
    // per frame of the stream. A page re-attaching to a running turn is handed every frame
    // so far in one read -- thousands, for a long answer -- and rendering the whole answer
    // for each of them is what made the replay visibly stall on the phone; a spoken reply's
    // chunks, which arrive between the tokens, are scheduled as they are read, before any
    // of this.
    var answerDirty = false, thinkingDirty = false, paintPending = 0;

    function pump() {
      return reader.read().then(null, function (e) { throw transportError(e); }).then(function (r) {
        // Superseded while waiting: another reader owns the bubble now.
        if (ctrl && ctrl !== state.abort) { note('reader-retired', r.done ? 'eof' : 'data'); return null; }
        state.lastByteAt = Date.now();
        if (r.done) return terminal || !state.turn ? finish() : ended();
        buf += dec.decode(r.value, { stream: true });
        var parts = buf.split('\n');
        buf = parts.pop();
        parts.forEach(function (line) {
          if (line.indexOf('data: ') !== 0) return;
          var f;
          try { f = JSON.parse(line.slice(6)); } catch (e) { return; }
          handle(f);
        });
        remember();
        schedulePaint();
        return pump();
      });
    }
    /** Paint on the next display frame, once for however many reads arrive before it. */
    function schedulePaint() {
      if (paintPending) return;
      paintPending = nextFrame(function () {
        paintPending = 0;
        // Superseded meanwhile: another reader owns the bubble now.
        if (ctrl && ctrl !== state.abort) return;
        paint();
      });
    }
    function paint() {
      if (paintPending) { cancelFrame(paintPending); paintPending = 0; }
      var began = clock();
      if (thinkingDirty && thinkBody) { thinkBody.textContent = thinking; thinkingDirty = false; }
      if (answerDirty) {
        renderAnswer(view, answer); answerDirty = false;
        if (view.knowledgeSourceCandidates) showKnowledgeSources(view, view.knowledgeSourceCandidates, answer);
        if (view.speechBox) speechBoxOf(view);
      }
      if (stickBottom) toBottom();
      speechLogPaint(clock() - began);
    }
    /** What the turn has so far, for a steer or a page that leaves: kept with every read, painted or not. */
    function remember() {
      view.answerSoFar = answer;
      var entry = { role: 'assistant', content: answer };
      if (thinking) entry.thinking = thinking;
      if (view.knowledgeSources && view.knowledgeSources.length) entry.knowledgeSources = view.knowledgeSources;
      if (made.length) entry.artifacts = made.slice();
      if (madeImage) { entry.imageUrl = madeImage; Object.assign(entry, madeFrom); }
      if (madeChoices) entry.imageChoices = madeChoices;
      if (madeVideo) entry.videoUrl = madeVideo;
      if (madeAudio) entry.audioUrl = madeAudio;
      if (madeSpeech) spokenEntry(entry);
      view.partialEntry = answer || thinking || made.length || madeImage || madeVideo ? entry : null;
    }
    /**
     * The stream ended and the host never said the turn was over. Ask whether it still
     * is: a turn cancelled while the app was away ends exactly like this and is
     * finished here with what it had; one still running is taken up again.
     */
    function ended() {
      note('eof-without-done', state.turn);
      var conversation = state.conversation, turn = state.turn;
      state.abort = null;
      stopWatchdog();
      fetchTimed('/api/agent/turns?conversation=' + encodeURIComponent(conversation), 10000)
        .then(function (r) { return r.json(); })
        .then(function (d) {
          if (state.conversation !== conversation || state.abort || ctrl.readerVersion !== state.readerVersion) return;
          var t = d && d.turn;
          // The host still has this turn -- running, or finished while the connection
          // was going away. Either way its replay is the whole answer and ends with the
          // frame that says so, and what this reader has is a fragment. Read it again.
          // Once: the second EOF without a terminal frame is taken at its word, so a
          // host that never sends one cannot loop here.
          if (t && t.id === turn && !reattached) {
            reattached = true;
            if (t.running) scheduleResume('the stream ended before the answer did');
            else attachTurn(t);
            return;
          }
          finish();
        })
        .catch(function () {
          if (state.conversation !== conversation || state.abort || ctrl.readerVersion !== state.readerVersion) return;
          scheduleResume('the stream ended before the answer did');
        });
    }
    function handle(f) {
      if (Array.isArray(f.steeringMessages)) {
        // What was said on a call behind the message that this turn answers is not among them.
        var newest = f.steeringMessages[f.steeringMessages.length - 1], known = find(newest);
        var later = known ? state.history.slice(state.history.indexOf(known) + 1) : [], nodes = later.map(nodeOf);
        state.history = [];
        chat.innerHTML = '';
        renderMessages(f.steeringMessages);
        later.forEach(function (m, i) {
          state.history.push(m);
          if (nodes[i]) chat.appendChild(nodes[i]);
        });
        if (later.indexOf(agentTurn.asked) < 0) agentTurn.asked = newest;
        placeBehind(agentTurn.asked, view.turn);
      }
      if (typeof f.audio === 'string') {
        // Played once per turn: a page attaching to a running turn again is handed every
        // frame from the first, into the same bubble, and must not say the reply twice.
        chunksSeen++;
        if (chunksSeen > (view.speechHeard || 0)) {
          view.speechHeard = chunksSeen;
          if (!view.liveSpeech && speaksReplies() && speechContext && (!ctrl || ctrl === state.abort)) {
            var button = null;
            // One reply speaks at a time: a newer one silences the one before it.
            stopLiveSpeech();
            var player = speechPlayer(speechContext, function (playing) {
              if (!button) {
                button = el('button', 'mini quiet speech-stop', t('page.speech.stop'));
                button.type = 'button';
                button.addEventListener('click', function () { if (view.liveSpeech) view.liveSpeech.stop(); });
                speechBoxOf(view).appendChild(button);
              }
              button.style.display = playing ? '' : 'none';
            }, function () {
              // The reply has been heard to the end (or stopped): the user's other audio
              // may come back -- unless a newer reply is already speaking.
              if (liveSpeech && liveSpeech !== player && liveSpeech.speaking()) return;
              releaseSpeech('drained');
            });
            view.liveSpeech = liveSpeech = player;
            if (recording) player.stop();
          }
          var startsIn = null;
          if (view.liveSpeech) {
            // Again with every chunk: a reply that outlives its tap (a page that attached
            // to it again) or a reply before it that finished meanwhile and gave it back.
            speechSession('playback');
            wakeSpeech();
            try { startsIn = view.liveSpeech.push(f.audio, Number(f.sampleRate)); }
            catch (e) { note('speech-play-failed', (e && e.message) || e); view.liveSpeech.stop(); }
          }
          if (speechLog) {
            var heardAt = speechLogAt();
            speechLog.chunkAt.push(heardAt);
            if (startsIn) {
              speechLog.startAt.push(Math.round(heardAt + startsIn.startsIn * 1000));
              speechLog.leadAt.push(Math.round(startsIn.lead * 1000));
              if (startsIn.gap > 0) speechLog.gaps.push([heardAt, Math.round(startsIn.gap * 1000), speechLog.chunkAt.length - 1]);
            } else speechLog.noPlayer++;
            speechLogState('chunk');
          }
        }
      }
      if (f.token && speechLog) {
        speechLog.texts++;
        speechLog.lastText = speechLogAt();
        if (speechLog.firstText < 0) speechLog.firstText = speechLog.lastText;
      }
      if (f.done === true && speechLog) { speechLog.done = speechLogAt(); speechLogState('done'); }
      view.noticesSaid = view.noticesSaid || {};
      if (typeof f.notice === 'string' && !view.noticesSaid[f.code || f.notice]) {
        // Said once in the turn (a replay of it too), in the page's language when it knows the case.
        view.noticesSaid[f.code || f.notice] = true;
        var said = f.code === 'speech_failed' ? t('page.speech.failed', { error: f.detail || '' })
          : f.code === 'speech_not_saved' ? t('page.speech.notSaved') : f.notice;
        view.turn.appendChild(el('div', 'turn-note', said));
      }
      if (f.done === true) {
        terminal = true;
        stats = statsOf(f);
        if (typeof f.audioId === 'string' && f.audioId) {
          madeSpeech = { audioId: f.audioId };
          if (typeof f.audioUrl === 'string' && f.audioUrl) {
            madeSpeech.audioUrl = f.audioUrl;
            if (typeof f.audioSeconds === 'number') madeSpeech.audioSeconds = f.audioSeconds;
          }
        }
        // Image/video generators use zero token counters as protocol placeholders.
        // A text turn that also produces media still has its real model counters.
        if (stats && stats.tokenCount === 0 && (madeImage || madeVideo)) stats = null;
        if (stats) showTurnStats(view, stats);
      }
      if (f.thinking) {
        thinking += f.thinking;
        if (!thinkBox) {
          thinkBox = el('details', 'think');
          thinkBox.appendChild(el('summary', null, t('page.turn.reasoning')));
          thinkBody = el('div', 'body');
          thinkBox.appendChild(thinkBody);
          view.turn.insertBefore(thinkBox, view.bubble);
        }
        thinkingDirty = true;
        // The whole of it is one tap away in the box above; the tail is what
        // says, without being asked, what the model is thinking about now.
        progress(t('page.activity.thinking'));
        progressTail(thinking);
      }
      if (f.token || typeof f.replace === 'string') {
        // The answer is on the screen from here on, so the live tail would only
        // be a second, staler copy of it.
        progress(t('page.activity.writingAnswer'));
        progressTail('');
      }
      if (f.token) { answer += f.token; answerDirty = true; }
      // Compared against undefined rather than tested for truth: an EMPTY replace is
      // the one that matters most — it is how the host wipes a half-written answer
      // before starting it again, and treating it as "no frame" left the fragment on
      // screen with the fresh answer glued to the end of it.
      if (typeof f.replace === 'string') { answer = f.replace; answerDirty = true; }
      if (Array.isArray(f.knowledgeSources)) showKnowledgeSources(view, f.knowledgeSources, answer);
      // The host has thrown away a dying engine and is answering again -- carrying
      // the text on screen on, or starting over. Said plainly, because the
      // alternative is an answer that visibly stalls or restarts for no reason the
      // reader can see.
      if (f.restart) {
        thinking = ''; draft = '';
        stats = null;
        if (view.stats) { view.stats.remove(); view.stats = null; }
        if (thinkBox) { thinkBox.remove(); thinkBox = null; thinkBody = null; }
        // Said once per restart, not once per READ of it: the host replays every frame
        // from the beginning when this page re-attaches to a running turn, and a
        // notice that came back with every glance at another screen would read as the
        // GPU failing again and again.
        var restartKey = (state.turn || 'live') + ':' + (++restarts);
        if (!restartsSaid[restartKey]) { restartsSaid[restartKey] = true; notice(String(f.restart)); }
        progress(typeof f.replace === 'string' ? t('page.activity.startingAgain') : t('page.activity.carryingOn'));
      }
      if (agentTurn) agentTurn.progress.take(f);
      // Before trace(): the host's record of the call arrives just ahead of the
      // tool's `finished`, and it is what makes that line name a skill instead of
      // a category.
      if (f.skill_step) skillStep(view, f);
      if (f.tool_progress) {
        trace(view, f);
        // A tool call is written a token at a time and can be a whole heredoc;
        // showing it as it is typed is the difference between "it is doing
        // something" and "it is writing THIS".
        if (f.tool_progress === 'writing' && f.text) { draft += f.text; progressTail(draft); }
        else if (f.tool_progress === 'running') {
          // The first `running` frame carries the command and no output; the ones
          // after it carry the output as it is printed. So the draft is emptied
          // once and then refilled with what the command is SAYING, which is the
          // more useful of the two by the time there is any.
          if (f.text) draft += f.text; else draft = '';
          progressTail(draft || String(f.detail || ''));
        }
        else if (f.tool_progress === 'finished') { draft = ''; progressTail(''); }
      }
      if (f.detail || f.output) steps += ' ' + (f.detail || '') + ' ' + (f.output || '');
      if (f.error) {
        view.failure = String(f.error);
        steps += ' ' + f.error;
        var errorKey = (state.turn || 'live') + ':' + (++errors);
        if (errorsSaid[errorKey]) {
          offered = true;
        } else {
          errorsSaid[errorKey] = true;
          offered = offerNetworkIfRefused(String(f.error), offered);
          if (!offered) notice(String(f.error), 'error');
        }
      }
      // Guarded deliverables arrive only after the host has proved their package and
      // visible content. They intentionally do not masquerade as a late skill_step,
      // because that frame belongs immediately before its tool's `finished` update.
      if (f.artifact_verified && f.files) {
        f.files.forEach(function (file) { fileLine(view, file); });
      }
      if (f.files) f.files.forEach(function (file) {
        if (!file || !file.url || madeSeen[file.url]) return;
        madeSeen[file.url] = 1;
        made.push({ name: file.name || file.url, bytes: file.bytes || 0, url: file.url });
      });
      // An image model's turn (ImageTurns on the host): first what it will do with the
      // request, then steps while the picture denoises, some carrying a small preview, then
      // the finished picture. One <img> is refreshed in place, so the preview becomes the
      // picture instead of a new image being stacked under it for every step.
      //
      // The plan is shown as soon as it is known, with the other readings of the request
      // beside it, so a wrong guess costs a tap rather than the picture (on an M5 Pro at
      // 1024 x 1024, about 5.5 minutes for a new one and 7 for an edit).
      // The LAST plan is the one that holds: a turn the host runs again after a GPU fault
      // plans again.
      if (f.image_plan) {
        progress(t(IMAGE_PLAN_ACTIVITY[f.image_plan] || 'page.activity.drawing'));
        showImagePlan(view, f.image_plan, (f.image_sources || []).map(uploadName), f.image_plan_reason,
          newestImageRequest(), true);
      }
      if (f.image_choice) {
        madeChoices = f.image_choice;
        showImageChoices(view, madeChoices, newestImageRequest());
      }
      if (typeof f.image_step === 'number') {
        // With LoRA plug-ins the host names them on every step (ImageTurns.Translate).
        var loras = f.image_loras && f.image_loras.length ? f.image_loras.join(' + ') : null;
        if (f.image_steps) {
          progress(loras !== null
            ? t('page.activity.drawingWithStep', { loras: loras, step: f.image_step, steps: f.image_steps })
            : t('page.activity.drawingStep', { step: f.image_step, steps: f.image_steps }));
        } else {
          progress(loras !== null ? t('page.activity.drawingWith', { loras: loras }) : t('page.activity.drawing'));
        }
        if (f.preview) pictureOf(view).src = f.preview;
      }
      if (f.image || f.imageUrl) {
        madeImage = f.imageUrl || f.image;
        madeFrom = imageRecordOf(f);
        // The picture goes under the text, so the text has to be there first.
        if (answerDirty) { renderAnswer(view, answer, true); view.answerSoFar = answer; answerDirty = false; }
        pictureOf(view).src = madeImage;
      }
      // A video model's turn (VideoTurns on the host): the description is read, the
      // clip denoises step by step, then its frames, its sound and the MP4 are made.
      // No preview along the way; the finished clip arrives once, at the end.
      if (typeof f.video_step === 'number') progress(filmingLabel(f));
      if (f.videoUrl) {
        madeVideo = f.videoUrl;
        // Only when the soundtrack is a file of its own. Normally it is inside the MP4,
        // and the clip plays it.
        madeAudio = f.audioUrl || null;
        // The clip goes under the text, so the text has to be there first.
        if (answerDirty) { renderAnswer(view, answer, true); view.answerSoFar = answer; answerDirty = false; }
        clipOf(view).src = madeVideo;
        if (madeAudio) soundOf(view).src = madeAudio;
      }
    }
    function spokenEntry(entry) {
      entry.audioId = madeSpeech.audioId;
      if (madeSpeech.audioUrl && !madeVideo) {
        entry.audioUrl = madeSpeech.audioUrl;
        if (typeof madeSpeech.audioSeconds === 'number') entry.audioSeconds = madeSpeech.audioSeconds;
      }
    }
    // The one picture a turn shows, made on first use and made again if a repaint of
    // the bubble's text removed it.
    function pictureOf(v) {
      if (!v.picture || v.picture.parentNode !== v.bubble) {
        v.picture = document.createElement('img');
        v.picture.alt = t('page.image.generatedAlt');
        v.bubble.appendChild(v.picture);
      }
      return v.picture;
    }
    // The clip and its soundtrack, one of each per bubble and made the same way. A
    // re-attach replays every frame from the first into this bubble, the url frame
    // included, and the bubble must still end with one player, not two.
    function clipOf(v) {
      if (!v.clip || v.clip.parentNode !== v.bubble) {
        v.clip = clipNode();
        v.bubble.appendChild(v.clip);
      }
      return v.clip;
    }
    function soundOf(v) {
      if (!v.sound || v.sound.parentNode !== v.bubble) {
        v.sound = soundNode();
        v.bubble.appendChild(v.sound);
      }
      return v.sound;
    }
    function finish() {
      if (ctrl && ctrl.readerVersion !== state.readerVersion) { note('reader-retired', 'finish'); return; }
      remember();
      paint();
      // The finished answer as render() makes it in one piece (the incremental pieces
      // nearly always add up to exactly that, and are then left as they are).
      if (answer) {
        settleAnswer(view, answer);
        if (view.speechBox) speechBoxOf(view);
        if (stickBottom) toBottom();
      }
      note('finish', state.turn);
      stopWatchdog();
      recovery.attempts = 0;
      progressDone();
      // A file the last step produced and no `finished` frame came back to render.
      // The download is the thing the user asked for; losing it to a stream that
      // ended a frame early would be the worst possible way to lose it.
      if (view.step && view.step.files) {
        view.step.files.forEach(function (file) { fileLine(view, file); });
        view.step = null;
      }
      offered = offerNetworkIfRefused(answer + ' ' + steps, offered);
      // Everything the turn produced, not only its prose. The host saves it when
      // the turn ends; the page has to hold it too, because
      // the next request sends this array and the host saves what it is sent.
      var entry = { role: 'assistant', content: answer };
      if (view.knowledgeSources && view.knowledgeSources.length) entry.knowledgeSources = view.knowledgeSources;
      if (stats) entry.stats = stats;
      if (thinking) entry.thinking = thinking;
      if (made.length) entry.artifacts = made;
      if (madeImage) {
        entry.imageUrl = madeImage;
        // Copied, not only shown: the next request sends this entry, and the host plans
        // the next picture from what this one was made from.
        Object.assign(entry, madeFrom);
        imageActions(view.bubble, pictureOf(view), madeImage, entry, newestImageRequest());
      }
      if (madeChoices) entry.imageChoices = madeChoices;
      if (madeVideo) entry.videoUrl = madeVideo;
      if (madeAudio) entry.audioUrl = madeAudio;
      if (madeSpeech) {
        // Sent back with the history: audioId splices the spoken turn as it was generated
        // (the next turn reuses its prefix), audioUrl keeps its player and Save link.
        spokenEntry(entry);
        if (madeSpeech.audioUrl) spokenReplyNode(view, madeSpeech.audioUrl, madeSpeech.audioSeconds);
      }
      // Nothing produced is nothing to remember: the host's own record skips an empty
      // turn too, and an empty assistant entry in the history would be sent back to
      // the model as a message it never wrote.
      if (answer || thinking || made.length || madeImage || madeVideo) {
        // What a plan's other readings and a question's buttons answer again.
        keepAnswer(view, entry);
      }
      if (answer) addCopy(view.turn, function () { return answer; });
      answered(!answer && view.failure ? { error: view.failure } : stats && stats.truncated ? { answer: answer, cut: true } : { answer: answer });
      setGenerating(false);
      // No more chunks: the reply gives the audio back once what it scheduled has played.
      if (view.liveSpeech) view.liveSpeech.end();
      state.abort = null;
      state.turn = null;
      state.liveView = null;
      // The list in the menu is titled from the first thing the user said and dated
      // by the last thing that happened, so it is stale the moment a turn ends.
      loadConversations().then(paintNavChats);
    }
    return pump();
  }

  // ---- attachments ---------------------------------------------------------
  function newestImageRequest() {
    for (var i = state.history.length - 1; i >= 0; i--)
      if (state.history[i].role === 'user') return state.history[i];
    return null;
  }

  // ---- what a picture was made from ------------------------------------------
  //
  // The host reads a follow-up against the whole conversation (ImageTurns): it may change a
  // picture already here, draw a new one, or make another version, and it records which on
  // the picture. The page shows that under the picture and, on the newest turn, offers the
  // other reading; a tap sends the same words again with the reading spelled out
  // (imageIntent, imageSource) in place of the turn it replaces.

  /** The fields the host records on a picture, copied off its frame onto the history entry. */
  var IMAGE_RECORD = ['imagePlan', 'imagePlanReason', 'imageSources', 'imagePrompt', 'imageSeed', 'imageMask'];
  function imageRecordOf(f) {
    var record = {};
    IMAGE_RECORD.forEach(function (key) {
      if (f[key] !== undefined && f[key] !== null) record[key] = f[key];
    });
    return record;
  }
  var IMAGE_PLAN_ACTIVITY = {
    edit: 'page.activity.changingPicture', new: 'page.activity.drawingNew', again: 'page.activity.drawingAgain',
  };
  var IMAGE_PLAN_CAPTION = {
    edit: 'page.image.plan.edit', new: 'page.image.plan.new', again: 'page.image.plan.again',
  };
  var IMAGE_OVERRIDE = { edit: 'page.image.override.edit', new: 'page.image.override.new' };
  var IMAGE_CHOICE = { edit: 'page.image.choice.edit', new: 'page.image.choice.new', again: 'page.image.choice.again' };

  /** A photo the user attached anywhere in the chat, by its upload name: its chip says how to show it. */
  function attachmentNamed(name, request) {
    var messages = (request ? [request] : []).concat(state.history.slice().reverse());
    for (var i = 0; i < messages.length; i++) {
      var found = (messages[i].attachments || []).filter(function (a) { return a.file === name; })[0];
      if (found) return found;
    }
    return null;
  }
  /** Where to show a picture a result was made from: a HEIC's full-size conversion, else the file. */
  function sourceUrlOf(name, request) {
    var chip = attachmentNamed(name, request);
    return chip ? editImageOf(chip) : uploadUrl(name);
  }

  /** The newest picture before history[index]: a picture the model made, or a photo attached. */
  function pictureBefore(index) {
    for (var i = index - 1; i >= 0; i--) {
      var m = state.history[i];
      if (m.role === 'assistant' && m.imageUrl) return uploadName(m.imageUrl);
      if (m.role === 'user' && m.stillImagePaths && m.stillImagePaths.length)
        return m.stillImagePaths[m.stillImagePaths.length - 1];
    }
    return null;
  }

  /**
   * The other readings of the request a picture answered. A request that attached photos
   * edited them; its other reading changes the picture before it, with the photos as that
   * picture's references ([picture, ...attached], ImageTurns), unless it carried a selection
   * (of its first photo) or was already read that way. None when there was nothing else it
   * could mean.
   */
  function overridesFor(plan, request) {
    if (!request || request.maskPath) return [];
    var earlier = pictureBefore(state.history.lastIndexOf(request));
    var photos = request.stillImagePaths || [];
    if (photos.length)
      return plan === 'edit' && earlier && photos.indexOf(earlier) < 0 && request.imageIntent !== 'edit'
        ? [{ intent: 'edit', source: earlier }] : [];
    var changeEarlier = earlier ? [{ intent: 'edit', source: earlier }] : [];
    if (plan === 'edit') return [{ intent: 'new' }];
    if (plan === 'again') return changeEarlier.concat([{ intent: 'new' }]);
    if (plan === 'new') return changeEarlier;
    return [];
  }

  function redoButton(view, label, option) {
    var b = el('button', 'filechip', null);
    b.type = 'button';
    if (option.source) {
      var thumb = document.createElement('img');
      thumb.src = sourceUrlOf(option.source); thumb.alt = '';
      b.appendChild(thumb);
    }
    b.appendChild(el('span', null, label));
    b.addEventListener('click', function () { redoImageTurn(view, option.intent, option.source || null); });
    return b;
  }

  /**
   * Under a picture: what it was made from ("Changed the picture above", with the picture),
   * and on the newest turn the other reading of the request. Shown from the plan frame on,
   * and again for a reopened chat from what the host recorded.
   */
  function showImagePlan(view, plan, sources, reason, request, latest) {
    if (view.plan) view.plan.remove();
    // The request this turn answers: what a tap sends again, even if the turn never finishes.
    view.request = request;
    var line = el('div', 'image-plan');
    line.appendChild(el('span', null, t(IMAGE_PLAN_CAPTION[plan] || 'page.image.plan.new')));
    var source = (plan === 'edit' || plan === 'again') && sources && sources[0];
    if (source) {
      var thumb = document.createElement('img');
      thumb.src = sourceUrlOf(source, request); thumb.alt = t('page.image.originalAlt');
      line.appendChild(thumb);
    }
    // The image model could not be asked, so the newest picture was changed on a guess.
    if (reason === 'unavailable') line.appendChild(el('span', null, t('page.image.plan.guessed')));
    var others = latest ? overridesFor(plan, request) : [];
    if (others.length) {
      var redo = el('div', 'image-redo');
      others.forEach(function (option) { redo.appendChild(redoButton(view, t(IMAGE_OVERRIDE[option.intent]), option)); });
      line.appendChild(redo);
    }
    view.turn.insertBefore(line, view.bubble.nextSibling);
    view.plan = line;
  }

  /** The readings a turn offered instead of guessing, as buttons under its question. */
  function showImageChoices(view, choices, request) {
    if (view.choices) view.choices.remove();
    view.request = request;
    var redo = el('div', 'image-redo image-choice');
    choices.forEach(function (option) {
      if (IMAGE_CHOICE[option.intent]) redo.appendChild(redoButton(view, t(IMAGE_CHOICE[option.intent]), option));
    });
    view.turn.insertBefore(redo, view.bubble.nextSibling);
    view.choices = redo;
  }

  /** Only the newest turn can be answered another way; an older one's buttons go when a new turn starts. */
  function retireImageRedo() {
    Array.prototype.slice.call(chat.querySelectorAll('.image-redo')).forEach(function (n) { n.remove(); });
  }

  /** The user's bubble a turn answers: the nearest one above it. */
  function askedTurnOf(turn) {
    var turns = chat.children;
    for (var i = Array.prototype.indexOf.call(turns, turn) - 1; i >= 0; i--)
      if (/(^|\s)me(\s|$)/.test(turns[i].className)) return turns[i];
    return null;
  }

  /**
   * Answer the newest request again, read the way the user just chose: the same words,
   * with imageIntent and imageSource, IN PLACE of the turn that read it differently -- the
   * history loses that turn, so the host's saved copy does too, and the picture it made is
   * no longer offered to later turns. Works while that turn is still drawing: the host
   * stops a conversation's running turn when it is sent the next one.
   */
  function redoImageTurn(view, intent, source) {
    var live = state.generating && state.liveView === view;
    if ((state.generating && !live) || state.maskEditing || !state.model) return;
    // Only an image model reads imageIntent; another one would answer the words as prose in
    // place of the picture. Its buttons go too (as on a model change, see paintModel).
    if (!makesImages()) { retireImageRedo(); return; }
    // As a send does: the picture is made with the plug-ins being chosen, once they are.
    if (loraChoice !== null) { notice(t('page.send.waitForLoras')); return; }
    var at = state.history.length - 1;
    if (!live) {
      // A finished turn is replaced along with its request. One that failed or was stopped
      // left nothing in the history, so its request is still the newest message there --
      // and the other reading is what the user is most likely to want then.
      if (view.entry) {
        if (state.history[at] !== view.entry) return;
        at--;
      } else if (!view.request || state.history[at] !== view.request) {
        return;
      }
    }
    var request = state.history[at];
    if (!request || request.role !== 'user') return;
    var asked = askedTurnOf(view.turn);
    if (live) detach();
    var msg = Object.assign({}, request, { imageIntent: intent });
    if (source) msg.imageSource = source; else delete msg.imageSource;
    state.history.splice(at);
    state.history.push(msg);
    view.turn.remove();
    retireImageRedo();
    if (asked) asked.entry = msg;
    stream(chatBody(), { text: msg.content, attachments: [], message: msg, turn: asked });
  }

  function imageActions(bubble, picture, resultUrl, entry, request) {
    if (bubble.querySelector('.image-edit-actions')) return;
    var actions = el('div', 'image-edit-actions');
    // What the picture was made from, as the host recorded it. A picture saved before it
    // recorded that was made from the request before it, as it is read here then.
    var recorded = entry && Array.isArray(entry.imageSources);
    var sources = recorded ? entry.imageSources : (request && request.stillImagePaths) || [];
    var source = sources[0];
    // The request's own photos are restored with their chips, selection and words; a picture
    // from elsewhere in the chat is attached as it is, with the words it was changed with.
    var fromRequest = !recorded || !!(request && request.stillImagePaths && request.stillImagePaths[0] === source);
    if (source) {
      var originalUrl = sourceUrlOf(source, request);
      var original = false;
      var compare = el('button', 'filechip', t('page.image.compareOriginal')); compare.type = 'button';
      compare.setAttribute('aria-pressed', 'false');
      compare.addEventListener('click', function () {
        original = !original; picture.src = original ? originalUrl : resultUrl;
        picture.alt = original ? t('page.image.originalAlt') : t('page.image.generatedAlt');
        compare.textContent = original ? t('page.image.showResult') : t('page.image.compareOriginal');
        compare.setAttribute('aria-pressed', String(original));
      });
      actions.appendChild(compare);
    }
    var again = el('button', 'filechip', source ? t('page.image.editAgain') : t('page.image.edit')); again.type = 'button';
    again.addEventListener('click', function () {
      if (state.generating || state.maskEditing || pendingUploadCount || state.attachments.length || text.value.trim()) {
        notice(t('page.image.draftInTheWay')); return;
      }
      if (source && fromRequest) {
        var saved = request.attachments || [];
        state.attachments = saved.map(function (a) { return Object.assign({}, a); });
        request.stillImagePaths.forEach(function (path) {
          if (!state.attachments.some(function (a) { return a.file === path && a.mediaType === 'image'; }))
            state.attachments.push({ file: path, fileName: path, mediaType: 'image' });
        });
        var target = state.attachments.filter(function (a) { return a.file === source && a.mediaType === 'image'; })[0];
        promoteImageSource(target);
        // Top-level fields record what this turn actually applied. Older saved
        // chips may also contain dormant selections that must not become active.
        state.attachments.forEach(clearImageSelection);
        applySelection(target, request);
        text.value = request.content || '';
      } else if (source) {
        // A picture from elsewhere in the chat -- one the model made, or a photo attached
        // earlier -- with the selection and the words this one was made with.
        state.attachments = sources.map(function (name) {
          var chip = attachmentNamed(name, request);
          return chip ? Object.assign({}, chip)
            : { file: name, fileName: GENERATED_IMAGE, mediaType: 'image', url: uploadUrl(name) };
        });
        state.attachments.forEach(clearImageSelection);
        applySelection(state.attachments[0], entry.imageMask);
        text.value = entry.imagePrompt || '';
      } else {
        state.attachments = [{ file: uploadName(resultUrl), fileName: GENERATED_IMAGE, mediaType: 'image', url: resultUrl }];
      }
      autoGrow(); paintChips(); text.focus();
    });
    actions.appendChild(again);
    // Keep the finished file's URL even while Compare original changes the preview.
    // Browsers can download this same-origin link; the app's WebView needs a native
    // save/share picker, since it has no browser download manager.
    var download = el('a', 'filechip image-download', t('page.image.download'));
    download.href = resultUrl;
    download.download = uploadName(resultUrl);
    download.addEventListener('click', function (ev) {
      if (!state.native || ev.defaultPrevented || ev.button) return;
      ev.preventDefault();
      post('/api/agent/events', { type: 'save-image', url: resultUrl, name: download.download })
        .catch(function (error) {
          notice(t('page.image.downloadFailed', { error: (error && error.message) || error }), 'error');
        });
    });
    actions.appendChild(download);
    bubble.appendChild(actions);
  }

  /** Make the selection a turn applied (a request's or a picture's record) active on its photo again. */
  function applySelection(target, from) {
    if (!target || !from || !from.maskPath) return;
    target._maskActive = true;
    target.maskPath = from.maskPath;
    target.maskMode = from.maskMode || 'grayscale';
    target.maskFeather = from.maskFeather || 0;
    target.maskCrop = !!from.maskCrop;
    target.maskInvert = !!from.maskInvert;
    if (typeof from.maskCropPadding === 'number') target.maskCropPadding = from.maskCropPadding;
    setSelectionTransparency(target, from);
  }

  function selectImageArea(attachment) {
    if (state.maskEditing || state.generating) return;
    var unavailable = imageSelectionUnavailable(attachment);
    if (unavailable) { notice(unavailable, 'error'); return; }
    if (!window.TensorSharpMaskEditor) { notice(t('page.imageSelection.editorUnavailable'), 'error'); return; }
    state.maskEditing = true; paintChips();
    var conversation = state.conversation;
    window.TensorSharpMaskEditor.open({
      sourceUrl: editImageOf(attachment), maskUrl: attachment.maskPath ? uploadUrl(attachment.maskPath) : null,
      maskMode: attachment.maskMode || 'grayscale',
      maskInvert: !!attachment.maskInvert,
      maskFeather: attachment.maskFeather || 0, maskCrop: !!attachment.maskCrop,
      maskPreserveSourceAlpha: !!attachment.maskPreserveSourceAlpha,
      maskForegroundMattePath: attachment.maskForegroundMattePath || null,
    }).then(function (selection) {
      if (!selection || state.conversation !== conversation || state.attachments.indexOf(attachment) < 0) return;
      if (selection.remove) {
        clearImageSelection(attachment); return;
      }
      function upload(blob, name) {
        var form = new FormData(); form.append('file', blob, name);
        return fetch('/api/upload', { method: 'POST', body: form }).then(function (response) {
          return response.json().then(function (data) {
            var uploaded = data && data.files ? data.files[0] : data;
            if (!response.ok || !uploaded || !uploaded.ok || !uploaded.file)
              throw new Error((data && data.error) || t('page.imageSelection.uploadFailed'));
            return uploaded.file;
          });
        });
      }
      // A new matte is uploaded with the selection; none chosen keeps the saved one.
      var matte = selection.transparency === 'matte' ? attachment.maskForegroundMattePath || null : null;
      return upload(selection.blob, 'selection.png').then(function (maskPath) {
        if (selection.transparency !== 'matte' || !selection.matteFile) return [maskPath, matte];
        return upload(selection.matteFile, 'matte.png').then(function (mattePath) { return [maskPath, mattePath]; });
      }).then(function (files) {
        if (state.conversation !== conversation || state.attachments.indexOf(attachment) < 0) return;
        attachment.maskPath = files[0]; attachment.maskMode = 'grayscale';
        delete attachment.maskInvert;
        attachment.maskFeather = selection.maskFeather; attachment.maskCrop = selection.maskCrop;
        setSelectionTransparency(attachment, { maskPreserveSourceAlpha: selection.transparency === 'preserve',
          maskForegroundMattePath: files[1] });
        state.attachments.forEach(function (a) {
          if (a.mediaType === 'image') a._maskActive = a === attachment;
        });
        // Commit the source change only after the new mask (and matte) uploaded. Cancel
        // and failure leave the previous source, draft and selections untouched.
        promoteImageSource(attachment);
      });
    }).catch(function (error) { notice(t('page.imageSelection.failed', { error: (error && error.message) || error }), 'error'); })
      .finally(function () { state.maskEditing = false; paintChips(); });
  }

  function videoImageConditions(attachments, frames) {
    var images = attachments.filter(function (a) { return a.mediaType === 'image'; });
    if (!images.some(function (a) { return typeof a.videoFrameIndex === 'number' || typeof a.videoStrength === 'number'; })) return null;
    return images.map(function (a, index) { return {
      imagePath: a.file,
      frameIndex: typeof a.videoFrameIndex === 'number' ? a.videoFrameIndex
        : images.length < 2 ? 0 : Math.round(index * (frames - 1) / (images.length - 1)),
      strength: typeof a.videoStrength === 'number' ? a.videoStrength : 1
    }; });
  }

  function videoKeyframeControls(attachment, index, count) {
    var frames = state.video.clipFrames || state.video.defaultPreviewFrames || 17;
    var automatic = count < 2 ? 0 : Math.round(index * (frames - 1) / (count - 1));
    var controls = el('div', 'video-keyframe-controls');
    var frame = el('select', 'video-frame-position'); frame.setAttribute('aria-label', t('page.chips.framePosition'));
    [['auto', t('page.chips.autoFrame', { frame: automatic })], ['0', t('page.chips.firstFrame')],
      ['-1', t('page.chips.lastFrame')], ['custom', t('page.chips.frameNumber')]].forEach(function (pair) {
      var option = el('option', null, pair[1]); option.value = pair[0]; frame.appendChild(option);
    });
    frame.value = attachment.videoFrameIndex === -1 ? '-1' : attachment.videoFrameIndex === 0 ? '0'
      : Number.isInteger(attachment.videoFrameIndex) ? 'custom' : 'auto';
    frame.disabled = state.generating || state.visionChecking;
    var number = el('input', 'video-frame-number'); number.type = 'number'; number.min = '0'; number.max = String(frames - 1); number.step = '1';
    number.value = String(attachment.videoFrameIndex >= 0 ? attachment.videoFrameIndex : automatic);
    number.hidden = frame.value !== 'custom'; number.disabled = frame.disabled;
    number.setAttribute('aria-label', t('page.chips.frameNumber'));
    frame.addEventListener('change', function () {
      number.hidden = frame.value !== 'custom';
      if (frame.value === 'auto') delete attachment.videoFrameIndex;
      else attachment.videoFrameIndex = frame.value === 'custom' ? Number(number.value) : Number(frame.value);
    });
    number.addEventListener('change', function () { attachment.videoFrameIndex = Number(number.value); });
    var strength = el('input', 'video-frame-strength'); strength.type = 'number'; strength.min = '0'; strength.max = '1'; strength.step = '.05';
    strength.value = String(attachment.videoStrength == null ? 1 : attachment.videoStrength); strength.disabled = frame.disabled;
    strength.setAttribute('aria-label', t('page.chips.frameStrength'));
    strength.addEventListener('change', function () { attachment.videoStrength = Number(strength.value); });
    var label = el('label', null, t('page.chips.frameStrength') + ' '); label.appendChild(strength);
    controls.appendChild(frame); controls.appendChild(number); controls.appendChild(label); return controls;
  }

  function paintChips() {
    var box = $('chips');
    box.innerHTML = '';
    appliedShareOrder.forEach(function (id) {
      if (!appliedShareIds[id]) return;
      var parts = appliedShareParts[id] || {};
      var shared = el('div', 'chip shared');
      shared.appendChild(el('span', 'ic', '↗'));
      shared.appendChild(el('span', 'nm', parts.title || t('page.chips.shared')));
      var remove = el('button', 'x', '✕');
      remove.setAttribute('aria-label', t('page.chips.removeShared'));
      remove.disabled = state.generating || state.visionChecking || shareDiscarding;
      remove.addEventListener('click', function () { discardAppliedShare(id, remove); });
      shared.appendChild(remove);
      box.appendChild(shared);
    });
    var imageIndex = 0;
    var imageCount = state.attachments.filter(function (a) { return a.mediaType === 'image'; }).length;
    if (imageCount && takesClipLength(state.video) && !state.video.referenceMode) {
      var lengthLabel = el('label', 'video-keyframe-controls', t('page.chips.clipLength') + ' ');
      var lengthChoice = el('select', 'video-clip-length'); lengthChoice.setAttribute('aria-label', t('page.chips.clipLength'));
      var lengths = state.video.family === 'minimax-h3'
        ? [[22, t('page.chips.previewLength')], [39, '1.6 s'], [56, '2.3 s'], [107, '4.5 s']]
        : [[17, t('page.chips.previewLength')], [33, '1.4 s'], [97, '4 s'], [121, '5 s']];
      lengths.forEach(function (pair) {
        var option = el('option', null, pair[1]); option.value = String(pair[0]); lengthChoice.appendChild(option);
      });
      lengthChoice.value = String(state.video.clipFrames || state.video.defaultPreviewFrames || 17);
      lengthChoice.disabled = state.generating || state.visionChecking;
      lengthChoice.addEventListener('change', function () { state.video.clipFrames = Number(lengthChoice.value); paintChips(); });
      lengthLabel.appendChild(lengthChoice); box.appendChild(lengthLabel);
    }
    if (imageCount && state.video && state.video.supportsImageConditioning && state.video.supportsReferenceConditioning) {
      var label = el('label', 'video-keyframe-controls', t('page.chips.guidanceMode') + ' ');
      var choice = el('select', 'video-guidance-mode'); choice.setAttribute('aria-label', t('page.chips.guidanceMode'));
      choice.disabled = state.generating || state.visionChecking;
      var h3Modes = state.video.family === 'minimax-h3';
      [['keyframes', h3Modes ? t('page.chips.firstLastFrames') : t('page.chips.temporalGuides')],
        ['ref', h3Modes ? t('page.chips.referenceMode') : t('page.chips.identityGuides')]].forEach(function (pair) {
        var option = el('option', null, pair[1]); option.value = pair[0]; choice.appendChild(option);
      });
      choice.value = state.video.referenceMode ? 'ref' : 'keyframes';
      choice.addEventListener('change', function () { state.video.referenceMode = choice.value === 'ref'; paintComposerHint(); paintChips(); });
      label.appendChild(choice); box.appendChild(label);
      if (state.video.referenceMode) box.appendChild(el('div', 'video-reference-help', t('page.composer.videoWithIdentityReferences')));
    }
    state.attachments.forEach(function (a, i) {
      var c = el('div', 'chip'), name = shownName(a) || a.file;
      if (a.mediaType === 'image') {
        var img = document.createElement('img'); img.src = previewOf(a); c.appendChild(img);
        // Preparing a selection needs no model. Keep the control discoverable while
        // Qwen is loading or another model is selected; Send checks compatibility.
        var ordinal = imageIndex++, active = ordinal === 0;
        c.classList.add('editable-image');
        var keyframe = state.video && state.video.supportsImageConditioning && !state.video.referenceMode
          || state.video && state.video.supportsKeyframeConditioning;
        if (keyframe && !state.video.referenceMode) c.appendChild(videoKeyframeControls(a, ordinal, imageCount));
        else if (keyframe) { /* Identity sheets do not have temporal frame controls. */ }
        else {
        var select = el('button', 'filechip mask-select', a.maskPath ? t('page.chips.selectionSaved') : t('page.chips.selectArea'));
        select.type = 'button'; select.disabled = state.generating || state.visionChecking || state.maskEditing;
        select.setAttribute('aria-label', a.maskPath
          ? t('page.chips.adjustSelectionFor', { name: name })
          : t('page.chips.selectAreaIn', { name: name }));
        select.addEventListener('click', function () { selectImageArea(a); }); c.appendChild(select);
        }
        var details = el('span', 'image-details');
        details.appendChild(el('span', active ? 'image-edit-source' : 'image-reference',
          keyframe ? t(state.video.referenceMode ? 'page.chips.reference' : 'page.chips.keyframe')
            : active ? t('page.chips.editingTarget') : t('page.chips.reference')));
        details.appendChild(el('span', 'nm', name));
        c.appendChild(details);
      } else {
        c.appendChild(el('span', 'ic', a.mediaType === 'video' ? '🎬' : a.mediaType === 'audio' ? '🎧' : '📄'));
      }
      if (a.mediaType !== 'image') c.appendChild(el('span', 'nm', name));
      var x = el('button', 'x', '✕');
      x.type = 'button'; x.setAttribute('aria-label', t('page.chips.remove', { name: name }));
      x.disabled = state.visionChecking || shareDiscarding || state.maskEditing;
      x.addEventListener('click', function () {
        if (a === imageSource(state.attachments)) {
          // Saved reference selections stay available in Adjust, but removing the
          // target must not silently turn one of them into the next requested edit.
          deactivateImageSelections();
        }
        state.attachments.splice(i, 1); paintChips();
      });
      c.appendChild(x);
      box.appendChild(c);
    });
    var source = imageSource(state.attachments);
    if (!makesImages() && hasActiveImageSelection(source)) {
      var hint = el('div', 'image-selection-hint');
      hint.appendChild(el('span', null, t('page.chips.selectionNeedsQwen')));
      var models = el('button', 'notice-action', t('page.action.openModels')); models.type = 'button';
      models.addEventListener('click', function () { openRoute('models'); });
      hint.appendChild(models); box.appendChild(hint);
    }
    paintSend();
  }

  var uploadQueue = Promise.resolve();
  var pendingUploadCount = 0;

  function upload(files) {
    if (!files.length) return Promise.resolve();
    var fd = new FormData();
    files.forEach(function (file) { fd.append('file', file, file.name); });
    return fetch('/api/upload', { method: 'POST', body: fd })
      .then(function (r) {
        return r.json().then(function (data) {
          if (!r.ok || !data || !data.ok) throw new Error((data && data.error) || t('page.upload.failed'));
          return data;
        });
      })
      .then(function (data) {
        var uploaded = Array.isArray(data.files) ? data.files : [data];
        if (uploaded.length !== files.length || uploaded.some(function (a) { return !a || !a.ok || !a.file; })) {
          throw new Error(t('page.upload.incomplete'));
        }
        // The server returns multipart order, including mixed media and documents.
        Array.prototype.push.apply(state.attachments, uploaded);
        paintChips();
        uploaded.forEach(function (a) { if (a.warning) notice(a.warning); });
      })
      .catch(function (e) { notice(t('page.upload.error', { error: (e && e.message) || e }), 'error'); });
  }

  $('file-input').addEventListener('change', function (e) {
    var files = Array.prototype.slice.call(e.target.files || []);
    e.target.value = '';
    if (!files.length) return;
    pendingUploadCount++;
    uploadQueue = uploadQueue.then(function () { return upload(files); })
      .finally(function () { pendingUploadCount--; });
    return uploadQueue;
  });

  // ---- sheets --------------------------------------------------------------
  function openSheet(id) { $('sheet-bg').classList.add('on'); $(id).classList.add('on'); }
  function closeSheets() {
    $('sheet-bg').classList.remove('on');
    var closingLoras = $('lora-sheet').classList.contains('on');
    ['attach-sheet', 'skills-sheet', 'model-sheet', 'nav-sheet', 'skill-sheet', 'skill-add-sheet', 'lora-sheet', 'knowledge-sheet', 'mcp-sheet', 'mcp-edit-sheet'].forEach(function (s) { $(s).classList.remove('on'); });
    $('lora-sheet').hidden = true;
    if (loraPoll) { clearInterval(loraPoll); loraPoll = null; }
    if (closingLoras && loraReturnFocus) { loraReturnFocus.focus(); loraReturnFocus = null; }
  }
  $('sheet-bg').addEventListener('click', closeSheets);

  // Requirement 6: one "+" opens a list, instead of four buttons on a row.
  $('plus').addEventListener('click', function () { openSheet('attach-sheet'); });
  document.querySelectorAll('#attach-sheet .opt').forEach(function (b) {
    b.addEventListener('click', function () {
      var kind = b.getAttribute('data-pick');
      closeSheets();
      // The native side owns the camera, the library and the document picker;
      // the file input is the fallback when the page is open in a browser.
      // The app owns the camera, the library and the document picker. It is asked
      // over the same loopback transport everything else uses, so this file needs no
      // iOS-specific object; MainPage.OnPageEvent turns it into a native picker.
      if (state.native) { post('/api/agent/events', { type: 'pick', what: kind }); return; }
      var input = $('file-input');
      input.setAttribute('accept',
        kind === 'photo' ? 'image/*' : kind === 'video' ? 'video/*' : kind === 'camera' ? 'image/*' : '*/*');
      if (kind === 'camera') input.setAttribute('capture', 'environment'); else input.removeAttribute('capture');
      input.click();
    });
  });

  // ---- the menu ------------------------------------------------------------
  //
  // A drawer from the LEFT edge, not a sheet from the bottom, and it carries the saved
  // chats themselves rather than a row that leads to them. Both changes are the same
  // observation: this is the app's main menu, the thing reached most often through it
  // is a chat the user has already had, and a bottom sheet that fits five rows can
  // only ever offer the word "Chats" -- one more tap, and a whole screen, in front of
  // the one thing being looked for. A left drawer is full height, so the list fits.
  $('menu').addEventListener('click', function () {
    openSheet('nav-sheet');
    // Painted from what is already known so the drawer is never empty for a frame,
    // then again from the store, because a chat may have been renamed or deleted on
    // the native Chats page since.
    paintNavChats();
    loadConversations().then(paintNavChats);
  });

  $('nav-new').addEventListener('click', function () {
    closeSheets();
    openConversation(null);
  });

  function paintNavChats() {
    var box = $('nav-chats');
    if (!box) return;
    box.innerHTML = '';
    if (!state.conversations.length) {
      box.appendChild(el('div', 'navempty', t('page.nav.empty')));
      return;
    }
    state.conversations.forEach(function (c) {
      var row = el('button', 'navchat' + (c.id === state.conversation ? ' on' : ''));
      row.type = 'button';
      row.appendChild(el('span', 'nm', c.title || t('page.nav.untitled')));
      row.appendChild(el('span', 'ds', when(c.updatedAt) + ' · ' + tn('page.nav.messages', c.messageCount || 0)));
      row.addEventListener('click', function () {
        closeSheets();
        if (c.id === state.conversation) return;
        openConversation(c.id).then(function () { paintNavChats(); });
      });
      box.appendChild(row);
    });
  }

  // Dates in the interface's language. English keeps the WebView's own locale, which
  // carries the region too (a 24-hour clock, the day before the month).
  var DATES = LANG === 'en' ? [] : LANG;
  /** A date a person reads at a glance: a time today, a day this week, a date before that. */
  function when(iso) {
    var d = new Date(iso);
    if (isNaN(d.getTime())) return '';
    var now = new Date();
    var sameDay = d.toDateString() === now.toDateString();
    if (sameDay) return d.toLocaleTimeString(DATES, { hour: 'numeric', minute: '2-digit' });
    if (now - d < 6 * 24 * 3600 * 1000) return d.toLocaleDateString(DATES, { weekday: 'short' });
    return d.toLocaleDateString(DATES, { month: 'short', day: 'numeric' });
  }

  document.querySelectorAll('#nav-sheet .opt').forEach(function (b) {
    b.addEventListener('click', function () {
      closeSheets();
      // Two kinds of menu item: the app's native routes, and this page's own sheets.
      // Skills is the second kind — it is a list this page already holds, and sending
      // it through the shell would mean registering a native page to show it.
      var sheet = b.getAttribute('data-sheet');
      if (sheet) {
        // Open it, THEN fill it. Waiting on /api/skills first meant a tap on Skills
        // closed the drawer and showed nothing at all while the request was in flight
        // -- and the loopback server shares this process with the engine, so a turn
        // that is generating is exactly when that request is slow. A failure used to
        // leave the sheet closed for good, with nothing said.
        openSheet(sheet);
        if (sheet === 'skills-sheet') {
          skillsError('');
          loadSkills().catch(function (e) {
            skillsError(t('page.nav.skillsFailed', { error: (e && e.message) || e }));
          });
        }
        if (sheet === 'knowledge-sheet') loadKnowledge().catch(knowledgeFailure);
        if (sheet === 'mcp-sheet') {
          mcpConfirm = null;
          mcpError('');
          loadMcp().catch(function (e) { mcpError(t('page.mcp.loadFailed', { error: (e && e.message) || e })); });
        }
        return;
      }
      openRoute(b.getAttribute('data-route'));
    });
  });

  // One sentence per screen, so each can be named in the interface's language rather
  // than by its route; a route without one is shown as it is.
  var ROUTE_FAILED = {
    sessions: 'page.route.openFailed.sessions',
    models: 'page.route.openFailed.models',
    settings: 'page.route.openFailed.settings',
    about: 'page.route.openFailed.about',
  };
  /**
   * Ask the app for one of its own screens.
   *
   * <para>Every failure here used to look the same as a tap that never landed: the
   * drawer had already closed, the request was fired and forgotten, and the user was
   * looking at the chat. Saying so is most of the fix -- a menu that admits it could
   * not open something is one the user can retry deliberately, instead of tapping
   * again into a race.</para>
   */
  function openRoute(route) {
    if (!route) return;
    post('/api/agent/events', { type: 'open-route', route: route })
      .catch(function (e) {
        var error = (e && e.message) || e;
        notice(Object.prototype.hasOwnProperty.call(ROUTE_FAILED, route)
          ? t(ROUTE_FAILED[route], { error: error })
          : t('page.route.openFailed.unlisted', { route: route, error: error }), 'error');
      });
  }

  modelBtn.addEventListener('click', function () {
    var info = $('model-info');
    info.innerHTML = '';
    info.appendChild(el('div', 'skillrow',
      state.model ? (pretty(state.model) + ' · ' + (state.arch || '?') + ' · ' + (state.backend || '')) : t('page.modelSheet.none')));
    paintLoraAccess();
    if (state.model && takesLoras()) loadLoras(true).catch(function () {});
    openSheet('model-sheet');
  });

  // ---- LoRA plug-ins (an image or video model) ------------------------------
  //
  // The plug-ins the host offers for the image or video model (WebUiRoutes.MapLoras): what
  // is downloaded, what is on, and how strongly. A change is saved, and the host applies it
  // to the next picture or clip, so one being made keeps the plug-ins it started with. A
  // video model is offered speed plug-ins only, and the sheet says so in a clip's words.
  var loraPoll = null;
  var loraModelVersion = 0;
  var loraReturnFocus = null;
  function supportsLoras(d) {
    return !!(state.model && takesLoras() && d && d.supportsLoras === true
      && (!d.loadedModelFile || d.loadedModelFile === state.model) && d.loras && d.loras.length);
  }
  function paintLoraAccess() {
    var d = state.loras, supported = supportsLoras(d), video = makesVideo();
    $('composer-loras').style.display = supported ? '' : 'none';
    $('open-loras').style.display = supported ? '' : 'none';
    var selected = ((d && d.loras) || []).filter(function (l) { return l.chosen; }).map(function (l) { return l.name; });
    var summary = selected.length ? selected.join(' + ') : video ? t('page.lora.chooseSpeed') : t('page.lora.choose');
    $('composer-loras-hint').textContent = summary;
    $('loras-hint').textContent = selected.length ? summary
      : video ? t('page.modelSheet.lorasHintVideo') : t('page.modelSheet.lorasHint');
    $('lora-hint').textContent = video ? t('page.lora.hintVideo') : t('markup.loras.hint');
    if (!supported && $('lora-sheet').classList.contains('on')) closeSheets();
  }
  // The choice last sent, until the host answers it: a second change made before then
  // builds on it rather than on the list painted before the first. Saves go one at a
  // time, in the order they were made, because each one replaces the whole choice; a
  // list read before the latest save was sent is not painted over its answer.
  var loraChoice = null;
  var loraQueue = Promise.resolve();
  var loraSeq = 0;
  var loraShape = '';
  var loraPct = {};
  function loraSize(bytes) {
    var mb = (Number(bytes) || 0) / 1e6;
    return mb >= 1000 ? t('page.lora.gigabytes', { size: oneDecimal(mb / 1000) })
      : t('page.lora.megabytes', { size: Math.round(mb) });
  }
  /** One decimal place: toFixed's digits, with the interface language's decimal mark. */
  function oneDecimal(n) {
    var s = n.toFixed(1), mark = '.';
    try { mark = (1.5).toLocaleString(LANG).charAt(1); } catch (e) {}
    return mark === '.' ? s : s.replace('.', mark);
  }
  function chosenLoras(d) {
    return ((d && d.chosen) || []).map(function (c) { return { id: c.id, strength: c.strength }; });
  }
  function currentLoras() {
    return loraChoice ? loraChoice.slice() : chosenLoras(state.loras);
  }
  // The host checks every change (one speed plug-in, downloaded, a known strength) and
  // says why it refused, which post() would reduce to a status code.
  function loraJson(r) {
    return r.json().then(function (d) {
      if (!r.ok) throw new Error((d && d.error) || ('HTTP ' + r.status));
      return d;
    });
  }
  // Said in the sheet, beside the switch that flipped back: a notice would land in the
  // chat underneath it, where nobody looks while the sheet is open.
  function loraError(message) {
    var line = $('lora-error');
    var inSheet = !!message && $('lora-sheet').classList.contains('on');
    line.textContent = inSheet ? message : '';
    line.style.display = inSheet ? '' : 'none';
    // The sheet scrolls, and the row the user just changed may be far below the line.
    if (inSheet && typeof line.scrollIntoView === 'function') line.scrollIntoView({ block: 'nearest' });
    if (message && !inSheet) notice(message, 'error');
  }
  function loadLoras(tick) {
    var seq = loraSeq, version = loraModelVersion;
    return fetchTimed('/api/agent/loras', 10000).then(loraJson).then(function (d) {
      if (version !== loraModelVersion || seq !== loraSeq || loraChoice) return state.loras;
      return paintLoras(d, tick);
    });
  }
  // One change at a time, after those before it. `send` returns the host's answer: the
  // sheet as it now is. Every answer is kept as the latest the host said, and only the
  // latest change's is painted. `failed` words a refusal, or is null to show it as is.
  function queueLoras(send, failed, isSave) {
    var seq = ++loraSeq, version = loraModelVersion;
    loraQueue = loraQueue.then(function () {
      return send().then(function (d) {
        if (version !== loraModelVersion) return finishPreviousModelChoice(seq);
        state.loras = d;
        if (seq !== loraSeq) return;
        loraChoice = null;
        paintLoras(d);
      }, function (e) {
        if (version !== loraModelVersion) return finishPreviousModelChoice(seq);
        var reason = (e && e.message) || e;
        var why = failed ? failed(reason) : String(reason);
        if (seq !== loraSeq) {
          // A later save resends the whole choice and answers for it, so an earlier
          // save's failure says nothing the user can act on; a removal's does.
          if (!isSave) loraError(why);
          return;
        }
        loraError(why);
        loraChoice = null;
        // The switches back where the host last had them, without waiting on another
        // request, and then a fresh list.
        if (state.loras) paintLoras(state.loras);
        return loadLoras();
      }).catch(function () { /* the list stays as it was painted */ });
    });
    return loraQueue;
  }
  // A model switch can happen while the old model's choice is still saving. Its
  // response must not repaint that model, but the new model needs a fresh capability
  // read once the last queued choice has settled.
  function finishPreviousModelChoice(seq) {
    if (seq !== loraSeq) return;
    loraChoice = null;
    if (state.model && takesLoras()) return loadLoras();
  }
  function saveLoras(list) {
    loraChoice = list;
    return queueLoras(function () {
      return fetch('/api/agent/loras/choice', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ loras: list }),
      }).then(loraJson).then(function (value) { modelChanged(); return value; });
    }, null, true);
  }
  function toggleLora(l, on) {
    loraError('');
    var d = state.loras || {};
    var list = currentLoras().filter(function (c) { return c.id !== l.id; });
    if (on) {
      // One speed plug-in per model at a time: two step schedules cannot both apply. Another
      // model's speed plug-in (chosen while it was loaded) stays on for that model's work.
      if (l.kind === 'Speed') {
        var speeds = ((d.loras) || []).filter(function (x) { return x.kind === 'Speed' && x.baseModel === l.baseModel; })
          .map(function (x) { return x.id; });
        list = list.filter(function (c) { return speeds.indexOf(c.id) < 0; });
      }
      list.push({ id: l.id, strength: l.defaultStrength });
    }
    return saveLoras(list);
  }
  function setLoraStrength(l, value) {
    loraError('');
    return saveLoras(currentLoras().map(function (c) {
      return c.id === l.id ? { id: c.id, strength: value } : c;
    }));
  }
  function downloadLora(l) {
    loraError('');
    return fetch('/api/agent/loras/' + encodeURIComponent(l.id) + '/download', { method: 'POST' })
      .then(function (r) {
        // A refusal says why (a plug-in under its base model's license, not yet accepted: 409).
        if (!r.ok) return loraJson(r);
        // The download belongs to the app, not to this request: the stream is only a
        // window on it, so the page closes it and follows the job through the list.
        if (r.body && r.body.cancel) r.body.cancel().catch(function () {});
        return loadLoras();
      })
      .catch(function (e) { loraError(t('page.lora.downloadFailed', { error: (e && e.message) || e })); });
  }
  // Removing a plug-in also turns it off, so it is a change like any other: one made
  // before the host answers builds on the choice without it, or it would send it back.
  function removeLora(l) {
    loraError('');
    loraChoice = currentLoras().filter(function (c) { return c.id !== l.id; });
    return queueLoras(function () {
      return fetch('/api/agent/loras/' + encodeURIComponent(l.id), { method: 'DELETE' })
        .then(loraJson)
        .then(function (d) { notice(t('page.lora.removed', { name: l.name })); return d; });
    }, function (reason) { return t('page.lora.removeFailed', { name: l.name, error: reason }); }, false);
  }
  function loraSwitch(l) {
    var sw = el('label', 'switch');
    var box = el('input');
    box.type = 'checkbox';
    box.setAttribute('aria-label', t('page.lora.use', { name: l.name }));
    box.checked = !!l.chosen;
    box.addEventListener('change', function () { toggleLora(l, box.checked); });
    sw.appendChild(box);
    sw.appendChild(el('span', 'track'));
    return sw;
  }
  function loraPercent(l) {
    var dl = l.download;
    return t('page.lora.percent', { percent: Math.round(((dl && dl.progress && dl.progress.fraction) || 0) * 100) });
  }
  // What a row shows apart from a running download's percentage.
  function loraShapeOf(d) {
    return JSON.stringify(((d && d.loras) || []).map(function (l) {
      var dl = l.download || {};
      return [l.id, l.state, !!l.chosen, l.strength, (l.installedBytes || 0) > 0, !!dl.running, dl.state || '', dl.error || ''];
    }));
  }
  function paintLoras(d, tick) {
    if (d && d.loadedModelFile && d.loadedModelFile !== state.model) return state.loras;
    state.loras = d;
    paintLoraAccess();
    var list = $('lora-list');
    list.setAttribute('aria-busy', 'false');
    $('lora-context').textContent = d && d.loadedModelName ? t('page.lora.compatible', { model: d.loadedModelName }) : '';
    var query = String($('lora-search').value || '').trim().toLocaleLowerCase();
    var loras = ((d && d.loras) || []).filter(function (l) {
      return !query || [l.name, l.purpose, l.trigger || '', l.kind].join(' ').toLocaleLowerCase().indexOf(query) >= 0;
    });
    var running = ((d && d.loras) || []).some(function (l) { return l.download && l.download.running; });
    var shape = query + loraShapeOf(d);
    // A poll while a download runs moves only its percentage. The rows stay, so a
    // strength being dragged or a button being pressed is not replaced under the finger.
    if (tick && shape === loraShape && list.children.length) {
      loras.forEach(function (l) { if (loraPct[l.id]) loraPct[l.id].textContent = loraPercent(l); });
      return d;
    }
    loraShape = shape;
    loraPct = {};
    list.innerHTML = '';
    if (!loras.length) list.appendChild(el('div', 'notice', t(query ? 'page.lora.noMatches' : 'page.lora.none')));
    loras.forEach(function (l) {
      var row = el('div', 'skillrow lorarow');
      row.setAttribute('data-lora', l.id);
      var meta = el('div', 'meta');
      meta.appendChild(el('div', 'nm', (l.chosen ? '● ' : '') + l.name + (l.kind === 'Speed' && l.steps ? ' · ' + tn('page.lora.steps', l.steps) : '')));
      meta.appendChild(el('div', 'ds', l.trigger
        ? t('page.lora.purposeWithTrigger', { purpose: l.purpose, trigger: l.trigger })
        : l.purpose));
      var kind = l.kind === 'Speed' ? t('page.lora.kind.speed')
        : l.kind === 'Edit' ? t('page.lora.kind.edit') : t('page.lora.kind.style');
      // Its task works only on the model's own steps, so a speed plug-in sits out its edits.
      if (l.needsModelSteps) kind += ' · ' + t('page.lora.keepsModelSteps');
      meta.appendChild(el('div', 'lic', kind + ' · ' + loraSize(l.totalBytes) + ' · ' + l.license));
      row.appendChild(meta);
      var act = el('div', 'act');
      var dl = l.download;
      if (dl && dl.running) {
        var pct = el('span', 'pct', loraPercent(l));
        loraPct[l.id] = pct;
        act.appendChild(pct);
        var stop = el('button', 'mini', t('page.lora.stop'));
        stop.addEventListener('click', function () {
          post('/api/agent/loras/' + encodeURIComponent(l.id) + '/download/cancel', {}).then(function () { return loadLoras(); })
            .catch(function (e) { loraError(t('page.lora.stopFailed', { error: (e && e.message) || e })); });
        });
        act.appendChild(stop);
      } else if (l.state !== 'Installed') {
        // Turned on, but its files are gone: the next picture is refused until it is
        // downloaded again or turned off, so both are offered here.
        if (l.chosen) act.appendChild(loraSwitch(l));
        var get = el('button', 'mini', t('page.lora.download'));
        get.addEventListener('click', function () { downloadLora(l); });
        act.appendChild(get);
        // A stopped download's part files are the user's to reclaim without finishing it.
        if ((l.installedBytes || 0) > 0) {
          var drop = el('button', 'mini quiet', t('page.lora.remove'));
          drop.addEventListener('click', function () { removeLora(l); });
          act.appendChild(drop);
        }
        if (l.chosen) meta.appendChild(el('div', 'err', t('page.lora.filesMissing')));
        if (dl && dl.state === 'Failed') {
          meta.appendChild(el('div', 'err', dl.error
            ? t('page.lora.downloadStopped', { error: dl.error })
            : t('page.lora.downloadStoppedUnknown')));
        }
      } else {
        act.appendChild(loraSwitch(l));
        var rm = el('button', 'mini quiet', t('page.lora.remove'));
        rm.addEventListener('click', function () { removeLora(l); });
        act.appendChild(rm);
        if (l.chosen && l.strengthAdjustable) {
          var strength = el('div', 'strength');
          var range = el('input');
          range.type = 'range';
          range.setAttribute('aria-label', t('page.lora.strengthFor', { name: l.name }));
          range.min = String(d.minStrength);
          range.max = String(d.maxStrength);
          range.step = '0.05';
          range.value = String(l.strength);
          var shown = el('span', 'val', t('page.lora.percent', { percent: Math.round(l.strength * 100) }));
          range.addEventListener('input', function () {
            shown.textContent = t('page.lora.percent', { percent: Math.round(Number(range.value) * 100) });
          });
          range.addEventListener('change', function () { setLoraStrength(l, Number(range.value)); });
          strength.appendChild(el('span', 'lbl', t('page.lora.strength')));
          strength.appendChild(range);
          strength.appendChild(shown);
          meta.appendChild(strength);
        }
      }
      row.appendChild(act);
      list.appendChild(row);
    });
    if (running && !loraPoll && $('lora-sheet').classList.contains('on')) {
      loraPoll = setInterval(function () {
        if (!$('lora-sheet').classList.contains('on')) { clearInterval(loraPoll); loraPoll = null; return; }
        loadLoras(true).catch(function () {});
      }, 1000);
    }
    if (!running && loraPoll) { clearInterval(loraPoll); loraPoll = null; }
    return d;
  }
  function openLoraSheet(source) {
    if (!supportsLoras(state.loras)) return;
    closeSheets();
    loraReturnFocus = source === $('open-loras') ? modelBtn : source;
    $('lora-search').value = '';
    loraError('');
    $('lora-sheet').hidden = false;
    openSheet('lora-sheet');
    paintLoras(state.loras);
    $('lora-list').setAttribute('aria-busy', 'true');
    $('lora-close').focus();
    loadLoras().catch(function (e) {
      $('lora-list').setAttribute('aria-busy', 'false');
      loraError(t('page.lora.listFailed', { error: (e && e.message) || e }));
    });
  }
  $('open-loras').addEventListener('click', function () { openLoraSheet($('open-loras')); });
  $('composer-loras').addEventListener('click', function () { openLoraSheet($('composer-loras')); });
  $('speech-toggle').addEventListener('change', function () {
    state.speakReplies = !!$('speech-toggle').checked && !!state.speechOutput;
    primeSpeech();
    if (!state.speakReplies) { stopLiveSpeech(); speechSession('auto'); }
    paintSpeech();
  });
  $('speech-voice').addEventListener('change', function () { pickVoice($('speech-voice').value); });
  // The dialog that makes voices from recordings and forgets them (voice.js); a new one is picked at once.
  $('speech-voices').addEventListener('click', function () {
    window.TensorSharpVoice.voices(state.speechOutput.cloning, function (speechOutput, made) {
      if (speechOutput && speechOutput.available === true) state.speechOutput = speechOutput;
      if (made) pickVoice(made);
      paintSpeech();
    }, state.sound);
  });
  $('lora-search').addEventListener('input', function () { if (state.loras) paintLoras(state.loras); });
  $('lora-close').addEventListener('click', closeSheets);
  document.addEventListener('keydown', function (e) {
    if (!$('lora-sheet').classList.contains('on')) return;
    if (e.key === 'Escape') { e.preventDefault(); closeSheets(); return; }
    if (e.key !== 'Tab') return;
    var items = $('lora-sheet').querySelectorAll('button:not([disabled]), input:not([disabled])');
    var first = items[0], last = items[items.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  });
  $('open-models').addEventListener('click', function () {
    closeSheets();
    openRoute('models');
  });
  var cta = $('empty-cta');
  if (cta) cta.addEventListener('click', function () { openRoute('models'); });

  // ---- knowledge library ---------------------------------------------------
  // Browsing a library and attaching it to a chat are separate choices. Every
  // request carries a captured scope; a slow response cannot populate another
  // collection after the user switches. Source content is always rendered as text.
  var knowledgeCatalog = [], knowledgeDocuments = [], knowledgeActive = null;
  var knowledgeNextOffset = null, knowledgeDocumentsLoading = false;
  var knowledgeOffset = 0, knowledgePageOffsets = [0], knowledgeTotal = 0, knowledgeCollectionTotal = 0;
  var knowledgeSummary = null, knowledgeFilterTimer = null, knowledgeUploadProgress = '', knowledgeNativeUpload = null, knowledgeUploadResult = null;
  var knowledgeCatalogVersion = 0, knowledgeDocumentVersion = 0;
  var knowledgeSearchVersion = 0, knowledgeReadVersion = 0, knowledgeBusy = false;
  var knowledgeChats = [], knowledgeChatSelected = Object.create(null), knowledgeChatLoading = false;
  var knowledgeChatOffset = 0, knowledgeChatOffsets = [0], knowledgeChatNextOffset = null;
  var knowledgeChatVersion = 0, knowledgeChatPickerVersion = 0, knowledgeChatFilterTimer = null;

  function knowledgeError(message) {
    var line = $('knowledge-error');
    if (!line) return;
    line.textContent = message || '';
    line.style.display = message ? '' : 'none';
  }
  function knowledgeFailure(e) {
    knowledgeError(t('page.knowledge.failed', { error: (e && e.message) || String(e) }));
  }
  function knowledgeRequest(url, method, body) {
    var options = { method: method || 'GET' };
    if (body instanceof FormData) options.body = body;
    else if (body !== undefined) {
      options.headers = { 'Content-Type': 'application/json' };
      options.body = JSON.stringify(body);
    }
    // A create/upload is not automatically retried: an ambiguous transport
    // failure may have committed it already. Refresh exposes the durable result.
    return fetch(url, options).then(function (response) {
      return response.json().then(function (data) {
        if (!response.ok) {
          var error = new Error(data.code === 'pdf_ocr_setup_failed' ? t('page.knowledge.setupFailed') : data.error || response.statusText);
          error.code = data.code;
          throw error;
        }
        return data;
      });
    });
  }
  function knowledgeCollectionUrl(id) { return '/api/knowledge/collections/' + encodeURIComponent(id); }
  function knowledgeDocumentUrl(id, documentId) {
    return knowledgeCollectionUrl(id) + '/documents/' + encodeURIComponent(documentId);
  }
  function knowledgeButton(parent, cls, label, action) {
    var button = el('button', 'mini quiet ' + cls, label);
    button.type = 'button';
    button.addEventListener('click', action);
    parent.appendChild(button);
    return button;
  }
  function knowledgeDeleteButton(parent, name, action) {
    var armed = false;
    var button = knowledgeButton(parent, 'knowledge-delete', t('page.knowledge.remove'), function () {
      if (knowledgeBusy) return;
      if (!armed) {
        armed = true;
        button.textContent = t('page.knowledge.confirmRemove', { name: name });
        cancel.hidden = false;
      } else action();
    });
    button.disabled = knowledgeBusy;
    var cancel = knowledgeButton(parent, 'knowledge-cancel', t('page.knowledge.cancel'), function () {
      armed = false; button.textContent = t('page.knowledge.remove'); cancel.hidden = true;
    });
    cancel.hidden = true;
  }
  function paintKnowledgeChips() {
    var box = $('knowledgechips');
    if (!box) return;
    box.textContent = '';
    state.knowledgeCollections.forEach(function (id) {
      var collection = knowledgeCatalog.filter(function (c) { return c.id === id; })[0];
      var chip = el('button', 'skillchip', '📚 ' + (collection ? collection.name : id));
      chip.type = 'button';
      chip.setAttribute('aria-label', t('page.knowledge.open', { name: collection ? collection.name : id }));
      chip.addEventListener('click', function () { openSheet('knowledge-sheet'); loadKnowledge().catch(knowledgeFailure); });
      box.appendChild(chip);
    });
    paintKnowledgeScope();
  }
  function paintKnowledgeScope() {
    var collection = knowledgeCatalog.filter(function (c) { return c.id === knowledgeActive; })[0];
    $('knowledge-chat-scope').hidden = !collection;
    $('knowledge-use-active').disabled = !collection;
    var selected = !!collection && state.knowledgeCollections.indexOf(collection.id) >= 0;
    $('knowledge-use-active').checked = selected;
    $('knowledge-use-active-label').textContent = collection ? t('page.knowledge.use', { name: collection.name }) : '';
    $('knowledge-scope-help').textContent = collection ? t(selected ? 'page.knowledge.inChat' : 'page.knowledge.notInChat') : '';
  }
  function setKnowledgeCollectionSelected(id, selected) {
    if (selected && state.knowledgeCollections.indexOf(id) < 0 && state.knowledgeCollections.length >= 32) {
      knowledgeError(t('page.knowledge.maxCollections'));
      paintKnowledgeCollections();
      return;
    }
    state.knowledgeCollections = state.knowledgeCollections.filter(function (existing) { return existing !== id; });
    if (selected) state.knowledgeCollections.push(id);
    Array.prototype.forEach.call($('knowledge-collections').querySelectorAll('.knowledge-collection'), function (row) {
      row.querySelector('.knowledge-toggle').checked = state.knowledgeCollections.indexOf(row.getAttribute('data-collection')) >= 0;
    });
    paintKnowledgeChips();
  }
  function paintKnowledgeCollections() {
    var list = $('knowledge-collections');
    if (!list) return;
    list.textContent = '';
    var query = ($('knowledge-collection-filter').value || '').trim().toLocaleLowerCase();
    $('knowledge-collection-count').textContent = tn('page.knowledge.collections', knowledgeCatalog.length);
    if (!knowledgeCatalog.length) list.appendChild(el('p', 'hint-block', t('page.knowledge.empty')));
    var visible = knowledgeCatalog.filter(function (c) { return !query || c.name.toLocaleLowerCase().indexOf(query) >= 0; });
    if (knowledgeCatalog.length && !visible.length) list.appendChild(el('p', 'hint-block', t('page.knowledge.noCollections')));
    visible.forEach(function (c) {
      var row = el('div', 'knowledge-collection' + (knowledgeActive === c.id ? ' active' : ''));
      row.setAttribute('data-collection', c.id);
      var choice = el('label', 'knowledge-choice');
      var box = el('input', 'knowledge-toggle');
      box.type = 'checkbox';
      box.checked = state.knowledgeCollections.indexOf(c.id) >= 0;
      box.setAttribute('aria-label', t('page.knowledge.use', { name: c.name }));
      box.addEventListener('change', function () {
        setKnowledgeCollectionSelected(c.id, box.checked);
      });
      choice.appendChild(box);
      var label = el('span', 'knowledge-collection-label');
      label.appendChild(el('strong', '', c.name));
      if (Number.isFinite(c.documentCount)) label.appendChild(el('span', 'hint-block', tn('page.knowledge.files', c.documentCount)));
      choice.appendChild(label);
      row.appendChild(choice);
      var browse = knowledgeButton(row, 'knowledge-browse', t('page.knowledge.browse'), function () { selectKnowledgeCollection(c.id); });
      browse.setAttribute('aria-pressed', knowledgeActive === c.id ? 'true' : 'false');
      list.appendChild(row);
    });
    paintKnowledgeChips();
  }
  function knowledgeBusyControls() {
    $('knowledge-create').disabled = knowledgeBusy;
    $('knowledge-upload').disabled = knowledgeBusy || !knowledgeActive;
    $('knowledge-file-input').disabled = knowledgeBusy || !knowledgeActive;
    $('knowledge-upload-folder').disabled = knowledgeBusy || !knowledgeActive;
    $('knowledge-add-chats').disabled = knowledgeBusy || !knowledgeActive;
    $('knowledge-folder-input').disabled = knowledgeBusy || !knowledgeActive;
    ['knowledge-file-query', 'knowledge-type', 'knowledge-sort'].forEach(function (id) { $(id).disabled = knowledgeBusy || !knowledgeActive; });
    $('knowledge-upload-help').textContent = t(knowledgeActive ? 'page.knowledge.uploadHelp' : 'page.knowledge.uploadChooseCollection');
    $('knowledge-search').disabled = !knowledgeActive;
    var status = knowledgeBusy ? knowledgeUploadProgress || t('page.knowledge.working')
      : knowledgeUploadResult && knowledgeUploadResult.collectionId === knowledgeActive ? knowledgeUploadResult.label : '';
    if (knowledgeOcrPreparing) {
      var setup = knowledgeOcrStatus || {}, progress = '';
      if (Number.isFinite(setup.downloadedBytes) && Number.isFinite(setup.totalBytes) && setup.totalBytes > 0)
        progress = Math.min(100, Math.max(0, Math.round(setup.downloadedBytes * 100 / setup.totalBytes))) + '%';
      status = setup.state === 'downloading' ? t('page.knowledge.setupDownloading', { progress: progress })
        : setup.state === 'installing' ? t('page.knowledge.setupInstalling') : t('page.knowledge.setupPreparing');
    }
    $('knowledge-status').textContent = status;
    $('knowledge-ocr-retry').style.display = knowledgeOcrRetry && !knowledgeBusy ? '' : 'none';
    $('knowledge-ocr-retry').disabled = knowledgeBusy;
    paintKnowledgeChats();
  }
  var knowledgeOcrStatus = null, knowledgeOcrPreparing = false;
  var knowledgeOcrRetry = null, knowledgeOcrPollVersion = 0;
  function observeKnowledgePdf(action) {
    knowledgeOcrPreparing = false; knowledgeOcrStatus = null; knowledgeBusyControls();
    var polling = true, version = ++knowledgeOcrPollVersion;
    function update(data) {
      if (version === knowledgeOcrPollVersion && data) {
        knowledgeOcrStatus = data.managed ? data.status : null;
        knowledgeOcrPreparing = !!(knowledgeOcrStatus &&
          (knowledgeOcrStatus.state === 'checking' || knowledgeOcrStatus.state === 'downloading' || knowledgeOcrStatus.state === 'installing'));
        if (!data.managed) polling = false;
        knowledgeBusyControls();
      }
      return data;
    }
    function poll() {
      if (!polling || version !== knowledgeOcrPollVersion) return;
      knowledgeRequest('/api/knowledge/ocr/status').then(update).catch(function () {}).then(function () {
        if (polling && version === knowledgeOcrPollVersion) setTimeout(poll, 400);
      });
    }
    function finish() {
      polling = false;
      if (version === knowledgeOcrPollVersion) {
        knowledgeOcrPreparing = false; knowledgeOcrPollVersion++; knowledgeBusyControls();
      }
    }
    // Upload first; only a page that needs OCR should prepare dependencies.
    // Status reads are observational and never block text-only PDF ingestion.
    var pending = Promise.resolve().then(action);
    poll();
    return pending.then(function (result) { finish(); return result; }, function (error) { finish(); throw error; });
  }
  function loadKnowledge() {
    knowledgeError('');
    var version = ++knowledgeCatalogVersion;
    return knowledgeRequest('/api/knowledge/collections').then(function (d) {
      if (version !== knowledgeCatalogVersion) return;
      knowledgeCatalog = Array.isArray(d.collections) ? d.collections : [];
      // A collection removed from another window or an older saved chat must not
      // leave an invisible selection that the user cannot uncheck.
      state.knowledgeCollections = state.knowledgeCollections.filter(function (id) {
        return knowledgeCatalog.some(function (c) { return c.id === id; });
      });
      if (!knowledgeCatalog.some(function (c) { return c.id === knowledgeActive; }))
        knowledgeActive = knowledgeCatalog.length ? knowledgeCatalog[0].id : null;
      paintKnowledgeCollections();
      return selectKnowledgeCollection(knowledgeActive);
    });
  }
  function selectKnowledgeCollection(id) {
    closeKnowledgeChats();
    knowledgeActive = id;
    knowledgeOcrRetry = null; knowledgeUploadResult = null;
    knowledgeDocuments = []; knowledgeNextOffset = null; knowledgeDocumentsLoading = false;
    knowledgeOffset = 0; knowledgePageOffsets = [0]; knowledgeTotal = 0; knowledgeCollectionTotal = 0; knowledgeSummary = null;
    clearTimeout(knowledgeFilterTimer);
    $('knowledge-file-query').value = ''; $('knowledge-type').value = 'all'; $('knowledge-sort').value = 'name';
    knowledgeSearchVersion++;
    knowledgeReadVersion++;
    $('knowledge-results').textContent = '';
    $('knowledge-read').textContent = '';
    knowledgeError('');
    paintKnowledgeCollections();
    paintKnowledgeDocuments();
    return loadKnowledgeDocuments();
  }
  function knowledgeDocumentFilters() {
    return { query: ($('knowledge-file-query').value || '').trim(), type: $('knowledge-type').value || 'all', sort: $('knowledge-sort').value || 'name' };
  }
  function loadKnowledgeDocuments(pageOffset) {
    if (pageOffset === true && (knowledgeDocumentsLoading || knowledgeNextOffset === null)) return Promise.resolve();
    var id = knowledgeActive, offset = pageOffset === true ? knowledgeNextOffset : Number.isInteger(pageOffset) ? pageOffset : 0;
    var filters = knowledgeDocumentFilters(), version = ++knowledgeDocumentVersion;
    knowledgeDocuments = []; knowledgeNextOffset = null;
    knowledgeDocumentsLoading = !!id;
    paintKnowledgeDocuments();
    if (!id) return Promise.resolve();
    var parameters = [];
    if (offset) { parameters.push('offset=' + offset); parameters.push('limit=100'); }
    if (filters.query) parameters.push('q=' + encodeURIComponent(filters.query));
    if (filters.type !== 'all') parameters.push('type=' + encodeURIComponent(filters.type));
    if (filters.sort !== 'name') parameters.push('sort=' + encodeURIComponent(filters.sort));
    var url = knowledgeCollectionUrl(id) + '/documents' + (parameters.length ? '?' + parameters.join('&') : '');
    return knowledgeRequest(url).then(function (d) {
      if (version !== knowledgeDocumentVersion || id !== knowledgeActive) return;
      knowledgeDocuments = Array.isArray(d.documents) ? d.documents.slice(0, 100) : [];
      knowledgeTotal = Number.isInteger(d.total) && d.total >= 0 ? d.total : knowledgeDocuments.length;
      knowledgeCollectionTotal = Number.isInteger(d.collectionTotal) && d.collectionTotal >= 0 ? d.collectionTotal : knowledgeTotal;
      knowledgeSummary = d.summary || null;
      if (offset === 0) knowledgePageOffsets = [0];
      else if (offset > knowledgeOffset) knowledgePageOffsets.push(offset);
      else knowledgePageOffsets = knowledgePageOffsets.filter(function (value) { return value <= offset; });
      knowledgeOffset = offset;
      knowledgeNextOffset = Number.isInteger(d.nextOffset) && d.nextOffset > offset ? d.nextOffset : null;
    }).catch(function (e) {
      if (version === knowledgeDocumentVersion && id === knowledgeActive) knowledgeFailure(e);
    }).then(function () {
      if (version === knowledgeDocumentVersion && id === knowledgeActive) {
        knowledgeDocumentsLoading = false;
        paintKnowledgeDocuments();
      }
    });
  }
  function knowledgeBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return '';
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + ' KB';
    if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
  }
  function paintKnowledgeSummary() {
    var box = $('knowledge-summary'); box.textContent = '';
    if (!knowledgeActive) return;
    var summary = knowledgeSummary;
    if (summary) {
      [['documents', 'document', t('page.knowledge.documents')], ['media', 'media', t('page.knowledge.media')], ['datasets', 'dataset', t('page.knowledge.datasets')]].forEach(function (item) {
        var button = knowledgeButton(box, 'knowledge-stat', item[2] + ' · ' + (summary[item[0]] || 0), function () {
          $('knowledge-type').value = $('knowledge-type').value === item[1] ? 'all' : item[1];
          return loadKnowledgeDocuments();
        });
        button.setAttribute('aria-pressed', $('knowledge-type').value === item[1] ? 'true' : 'false');
        button.disabled = knowledgeBusy;
      });
      var status = t('page.knowledge.indexSummary', { ready: summary.ready || 0, partial: summary.partial || 0, metadata: summary.metadataOnly || 0 });
      if (Number.isFinite(summary.sizeBytes)) status += ' · ' + knowledgeBytes(summary.sizeBytes);
      box.appendChild(el('p', 'hint-block knowledge-index-summary', status));
    }
    $('knowledge-files-count').textContent = tn('page.knowledge.files', knowledgeCollectionTotal);
    var start = knowledgeDocuments.length ? knowledgeOffset + 1 : 0, end = knowledgeOffset + knowledgeDocuments.length;
    $('knowledge-page-count').textContent = t('page.knowledge.showingFiles', { start: start, end: end, total: knowledgeTotal });
  }
  function renameKnowledgeCollection(collection) {
    var actions = $('knowledge-collection-actions'); actions.textContent = '';
    var input = el('input', 'knowledge-rename-input'); input.type = 'text'; input.maxLength = 120; input.value = collection.name;
    input.setAttribute('aria-label', t('page.knowledge.name')); actions.appendChild(input);
    function save() {
      var name = (input.value || '').trim();
      if (!name) { knowledgeError(t('page.knowledge.nameRequired')); input.focus(); return; }
      return mutateKnowledge(function () {
        knowledgeCatalogVersion++;
        return knowledgeRequest(knowledgeCollectionUrl(collection.id) + '/rename', 'POST', { name: name }).then(function (d) {
          // A catalog fetched before this write committed cannot restore the old name.
          knowledgeCatalogVersion++;
          var renamed = d.collection;
          if (renamed) knowledgeCatalog = knowledgeCatalog.map(function (c) { return c.id === renamed.id ? Object.assign({}, c, renamed) : c; });
          paintKnowledgeCollections();
        });
      });
    }
    knowledgeButton(actions, 'knowledge-rename-save', t('page.knowledge.save'), save);
    knowledgeButton(actions, 'knowledge-rename-cancel', t('page.knowledge.cancel'), paintKnowledgeDocuments);
    input.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { e.preventDefault(); save(); }
      else if (e.key === 'Escape') { e.preventDefault(); paintKnowledgeDocuments(); }
    });
    input.focus();
  }
  // The host supplies source identities separately from model prose. Build these
  // links only from validated identities, so a model-invented URL cannot become an
  // authoritative citation. Keep the metadata with the turn across replay/save.
  function knowledgeReferenceInAnswer(answer, reference) {
    if (!reference) return false;
    var offset = 0, at;
    while ((at = answer.indexOf(reference, offset)) >= 0) {
      var end = at + reference.length;
      var starts = at === 0 || /[\s(\[<"'`（【“‘「『，。！？；：]/.test(answer.charAt(at - 1));
      var ends = end === answer.length || /[\s)\]>"'`,;!，。！？；：）】”’」』]/.test(answer.charAt(end))
        || (answer.charAt(end) === '.' && (end + 1 === answer.length || /\s/.test(answer.charAt(end + 1))));
      if (starts && ends) return true;
      offset = end;
    }
    return false;
  }
  function showKnowledgeSources(view, sources, answer) {
    view.knowledgeSourceCandidates = Array.isArray(sources) ? sources : [];
    answer = typeof answer === 'string' ? answer : (view.answerSoFar || '');
    var seen = Object.create(null), safe = [];
    view.knowledgeSourceCandidates.slice(0, 50).forEach(function (source) {
      if (!source || !/^[a-zA-Z0-9_-]{1,128}$/.test(source.collectionId || '')
        || !/^[a-zA-Z0-9_-]{1,128}$/.test(source.documentId || '')
        || !Number.isInteger(source.version) || source.version <= 0
        || typeof source.reference !== 'string' || source.reference.length > 1024) return;
      var url = knowledgeDocumentUrl(source.collectionId, source.documentId) + '/source?version=' + encodeURIComponent(source.version);
      var citedChunk = source.reference !== url && knowledgeReferenceInAnswer(answer, source.reference);
      // Also filter older saved transcripts that recorded every search hit. A
      // source name alone does not establish a citation or identify its version.
      if ((!citedChunk && !knowledgeReferenceInAnswer(answer, url)) || seen[url]) return;
      seen[url] = true;
      safe.push({ reference: citedChunk ? source.reference : url, collectionId: source.collectionId,
        documentId: source.documentId, fileName: String(source.fileName || '').slice(0, 500),
        relativePath: typeof source.relativePath === 'string' ? source.relativePath.slice(0, 2000) : null,
        version: source.version, chunkIndex: citedChunk ? source.chunkIndex : -1, location: citedChunk ? source.location : null,
        modality: source.modality, status: source.status });
    });
    view.knowledgeSources = safe;
    if (view.entry) {
      if (safe.length) view.entry.knowledgeSources = safe;
      else delete view.entry.knowledgeSources;
    }
    if (view.sourceBox) { view.sourceBox.remove(); view.sourceBox = null; }
    if (!safe.length) return;
    var box = el('div', 'knowledge-citations');
    box.appendChild(el('div', 'hint-block', t('page.knowledge.sources')));
    safe.forEach(function (source) {
      var link = knowledgeSourceLink(box, source);
      var location = knowledgeLocation(source.location);
      link.textContent = '';
      knowledgeSourceThumbnail(link, source);
      link.appendChild(el('span', 'knowledge-source-label', (source.relativePath || source.fileName) + (location ? ' · ' + location : '')));
      link.title = source.reference;
    });
    view.sourceBox = box;
    view.turn.appendChild(box);
  }
  function knowledgeSourceLink(parent, doc) {
    var link = el('a', 'mini quiet knowledge-source', t('page.knowledge.source'));
    // Never trust a URL embedded in extracted text or a returned source title.
    link.href = knowledgeDocumentUrl(doc.collectionId, doc.documentId || doc.id) + '/source?version=' + encodeURIComponent(doc.version);
    link.addEventListener('click', function (event) {
      if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      openKnowledgeSource(doc, link);
    });
    parent.appendChild(link);
    return link;
  }

  // Open originals inside the app as well as a browser. Indexed text is always
  // textContent; only the server's conservative media allowlist may be embedded.
  var knowledgeSourceViewer = null, knowledgeSourceViewVersion = 0;
  function closeKnowledgeSource() {
    knowledgeSourceViewVersion++;
    if (!knowledgeSourceViewer) return;
    var previous = knowledgeSourceViewer;
    knowledgeSourceViewer = null;
    previous.overlay.querySelectorAll('audio, video').forEach(function (media) { media.pause(); });
    previous.overlay.remove();
    previous.background.forEach(function (item) { item.element.inert = item.inert; });
    document.body.style.overflow = previous.overflow;
    if (previous.returnFocus && previous.returnFocus.focus) previous.returnFocus.focus();
  }
  function knowledgeSourceIdentity(doc) {
    var id = doc && (doc.documentId || doc.id);
    if (!doc || !/^[a-zA-Z0-9_-]{1,128}$/.test(doc.collectionId || '')
      || !/^[a-zA-Z0-9_-]{1,128}$/.test(id || '')
      || !Number.isInteger(doc.version) || doc.version <= 0) return null;
    return { collectionId: doc.collectionId, documentId: id, version: doc.version };
  }
  var knowledgeThumbnailPreviews = Object.create(null);
  function knowledgeThumbnailKind(doc) {
    var name = typeof doc.fileName === 'string' ? doc.fileName.toLowerCase() : '';
    if (doc.modality === 'image' || /\.(png|jpe?g|gif|webp|bmp|tiff?|heic|heif|avif|svg)$/.test(name)) return 'image';
    if (doc.modality === 'video' || /\.(mp4|mov|webm|mkv|avi)$/.test(name)) return 'video';
    if (doc.modality === 'audio' || /\.(mp3|wav|m4a|aac|flac|ogg|opus)$/.test(name)) return 'audio';
    return '';
  }
  function knowledgeSourceThumbnail(link, doc) {
    var identity = knowledgeSourceIdentity(doc), kind = knowledgeThumbnailKind(doc);
    if (!identity || !kind) return;
    link.classList.add('knowledge-source-thumbnail');
    var thumbnail = el('span', 'knowledge-thumbnail knowledge-thumbnail-placeholder', kind === 'audio' ? '♫' : kind === 'video' ? '▶' : '▧');
    thumbnail.setAttribute('aria-hidden', 'true');
    link.appendChild(thumbnail);
    var base = knowledgeDocumentUrl(identity.collectionId, identity.documentId);
    var previewUrl = base + '/preview?version=' + identity.version;
    // Repeated citations and adjacent excerpts share one metadata request. The
    // version is part of the key, so reindexing cannot reuse an older preview.
    if (!knowledgeThumbnailPreviews[previewUrl]) {
      var keys = Object.keys(knowledgeThumbnailPreviews);
      if (keys.length >= 128) delete knowledgeThumbnailPreviews[keys[0]];
      var pending = knowledgeRequest(previewUrl).catch(function () {
        // A temporary disconnect should be retryable on the next search/replay.
        // Do not remove a newer request if this one was evicted while pending.
        if (knowledgeThumbnailPreviews[previewUrl] === pending) delete knowledgeThumbnailPreviews[previewUrl];
        return null;
      });
      knowledgeThumbnailPreviews[previewUrl] = pending;
    }
    knowledgeThumbnailPreviews[previewUrl].then(function (preview) {
      if (!preview || thumbnail.isConnected === false) return;
      // Only the authenticated host can authorize an inline media type. Ignore
      // URLs in extracted text, model output, and even returned metadata.
      var type = preview.inlineContentType || '', media;
      if (/^image\/(png|jpeg|gif|webp|bmp|avif)$/.test(type)) {
        media = el('img', 'knowledge-thumbnail');
        media.alt = ''; media.loading = 'lazy'; media.decoding = 'async';
      } else if (/^video\/(mp4|quicktime|webm)$/.test(type)) {
        media = el('video', 'knowledge-thumbnail');
        media.muted = true; media.preload = 'metadata'; media.setAttribute('playsinline', '');
        media.setAttribute('aria-hidden', 'true');
        // Show the retrieved frame's timestamp when the excerpt names one.
        var location = doc.location || {}, start = location.startSeconds != null ? location.startSeconds
          : location.startMilliseconds != null ? location.startMilliseconds / 1000 : 0;
        media.addEventListener('loadedmetadata', function () {
          if (Number.isFinite(start) && start >= 0 && Number.isFinite(media.duration) && start < media.duration)
            media.currentTime = start || Math.min(0.01, media.duration / 2);
        });
      } else return; // Audio and unsupported image formats retain a media icon.
      media.addEventListener('error', function () {
        if (media.parentNode === link) { link.insertBefore(thumbnail, media); media.remove(); }
      });
      media.src = base + '/source?version=' + identity.version + '&inline=1';
      link.insertBefore(media, thumbnail); thumbnail.remove();
    });
  }
  function openKnowledgeSource(doc, returnFocus) {
    var identity = knowledgeSourceIdentity(doc);
    if (!identity) return Promise.resolve();
    closeKnowledgeSource();
    var version = ++knowledgeSourceViewVersion;
    var base = knowledgeDocumentUrl(identity.collectionId, identity.documentId);
    var sourceUrl = base + '/source?version=' + identity.version;
    var overlay = el('div', 'knowledge-source-viewer');
    var dialog = el('section', 'knowledge-source-dialog');
    dialog.setAttribute('role', 'dialog'); dialog.setAttribute('aria-modal', 'true');
    dialog.setAttribute('aria-label', t('page.knowledge.sourceTitle'));
    var header = el('div', 'knowledge-source-header');
    var heading = el('div', 'knowledge-source-heading');
    var title = el('strong', '', doc.relativePath || doc.fileName || t('page.knowledge.sourceTitle'));
    var meta = el('div', 'hint-block', t('page.knowledge.sourceVersion', { number: identity.version }));
    heading.appendChild(title); heading.appendChild(meta); header.appendChild(heading);
    var actions = el('div', 'knowledge-actions');
    var download = el('a', 'mini quiet', t('page.knowledge.sourceDownload'));
    download.href = sourceUrl; download.setAttribute('download', doc.fileName || '');
    download.addEventListener('click', function (event) {
      if (!state.native) return;
      event.preventDefault();
      post('/api/agent/events', { type: 'open-knowledge-source', url: sourceUrl, name: doc.fileName || '' })
        .catch(function (error) { content.textContent = t('page.knowledge.sourceUnavailable', { error: error.message || String(error) }); });
    });
    actions.appendChild(download);
    var close = knowledgeButton(actions, '', t('page.knowledge.sourceClose'), closeKnowledgeSource);
    header.appendChild(actions); dialog.appendChild(header);
    var content = el('div', 'knowledge-source-content', t('page.knowledge.sourceLoading'));
    content.setAttribute('aria-live', 'polite'); content.setAttribute('aria-busy', 'true');
    dialog.appendChild(content); overlay.appendChild(dialog);
    overlay.addEventListener('click', function (event) { if (event.target === overlay) closeKnowledgeSource(); });
    knowledgeSourceViewer = { overlay: overlay, returnFocus: returnFocus || document.activeElement,
      overflow: document.body.style.overflow || '', close: close, download: download,
      background: Array.prototype.map.call(document.body.children, function (child) {
        var item = { element: child, inert: child.inert }; child.inert = true; return item;
      }) };
    document.body.style.overflow = 'hidden'; document.body.appendChild(overlay); close.focus();
    var previewRequestVersion = 0;
    function loadPreview(chunkIndex) {
      var requestVersion = ++previewRequestVersion;
      content.setAttribute('aria-busy', 'true');
      return knowledgeRequest(base + '/preview?version=' + identity.version + (chunkIndex > 0 ? '&chunkIndex=' + chunkIndex : '')).then(function (data) {
        if (version !== knowledgeSourceViewVersion || requestVersion !== previewRequestVersion || !knowledgeSourceViewer) return;
        content.querySelectorAll('audio, video').forEach(function (media) { media.pause(); });
        content.textContent = ''; content.setAttribute('aria-busy', 'false');
        var original = data.document || doc;
        title.textContent = original.relativePath || original.fileName || title.textContent;
        var sourceLocation = data.location || doc.location;
        var location = knowledgeLocation(sourceLocation);
        meta.textContent = t('page.knowledge.sourceVersion', { number: identity.version }) + (location ? ' · ' + location : '');
        (original.warnings || []).forEach(function (warning) { content.appendChild(el('p', 'knowledge-warning', warning)); });
        var type = data.inlineContentType || '', media = null;
        if (/^image\/(png|jpeg|gif|webp|bmp|avif)$/.test(type)) {
          media = el('img'); media.alt = original.fileName || title.textContent;
        } else if (/^(audio|video)\/[a-z0-9.+-]+$/.test(type)) {
          media = el(type.indexOf('audio/') === 0 ? 'audio' : 'video');
          media.controls = true; media.preload = 'metadata';
        } else if (type === 'application/pdf' && !state.native && window.navigator && (window.navigator.pdfViewerEnabled === true
          || (window.navigator.pdfViewerEnabled === undefined && window.navigator.mimeTypes && window.navigator.mimeTypes['application/pdf']))) {
          media = el('iframe'); media.title = original.fileName || t('page.knowledge.sourceTitle');
        }
        if (media) {
          media.src = sourceUrl + '&inline=1' + (type === 'application/pdf' && sourceLocation && Number.isInteger(sourceLocation.page)
            && sourceLocation.page > 0 ? '#page=' + sourceLocation.page : '');
          if (/^(audio|video)\//.test(type) && sourceLocation) {
            var seconds = sourceLocation.startSeconds != null ? sourceLocation.startSeconds : sourceLocation.startMilliseconds / 1000;
            if (Number.isFinite(seconds) && seconds > 0) media.addEventListener('loadedmetadata', function () {
              if (Number.isFinite(media.duration) && seconds < media.duration) media.currentTime = seconds;
            });
          }
          if (type !== 'application/pdf') content.appendChild(media);
        }
        if (typeof data.text === 'string' && data.text.length) {
          content.appendChild(el('p', 'hint-block', t('page.knowledge.sourceIndexedText')));
          content.appendChild(el('pre', 'knowledge-source-text', data.text));
        } else if (!media) content.appendChild(el('p', 'hint-block', t('page.knowledge.sourceNoText')));
        if (data.truncated) content.appendChild(el('p', 'hint-block', t('page.knowledge.sourceTruncated')));
        if (Number.isInteger(data.previousChunkIndex) || Number.isInteger(data.nextChunkIndex)) {
          var pages = el('div', 'knowledge-actions');
          function previewPage(index) {
            if (!Number.isInteger(index) || index < 0) return;
            close.focus(); return loadPreview(index);
          }
          if (Number.isInteger(data.previousChunkIndex) && data.previousChunkIndex >= 0)
            knowledgeButton(pages, 'knowledge-source-previous', t('page.knowledge.sourcePrevious'), function () { return previewPage(data.previousChunkIndex); });
          if (Number.isInteger(data.nextChunkIndex) && data.nextChunkIndex > chunkIndex)
            knowledgeButton(pages, 'knowledge-source-next', t('page.knowledge.sourceNext'), function () { return previewPage(data.nextChunkIndex); });
          content.appendChild(pages);
        }
        // Put the cited text first: WebViews can advertise PDF support while
        // leaving an embedded original blank. Native originals use FilePresenter.
        if (media && type === 'application/pdf') content.appendChild(media);
        content.scrollTop = 0;
      }).catch(function (error) {
        if (version !== knowledgeSourceViewVersion || requestVersion !== previewRequestVersion || !knowledgeSourceViewer) return;
        content.setAttribute('aria-busy', 'false');
        content.textContent = t('page.knowledge.sourceUnavailable', { error: error.message || String(error) });
      });
    }
    return loadPreview(Number.isInteger(doc.chunkIndex) && doc.chunkIndex > 0 ? doc.chunkIndex : 0);
  }
  document.addEventListener('keydown', function (event) {
    if (!knowledgeSourceViewer) return;
    if (event.key === 'Escape') { event.preventDefault(); closeKnowledgeSource(); return; }
    if (event.key !== 'Tab') return;
    var items = Array.prototype.filter.call(knowledgeSourceViewer.overlay.querySelectorAll('a, button, audio, video, iframe'),
      function (item) { return !item.disabled && !item.hidden; });
    var first = items[0], last = items[items.length - 1];
    if (!first) return;
    if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
    else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
  });
  function paintKnowledgeDocuments() {
    var list = $('knowledge-documents'), actions = $('knowledge-collection-actions'), pagination = $('knowledge-pagination');
    list.textContent = ''; actions.textContent = ''; pagination.textContent = '';
    var collection = knowledgeCatalog.filter(function (c) { return c.id === knowledgeActive; })[0];
    $('knowledge-active-name').textContent = collection ? collection.name : '';
    $('knowledge-files-count').textContent = ''; $('knowledge-page-count').textContent = '';
    knowledgeBusyControls(); paintKnowledgeSummary();
    if (!collection) return;
    if (collection.description) list.appendChild(el('p', 'hint-block', collection.description));
    var rename = knowledgeButton(actions, 'knowledge-rename', t('page.knowledge.rename'), function () { renameKnowledgeCollection(collection); });
    rename.disabled = knowledgeBusy;
    knowledgeDeleteButton(actions, collection.name, function () {
      return mutateKnowledge(function () {
        return knowledgeRequest(knowledgeCollectionUrl(collection.id), 'DELETE').then(function () {
          state.knowledgeCollections = state.knowledgeCollections.filter(function (id) { return id !== collection.id; });
          knowledgeCatalogVersion++;
          return loadKnowledge();
        });
      });
    });
    if (!knowledgeDocuments.length && !knowledgeDocumentsLoading) {
      var filters = knowledgeDocumentFilters();
      list.appendChild(el('p', 'hint-block knowledge-empty', t(filters.query || filters.type !== 'all' ? 'page.knowledge.noFiles' : 'page.knowledge.documentsEmpty')));
    }
    knowledgeDocuments.forEach(function (doc) {
      var row = el('div', 'knowledge-document');
      row.setAttribute('data-document', doc.id);
      var title = el('div', 'knowledge-document-heading');
      title.appendChild(el('strong', '', doc.fileName));
      var kind = doc.kind === 'media' || doc.kind === 'dataset' ? doc.kind : 'document';
      title.appendChild(el('span', 'knowledge-kind', kind === 'media' ? t('page.knowledge.media') : kind === 'dataset' ? t('page.knowledge.dataset') : t('page.knowledge.document')));
      row.appendChild(title);
      if (doc.relativePath && doc.relativePath !== doc.fileName) row.appendChild(el('div', 'knowledge-path hint-block', doc.relativePath));
      var status = doc.status === 'Ready' ? t('page.knowledge.ready')
        : doc.status === 'MetadataOnly' ? t('page.knowledge.metadataOnly') : t('page.knowledge.partial');
      var metadata = status + ' · ' + tn('page.knowledge.chunks', doc.chunkCount || 0), size = knowledgeBytes(doc.sizeBytes);
      if (size) metadata += ' · ' + size;
      row.appendChild(el('div', 'hint-block knowledge-document-meta', metadata));
      if ((doc.warnings || []).length) {
        var warnings = el('details', 'knowledge-warnings');
        warnings.appendChild(el('summary', 'knowledge-warning', tn('page.knowledge.warnings', doc.warnings.length)));
        doc.warnings.forEach(function (warning) { warnings.appendChild(el('p', 'knowledge-warning', warning)); });
        row.appendChild(warnings);
      }
      var controls = el('div', 'knowledge-actions');
      knowledgeSourceLink(controls, doc);
      var manage = el('details', 'knowledge-manage'); manage.appendChild(el('summary', '', t('page.knowledge.manage')));
      var manageActions = el('div', 'knowledge-actions');
      var reindex = knowledgeButton(manageActions, 'knowledge-reindex', t('page.knowledge.reindex'), function () {
        return mutateKnowledge(function () { return reindexKnowledgeDocument(doc); });
      });
      reindex.disabled = knowledgeBusy;
      knowledgeDeleteButton(manageActions, doc.fileName, function () {
        return mutateKnowledge(function () {
          return knowledgeRequest(knowledgeDocumentUrl(doc.collectionId, doc.id), 'DELETE').then(function () {
            if (knowledgeActive === doc.collectionId) {
              knowledgeSearchVersion++; knowledgeReadVersion++;
              $('knowledge-results').textContent = ''; $('knowledge-read').textContent = '';
              return refreshKnowledgeCollection();
            }
          });
        });
      });
      manage.appendChild(manageActions); controls.appendChild(manage);
      row.appendChild(controls); list.appendChild(row);
    });
    if (knowledgeDocumentsLoading) list.appendChild(el('p', 'hint-block', t('page.knowledge.loading')));
    if (knowledgeOffset > 0) {
      var previous = knowledgeButton(pagination, 'knowledge-previous', t('page.knowledge.previousFiles'), function () {
        return loadKnowledgeDocuments(knowledgePageOffsets.length > 1 ? knowledgePageOffsets[knowledgePageOffsets.length - 2] : 0);
      });
      previous.disabled = knowledgeBusy || knowledgeDocumentsLoading;
    }
    if (knowledgeNextOffset !== null) {
      var more = knowledgeButton(pagination, 'knowledge-more', t('page.knowledge.nextFiles'), function () { return loadKnowledgeDocuments(true); });
      more.disabled = knowledgeBusy || knowledgeDocumentsLoading;
    }
  }
  // Import saved history through the host: it snapshots the transcript and copies
  // attachments into the collection, using the same index as uploaded sources.
  function closeKnowledgeChats() {
    knowledgeChatVersion++; knowledgeChatPickerVersion++;
    clearTimeout(knowledgeChatFilterTimer);
    knowledgeChatLoading = false; knowledgeChats = [];
    knowledgeChatSelected = Object.create(null);
    $('knowledge-chat-picker').hidden = true;
  }
  function paintKnowledgeChats() {
    var picker = $('knowledge-chat-picker');
    if (picker.hidden) return;
    var selected = Object.keys(knowledgeChatSelected);
    $('knowledge-chat-count').textContent = t('page.knowledge.chatsSelected', { count: selected.length });
    $('knowledge-chat-import').disabled = knowledgeBusy || !knowledgeActive || !selected.length;
    $('knowledge-chat-query').disabled = knowledgeBusy;
    var list = $('knowledge-chat-list'), pagination = $('knowledge-chat-pagination');
    list.textContent = ''; pagination.textContent = '';
    list.setAttribute('aria-busy', knowledgeChatLoading ? 'true' : 'false');
    if (knowledgeChatLoading) list.appendChild(el('p', 'hint-block', t('page.knowledge.loading')));
    else if (!knowledgeChats.length) list.appendChild(el('p', 'hint-block', t('page.knowledge.noChats')));
    knowledgeChats.forEach(function (chat) {
      if (!chat || !/^[a-fA-F0-9]{32}$/.test(chat.id || '')) return;
      var row = el('label', 'knowledge-chat-row'); row.setAttribute('data-conversation', chat.id);
      var choice = el('input', 'knowledge-chat-toggle'); choice.type = 'checkbox';
      choice.checked = !!knowledgeChatSelected[chat.id]; choice.disabled = knowledgeBusy;
      choice.setAttribute('aria-label', t('page.knowledge.selectChat', { name: chat.title || chat.id }));
      choice.addEventListener('change', function () {
        if (knowledgeBusy) { choice.checked = !!knowledgeChatSelected[chat.id]; return; }
        if (choice.checked && !knowledgeChatSelected[chat.id] && Object.keys(knowledgeChatSelected).length >= 32) {
          choice.checked = false; knowledgeError(t('page.knowledge.maxChats')); return;
        }
        if (choice.checked) knowledgeChatSelected[chat.id] = chat;
        else delete knowledgeChatSelected[chat.id];
        $('knowledge-chat-count').textContent = t('page.knowledge.chatsSelected', { count: Object.keys(knowledgeChatSelected).length });
        $('knowledge-chat-import').disabled = !Object.keys(knowledgeChatSelected).length;
      });
      row.appendChild(choice);
      var label = el('span', 'knowledge-chat-label');
      label.appendChild(el('strong', '', chat.title || chat.id));
      var metadata = tn('page.knowledge.chatMessages', chat.messageCount || 0);
      var updated = new Date(chat.updatedAt);
      if (Number.isFinite(updated.getTime())) metadata += ' · ' + updated.toLocaleDateString();
      label.appendChild(el('span', 'hint-block knowledge-chat-meta', metadata));
      row.appendChild(label); list.appendChild(row);
    });
    if (knowledgeChatOffset > 0) {
      var previous = knowledgeButton(pagination, 'knowledge-chat-previous', t('page.knowledge.previousChats'), function () {
        return loadKnowledgeChats(knowledgeChatOffsets.length > 1 ? knowledgeChatOffsets[knowledgeChatOffsets.length - 2] : 0);
      });
      previous.disabled = knowledgeBusy || knowledgeChatLoading;
    }
    if (knowledgeChatNextOffset !== null) {
      var next = knowledgeButton(pagination, 'knowledge-chat-next', t('page.knowledge.nextChats'), function () {
        return loadKnowledgeChats(knowledgeChatNextOffset);
      });
      next.disabled = knowledgeBusy || knowledgeChatLoading;
    }
  }
  function loadKnowledgeChats(offset) {
    if (!knowledgeActive || $('knowledge-chat-picker').hidden) return Promise.resolve();
    var collectionId = knowledgeActive, version = ++knowledgeChatVersion;
    offset = Number.isInteger(offset) && offset >= 0 ? offset : 0;
    knowledgeChats = []; knowledgeChatNextOffset = null; knowledgeChatLoading = true;
    paintKnowledgeChats();
    var query = ($('knowledge-chat-query').value || '').trim();
    var url = '/api/knowledge/chats?offset=' + offset + '&limit=100' + (query ? '&q=' + encodeURIComponent(query) : '');
    return knowledgeRequest(url).then(function (data) {
      if (version !== knowledgeChatVersion || knowledgeActive !== collectionId) return;
      knowledgeChats = Array.isArray(data.chats) ? data.chats.slice(0, 100) : [];
      if (offset === 0) knowledgeChatOffsets = [0];
      else if (offset > knowledgeChatOffset) knowledgeChatOffsets.push(offset);
      else knowledgeChatOffsets = knowledgeChatOffsets.filter(function (value) { return value <= offset; });
      knowledgeChatOffset = offset;
      knowledgeChatNextOffset = Number.isInteger(data.nextOffset) && data.nextOffset > offset ? data.nextOffset : null;
    }).catch(function (error) {
      if (version === knowledgeChatVersion && knowledgeActive === collectionId) knowledgeFailure(error);
    }).then(function () {
      if (version === knowledgeChatVersion && knowledgeActive === collectionId) {
        knowledgeChatLoading = false; paintKnowledgeChats();
      }
    });
  }
  $('knowledge-add-chats').addEventListener('click', function () {
    if (!knowledgeActive || knowledgeBusy) return;
    closeKnowledgeChats(); knowledgeError('');
    $('knowledge-chat-picker').hidden = false; $('knowledge-chat-query').value = '';
    knowledgeChatOffset = 0; knowledgeChatOffsets = [0]; knowledgeChatNextOffset = null;
    $('knowledge-chat-query').focus();
    return loadKnowledgeChats(0);
  });
  $('knowledge-chat-close').addEventListener('click', closeKnowledgeChats);
  $('knowledge-chat-query').addEventListener('input', function () {
    if (knowledgeBusy) return;
    clearTimeout(knowledgeChatFilterTimer); knowledgeChatVersion++;
    knowledgeChats = []; knowledgeChatNextOffset = null; knowledgeChatLoading = true; paintKnowledgeChats();
    knowledgeChatFilterTimer = setTimeout(function () { loadKnowledgeChats(0); }, 180);
  });
  $('knowledge-chat-import').addEventListener('click', function () {
    var ids = Object.keys(knowledgeChatSelected), collectionId = knowledgeActive, pickerVersion = knowledgeChatPickerVersion;
    if (!collectionId || knowledgeBusy || !ids.length) return;
    return mutateKnowledge(function () {
      knowledgeUploadProgress = t('page.knowledge.indexingChats'); knowledgeBusyControls();
      return knowledgeRequest(knowledgeCollectionUrl(collectionId) + '/chats', 'POST', { conversationIds: ids }).then(function (data) {
        var imported = Array.isArray(data.importedChats) ? data.importedChats : [], errors = Array.isArray(data.errors) ? data.errors : [];
        if (pickerVersion === knowledgeChatPickerVersion) {
          imported.forEach(function (chat) {
            if (!errors.some(function (error) { return error.conversationId === chat.id; })) delete knowledgeChatSelected[chat.id];
          });
        }
        if (knowledgeActive === collectionId) {
          knowledgeSearchVersion++; knowledgeReadVersion++;
          $('knowledge-results').textContent = ''; $('knowledge-read').textContent = '';
          knowledgeUploadResult = { collectionId: collectionId,
            label: t('page.knowledge.chatImportComplete', { added: imported.length, failed: errors.length }) };
          if (errors.length) knowledgeError(errors.slice(0, 8).map(function (error) {
            return (error.title || error.conversationId || '') + (error.fileName ? ' / ' + error.fileName : '') + ': ' + error.error;
          }).join('\n') + (errors.length > 8 ? '\n' + t('page.knowledge.moreUploadFailures', { count: errors.length - 8 }) : ''));
        }
        return refreshKnowledgeCollection(collectionId);
      }).catch(function (error) {
        if (knowledgeActive === collectionId) throw error;
      });
    });
  });
  function refreshKnowledgeCollection(collectionId) {
    var id = collectionId || knowledgeActive, version = ++knowledgeCatalogVersion;
    return knowledgeRequest('/api/knowledge/collections').then(function (d) {
      if (version !== knowledgeCatalogVersion) return;
      knowledgeCatalog = Array.isArray(d.collections) ? d.collections : knowledgeCatalog;
      paintKnowledgeCollections();
      if (knowledgeActive === id) return loadKnowledgeDocuments();
    });
  }
  function reindexKnowledgeDocument(doc) {
    function send() { return knowledgeRequest(knowledgeDocumentUrl(doc.collectionId, doc.id) + '/reindex', 'POST', {}); }
    var pending = /\.pdf$/i.test(doc.fileName || '') ? observeKnowledgePdf(send) : send();
    return pending.then(function () {
      if (knowledgeActive === doc.collectionId) {
        knowledgeSearchVersion++; knowledgeReadVersion++;
        $('knowledge-results').textContent = ''; $('knowledge-read').textContent = '';
        return refreshKnowledgeCollection();
      }
    }, function (error) {
      if (error.code === 'pdf_ocr_setup_failed' && knowledgeActive === doc.collectionId)
        knowledgeOcrRetry = function () { return reindexKnowledgeDocument(doc); };
      throw error;
    });
  }
  function mutateKnowledge(action) {
    if (knowledgeBusy) return Promise.resolve();
    knowledgeOcrRetry = null; knowledgeUploadResult = null;
    knowledgeBusy = true; knowledgeError(''); paintKnowledgeDocuments();
    return Promise.resolve().then(action).catch(function (error) {
      knowledgeFailure(error);
    }).then(function () {
      knowledgeBusy = false; knowledgeUploadProgress = ''; paintKnowledgeDocuments();
    });
  }
  $('knowledge-ocr-retry').addEventListener('click', function () {
    var action = knowledgeOcrRetry;
    if (action) return mutateKnowledge(action);
  });
  function knowledgeLocation(location) {
    if (!location) return '';
    var parts = [];
    if (location.label) parts.push(location.label);
    else if (location.page != null) parts.push(t('page.knowledge.page', { number: location.page }));
    if (location.section) parts.push(location.section);
    if (location.sheet) parts.push(location.sheet);
    if (location.row != null) parts.push(t('page.knowledge.row', { number: location.row }));
    if (location.startLine != null) parts.push(t('page.knowledge.line', { number: location.startLine }));
    var start = location.startSeconds != null ? location.startSeconds : location.startMilliseconds != null ? location.startMilliseconds / 1000 : null;
    var end = location.endSeconds != null ? location.endSeconds : location.endMilliseconds != null ? location.endMilliseconds / 1000 : null;
    if (start != null) parts.push(start + (end != null ? '–' + end : '') + ' s');
    return parts.join(' · ');
  }
  function paintKnowledgeResults(box, results, expanded) {
    box.textContent = '';
    if (!results.length) box.appendChild(el('p', 'hint-block', t('page.knowledge.noResults')));
    results.forEach(function (hit) {
      var row = el('article', 'knowledge-result');
      if (knowledgeSourceIdentity(hit) && knowledgeThumbnailKind(hit)) {
        var thumbnailLink = knowledgeSourceLink(row, hit);
        thumbnailLink.classList.add('knowledge-thumbnail-link');
        thumbnailLink.textContent = '';
        thumbnailLink.setAttribute('aria-label', t('page.knowledge.source') + ' · ' + (hit.relativePath || hit.fileName));
        knowledgeSourceThumbnail(thumbnailLink, hit);
      }
      row.appendChild(el('strong', '', hit.fileName));
      if (hit.relativePath && hit.relativePath !== hit.fileName) row.appendChild(el('div', 'knowledge-path hint-block', hit.relativePath));
      row.appendChild(el('div', 'hint-block', knowledgeLocation(hit.location)));
      row.appendChild(el('code', 'knowledge-reference', hit.reference));
      row.appendChild(el('pre', 'knowledge-text', hit.text));
      if (hit.truncated) row.appendChild(el('p', 'hint-block', t('page.knowledge.truncated')));
      var actions = el('div', 'knowledge-actions');
      knowledgeSourceLink(actions, hit);
      if (!expanded) knowledgeButton(actions, 'knowledge-expand', t('page.knowledge.read'), function () { readKnowledge(hit); });
      row.appendChild(actions); box.appendChild(row);
    });
  }
  function readKnowledge(hit) {
    var id = knowledgeActive, version = ++knowledgeReadVersion;
    knowledgeError('');
    $('knowledge-read').textContent = t('page.knowledge.loading');
    return knowledgeRequest('/api/knowledge/read', 'POST', {
      reference: hit.reference, collectionIds: [id], adjacentChunks: 1, maxCharacters: 12000
    }).then(function (d) {
      if (id !== knowledgeActive || version !== knowledgeReadVersion) return;
      paintKnowledgeResults($('knowledge-read'), d.results || [], true);
    }).catch(function (e) {
      if (id === knowledgeActive && version === knowledgeReadVersion) { $('knowledge-read').textContent = ''; knowledgeFailure(e); }
    });
  }
  $('knowledge-refresh').addEventListener('click', function () { loadKnowledge().catch(knowledgeFailure); });
  $('knowledge-close').addEventListener('click', closeSheets);
  $('knowledge-create').addEventListener('click', function () {
    var name = ($('knowledge-name').value || '').trim();
    if (!name) { knowledgeError(t('page.knowledge.nameRequired')); return; }
    return mutateKnowledge(function () {
      return knowledgeRequest('/api/knowledge/collections', 'POST', { name: name }).then(function (d) {
        $('knowledge-name').value = '';
        knowledgeActive = d.collection.id;
        return loadKnowledge();
      });
    });
  });
  $('knowledge-upload').addEventListener('click', function () { if (knowledgeActive && !knowledgeBusy) $('knowledge-file-input').click(); });
  $('knowledge-upload-folder').addEventListener('click', function () {
    if (!knowledgeActive || knowledgeBusy) return;
    if (!state.native || !state.knowledgeDirectory) { $('knowledge-folder-input').click(); return; }
    var id = knowledgeActive, requestId = Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
    var finishNative;
    var nativeFinished = new Promise(function (resolve) { finishNative = resolve; });
    knowledgeNativeUpload = { collectionId: id, requestId: requestId, finish: finishNative };
    knowledgeOcrRetry = null; knowledgeUploadResult = null; knowledgeBusy = true; knowledgeError('');
    knowledgeUploadProgress = t('page.knowledge.folderScanning'); paintKnowledgeDocuments();
    observeKnowledgePdf(function () {
      return post('/api/agent/events', { type: 'pick-knowledge-directory', collectionId: id, requestId: requestId }).then(function () { return nativeFinished; });
    }).catch(function (error) {
      if (!knowledgeNativeUpload || knowledgeNativeUpload.requestId !== requestId) return;
      knowledgeNativeUpload = null; knowledgeBusy = false; knowledgeUploadProgress = ''; paintKnowledgeDocuments(); knowledgeFailure(error);
    });
  });
  function knowledgeDirectoryProgress(progress) {
    if (!progress || !knowledgeNativeUpload || progress.requestId !== knowledgeNativeUpload.requestId
      || progress.collectionId !== knowledgeNativeUpload.collectionId) return false;
    knowledgeUploadProgress = progress.phase === 'scanning' ? t('page.knowledge.folderScanning')
      : t('page.knowledge.uploadProgress', { completed: progress.completed || 0, total: progress.total || 0 });
    knowledgeBusyControls();
    if (!progress.done) return true;
    var id = knowledgeNativeUpload.collectionId;
    knowledgeNativeUpload.finish(); knowledgeNativeUpload = null;
    if (!progress.cancelled) knowledgeUploadResult = { collectionId: id, label: t('page.knowledge.uploadComplete', { added: progress.imported || 0, failed: progress.failed || 0 }) };
    var errors = (progress.errors || []).map(function (failure) { return failure.fileName + ': ' +
      (failure.code === 'pdf_ocr_setup_failed' ? t('page.knowledge.setupFailed') : failure.error); });
    if (progress.error) errors.push(progress.error);
    if (Number.isInteger(progress.failed) && progress.failed > errors.length) errors.push(t('page.knowledge.moreUploadFailures', { count: progress.failed - errors.length }));
    refreshKnowledgeCollection(id).catch(knowledgeFailure).then(function () {
      knowledgeBusy = false; knowledgeUploadProgress = ''; paintKnowledgeDocuments();
      if (knowledgeActive === id && errors.length) knowledgeError(errors.join('\n'));
    });
    return true;
  }
  function chooseKnowledgeFiles(e) {
    var files = Array.prototype.slice.call(e.target.files || []), id = knowledgeActive;
    e.target.value = '';
    if (!files.length || !id || knowledgeBusy) return;
    return mutateKnowledge(function () { return uploadKnowledgeFiles(id, files); });
  }
  $('knowledge-file-input').addEventListener('change', chooseKnowledgeFiles);
  $('knowledge-folder-input').addEventListener('change', chooseKnowledgeFiles);
  function uploadKnowledgeFiles(id, files) {
    var batches = [], batch = [], bytes = 0, errors = [], retryFiles = [], completed = 0, imported = 0;
    files.forEach(function (file) {
      var size = Number.isFinite(file.size) ? file.size : 0;
      if (size > 64 * 1024 * 1024) {
        errors.push((file.webkitRelativePath || file.name) + ': ' + t('page.knowledge.fileTooLarge'));
        completed++; return;
      }
      if (batch.length && (batch.length >= 16 || bytes + size > 120 * 1024 * 1024)) {
        batches.push(batch); batch = []; bytes = 0;
      }
      batch.push(file); bytes += size;
    });
    if (batch.length) batches.push(batch);
    function sendBatch(selected) {
      knowledgeUploadProgress = t('page.knowledge.uploadProgress', { completed: completed, total: files.length });
      knowledgeBusyControls();
      function send() {
        var form = new FormData();
        selected.forEach(function (file, index) {
          form.append('files', file, file.name);
          // Multipart encodes quotes in filenames. Exact path metadata also preserves
          // ordinary filenames without confusing a literal %22 with an escaped quote.
          form.append('relativePath' + index, file.webkitRelativePath || file.name);
        });
        return knowledgeRequest(knowledgeCollectionUrl(id) + '/documents', 'POST', form);
      }
      var pending = selected.some(function (file) { return /\.pdf$/i.test(file.name || '') || file.type === 'application/pdf'; })
        ? observeKnowledgePdf(send) : send();
      return pending.then(function (d) {
        imported += Array.isArray(d.documents) ? d.documents.length : 0;
        (d.errors || []).forEach(function (failure) {
          var file = Number.isInteger(failure.fileIndex) ? selected[failure.fileIndex] : null;
          errors.push((file && (file.webkitRelativePath || file.name) || failure.fileName) + ': ' +
            (failure.code === 'pdf_ocr_setup_failed' ? t('page.knowledge.setupFailed') : failure.error));
          // Only a confirmed uncommitted input can be safely retried. Keep its full
          // browser path with the original File, including duplicate basenames.
          if (failure.code === 'pdf_ocr_setup_failed' && file) retryFiles.push(file);
        });
        completed += selected.length;
      });
    }
    var pending = Promise.resolve();
    batches.forEach(function (selected) { pending = pending.then(function () { return sendBatch(selected); }); });
    return pending.catch(function (error) {
      errors.push(t('page.knowledge.uploadStopped', { completed: completed, total: files.length, error: error.message || String(error) }));
    }).then(function () {
      knowledgeUploadResult = { collectionId: id, label: t('page.knowledge.uploadComplete', { added: imported, failed: Math.max(0, files.length - imported) }) };
      if (knowledgeActive === id && retryFiles.length) knowledgeOcrRetry = function () { return uploadKnowledgeFiles(id, retryFiles); };
      return refreshKnowledgeCollection(id).then(function () { if (knowledgeActive === id && errors.length) knowledgeError(errors.join('\n')); });
    });
  }
  $('knowledge-collection-filter').addEventListener('input', paintKnowledgeCollections);
  $('knowledge-use-active').addEventListener('change', function () {
    if (knowledgeActive) setKnowledgeCollectionSelected(knowledgeActive, $('knowledge-use-active').checked);
  });
  $('knowledge-file-query').addEventListener('input', function () {
    clearTimeout(knowledgeFilterTimer);
    // Invalidate the in-flight page immediately, before the debounced request.
    knowledgeDocumentVersion++;
    knowledgeFilterTimer = setTimeout(function () { loadKnowledgeDocuments(); }, 250);
  });
  $('knowledge-file-query').addEventListener('keydown', function (e) {
    if (e.key === 'Enter') { e.preventDefault(); clearTimeout(knowledgeFilterTimer); loadKnowledgeDocuments(); }
  });
  ['knowledge-type', 'knowledge-sort'].forEach(function (id) { $(id).addEventListener('change', function () {
    clearTimeout(knowledgeFilterTimer); loadKnowledgeDocuments();
  }); });
  function searchKnowledge() {
    var id = knowledgeActive, query = ($('knowledge-query').value || '').trim();
    if (!id || !query) return;
    var version = ++knowledgeSearchVersion;
    knowledgeReadVersion++;
    knowledgeError(''); $('knowledge-read').textContent = '';
    $('knowledge-results').textContent = t('page.knowledge.loading');
    return knowledgeRequest('/api/knowledge/search', 'POST', { query: query, collectionIds: [id], limit: 8, maxCharacters: 12000 }).then(function (d) {
      if (id !== knowledgeActive || version !== knowledgeSearchVersion) return;
      paintKnowledgeResults($('knowledge-results'), d.results || [], false);
    }).catch(function (e) {
      if (id === knowledgeActive && version === knowledgeSearchVersion) { $('knowledge-results').textContent = ''; knowledgeFailure(e); }
    });
  }
  $('knowledge-search').addEventListener('click', searchKnowledge);
  $('knowledge-query').addEventListener('keydown', function (e) { if (e.key === 'Enter') { e.preventDefault(); searchKnowledge(); } });

  // ---- skills --------------------------------------------------------------
  //
  // Two switches, and they answer different questions. The one on each skill row is
  // "use this one in THIS chat"; the one at the top of the list is whether the
  // feature exists at all. The second is a setting rather than a chat property
  // because it is not a per-conversation decision: with twelve skills declaring
  // themselves, having them on costs thousands of prompt tokens on every turn of
  // every chat, and a user who wants a plain assistant wants it for good.
  //
  // It is enforced on the host, not here. The page not sending `skills` would be a
  // request nobody checked; ServerHostingOptions.SkillsEnabled makes the request
  // planner build no plan, so no skill is declared, none is reachable, and a stale
  // page that still names one changes nothing.
  function skillsOn() {
    return !(state.settings && state.settings.skillsEnabled === false);
  }

  var skillControls = [];
  var skillRemovals = Object.create(null);
  var skillsLoadVersion = 0;
  var skillSettingsVersion = 0;
  var skillsCatalogLoaded = false;
  var skillsMasterBusy = false;
  var detailSkill = null;

  function skillsError(message) {
    var line = $('skills-error');
    line.textContent = message || '';
    line.style.display = message ? '' : 'none';
    if (message && typeof line.scrollIntoView === 'function') line.scrollIntoView({ block: 'nearest' });
  }
  function syncSkillControls() {
    (skillControls || []).forEach(function (control) {
      control.box.checked = state.skills.indexOf(control.name) >= 0;
      control.box.disabled = !skillsOn() || skillsMasterBusy || !!skillRemovals[control.name];
      control.remove.disabled = !!skillRemovals[control.name];
      control.info.disabled = !!skillRemovals[control.name];
    });
    if (detailSkill) {
      var removed = !state.catalogSkills.some(function (s) { return s.name === detailSkill.name; });
      $('skill-on').checked = state.skills.indexOf(detailSkill.name) >= 0;
      $('skill-on').disabled = removed || !skillsOn() || skillsMasterBusy || !!skillRemovals[detailSkill.name];
      $('skill-remove').disabled = removed || !!skillRemovals[detailSkill.name];
    }
  }
  function setSkillSelected(skill, on) {
    if (!skillsOn() || skillsMasterBusy || skillRemovals[skill.name]
      || !state.catalogSkills.some(function (s) { return s.name === skill.name; })) {
      syncSkillControls(); return;
    }
    var i = state.skills.indexOf(skill.name);
    if (on && i < 0) state.skills.push(skill.name);
    if (!on && i >= 0) state.skills.splice(i, 1);
    state.skillSelectionExplicit = true;
    paintSkillChips();
  }

  function paintSkillsMaster() {
    var box = $('skills-master');
    if (!box) return;
    var on = skillsOn();
    box.checked = on;
    box.disabled = skillsMasterBusy;
    var label = $('skills-master-label');
    if (label) label.textContent = on ? t('page.skills.on') : t('page.skills.off');
    var list = $('skills-list');
    if (list) list.className = on ? '' : 'off';
    var add = $('skill-add');
    if (add) add.style.display = on ? '' : 'none';
    syncSkillControls();
  }

  function setSkillsEnabled(on) {
    if (skillsMasterBusy) { paintSkillsMaster(); return; }
    var previous = { on: skillsOn(), skills: state.skills.slice(), explicit: state.skillSelectionExplicit,
      conversation: state.conversation };
    skillsMasterBusy = true;
    skillSettingsVersion++;
    skillsError('');
    var next = Object.assign({}, state.settings || {}, { skillsEnabled: !!on });
    // Painted from the intent first: the round trip is a loopback POST, but the
    // switch must not sit in its old position while it happens.
    state.settings = next;
    state.skillSelectionExplicit = !on;
    if (!on) { state.skills = []; paintSkillChips(); }
    paintSkillsMaster();
    return post('/api/agent/settings', next)
      .then(function (r) { return r.json(); })
      .then(function (saved) {
        state.settings = saved || next;
        if (!skillsOn()) {
          state.skills = [];
          state.skillSelectionExplicit = true;
          paintSkillChips();
        }
      })
      .catch(function (e) {
        state.settings = Object.assign({}, state.settings || {}, { skillsEnabled: previous.on });
        if (state.conversation === previous.conversation) {
          state.skills = previous.skills.filter(function (name) {
            return !skillsCatalogLoaded || state.catalogSkills.some(function (skill) { return skill.name === name; });
          });
          state.skillSelectionExplicit = previous.explicit;
        }
        skillsError(t('page.skills.saveFailed', { error: (e && e.message) || e }));
      }).then(function () {
        skillsMasterBusy = false;
        skillSettingsVersion++;
        paintSkillChips();
        paintSkillsMaster();
      });
  }

  (function () {
    var box = $('skills-master');
    if (box) box.addEventListener('change', function () { setSkillsEnabled(box.checked); });
  })();

  // ---- MCP servers ---------------------------------------------------------
  //
  // Programs and services that give the model tools. The host owns the list (the catalog,
  // the user's own servers and what is on, /api/agent/mcp); a switch starts or stops the
  // server before the answer comes back, which is why the row says "Starting..." meanwhile:
  // a first start can spend a minute downloading the server. The user can also add a
  // server (a program or a URL), edit one (for a catalog server, their own copy of it),
  // delete one (a catalog server only leaves the list, and can be restored), and import a
  // whole mcpServers document as Claude Desktop or Cursor writes it.
  var mcpSheet = { servers: [], removed: [], canStartLocal: true, workspace: '', storeError: '', loaded: false };
  // What a server is doing while a request about it is out, by id: the key of its state line.
  // Its row's controls wait meanwhile.
  var mcpBusy = {};
  // The row whose Delete or Reset waits for a second tap: { id, action }.
  var mcpConfirm = null;
  // Bumped by every answer to a change, so a list read that started before it is not painted.
  var mcpVersion = 0;
  function mcpJson(r) {
    return r.json().catch(function () { return {}; }).then(function (d) {
      if (!r.ok) throw new Error((d && d.error) || ('HTTP ' + r.status));
      return d;
    });
  }
  function mcpSend(method, url, body) {
    var init = { method: method, headers: { 'Content-Type': 'application/json' } };
    if (body !== undefined) init.body = typeof body === 'string' ? body : JSON.stringify(body);
    return fetch(url, init).then(mcpJson);
  }
  function mcpServerUrl(id) { return '/api/agent/mcp/servers/' + encodeURIComponent(id); }
  function mcpFind(id) { return mcpSheet.servers.filter(function (s) { return s.id === id; })[0] || null; }
  function mcpError(message) {
    var box = $('mcp-error');
    box.textContent = message || '';
    box.style.display = message ? '' : 'none';
  }
  function applyMcp(d) {
    mcpSheet.servers = (d && d.servers) || [];
    mcpSheet.removed = (d && d.removed) || [];
    mcpSheet.canStartLocal = !!(d && d.canStartLocal);
    mcpSheet.workspace = (d && d.workspace) || '';
    mcpSheet.storeError = (d && d.storeError) || '';
    mcpSheet.loaded = true;
    if (mcpConfirm && !mcpFind(mcpConfirm.id)) mcpConfirm = null;
    paintMcpList();
    return d;
  }
  // What a notice asks for is allowed outside this page: while the sheet shows one, the list is
  // read again, and painted when the notices are no longer the same.
  var mcpWatch = null;
  function mcpNotices(d) {
    return ((d && d.servers) || []).filter(function (s) { return s.notice; })
      .map(function (s) { return s.id + ' ' + s.notice.page; }).join('\n');
  }
  function watchMcpNotices() {
    clearTimeout(mcpWatch);
    var shown = mcpNotices(mcpSheet);
    if (!shown) return;
    mcpWatch = setTimeout(function () {
      if (!$('mcp-sheet').classList.contains('on')) return;
      var version = mcpVersion;
      fetch('/api/agent/mcp').then(mcpJson).then(function (d) {
        if (version === mcpVersion && mcpNotices(d) !== shown) applyMcp(d); else watchMcpNotices();
      }).catch(function () {});
    }, 2000);
  }
  // The list as a change left it: newer than any read still out. An answer without one
  // (an older host) is followed by a read.
  function mcpChanged(d) {
    mcpVersion++;
    if (d && Array.isArray(d.servers)) return applyMcp(d);
    paintMcpList();
    loadMcp().catch(function () {});
    return d;
  }
  function loadMcp() {
    var version = mcpVersion;
    return fetch('/api/agent/mcp').then(mcpJson).then(function (d) {
      return version === mcpVersion ? applyMcp(d) : d;
    });
  }
  function mcpWhere(s) {
    if (s.remote) return t('page.mcp.remote');
    if (s.transport === 'builtin') return t('page.mcp.builtin');
    return s.usesNetwork ? t('page.mcp.localWeb') : t('page.mcp.local');
  }
  function mcpStateLine(s) {
    if (mcpBusy[s.id]) return t(mcpBusy[s.id]);
    if (s.enabled && s.connected) {
      var line = t('page.mcp.on', { count: s.tools });
      return s.usesWorkspace && mcpSheet.workspace ? line + ' · ' + t('page.mcp.workspace', { path: mcpSheet.workspace }) : line;
    }
    if (s.enabled) return t('page.mcp.failed', { error: s.error || '' });
    if (s.unavailable) {
      if (!mcpSheet.canStartLocal && s.transport === 'stdio') return t('page.mcp.desktopOnly');
      if (!mcpSheet.canStartLocal && s.transport === 'builtin') return t('page.mcp.computerOnly');
      return t('page.mcp.unavailable', { reason: s.unavailable });
    }
    return '';
  }
  // The pages of macOS's settings a notice names: what is allowed there, and the page's name.
  var MCP_SETTINGS = {
    'protection-override': ['page.mcp.access.eachApp', 'page.mcp.settings.protectionOverride'],
    'accessibility': ['page.mcp.access.apps', 'page.mcp.settings.accessibility'],
    'screen-audio-recording': ['page.mcp.access.pictures', 'page.mcp.settings.screenAudioRecording'],
    'screen-recording': ['page.mcp.access.pictures', 'page.mcp.settings.screenRecording']
  };
  // What the user still has to allow for a server that is on; one we have no words for comes in English.
  function mcpNoticeLine(s) {
    if (!s.notice || mcpBusy[s.id]) return '';
    var known = MCP_SETTINGS[s.notice.page];
    return known ? t(known[0], { program: s.notice.program, page: t(known[1]) }) : s.notice.text;
  }
  // Where a row came from, when it is not simply the catalog's.
  function mcpBadge(s) {
    if (s.source === 'config') return t('page.mcp.badge.config');
    if (s.customized) return t('page.mcp.badge.edited');
    if (s.source === 'custom') return t('page.mcp.badge.custom');
    return '';
  }
  function mcpButton(cls, label, named, action) {
    var b = el('button', 'mini quiet ' + cls, label);
    b.type = 'button';
    if (named) b.setAttribute('aria-label', named);
    b.addEventListener('click', action);
    return b;
  }
  // Delete (or, for a catalog server, Remove) and Reset ask once more on the row itself:
  // the question, then the action and Cancel.
  function mcpRowActions(s, name, busy) {
    var box = el('div', 'mcp-actions');
    var buttons = [];
    if (mcpConfirm && mcpConfirm.id === s.id) {
      var reset = mcpConfirm.action === 'reset';
      var question = reset ? t('page.mcp.confirmReset', { name: name })
        : s.catalog ? t('page.mcp.confirmRemove', { name: name }) : t('page.mcp.confirmDelete', { name: name });
      var ask = el('div', 'mcp-confirm', question);
      ask.setAttribute('role', 'alert');
      box.appendChild(ask);
      var label = reset ? t('page.mcp.action.reset') : s.catalog ? t('page.mcp.action.remove') : t('page.mcp.action.delete');
      buttons.push(mcpButton('mcp-yes mcp-danger', label, '', function () {
        mcpConfirm = null;
        if (reset) restoreMcp(s.id, 'page.mcp.resetting'); else deleteMcp(s);
      }));
      buttons.push(mcpButton('mcp-no', t('page.mcp.action.cancel'), '', function () {
        mcpConfirm = null;
        paintMcpList();
      }));
    } else {
      buttons.push(mcpButton('mcp-edit', t('page.mcp.action.edit'), t('page.mcp.action.editNamed', { name: name }),
        function () { openMcpEditor(s); }));
      if (s.customized) {
        buttons.push(mcpButton('mcp-reset', t('page.mcp.action.reset'), t('page.mcp.action.resetNamed', { name: name }),
          function () { mcpConfirm = { id: s.id, action: 'reset' }; paintMcpList(); }));
      }
      buttons.push(mcpButton('mcp-delete mcp-danger',
        s.catalog ? t('page.mcp.action.remove') : t('page.mcp.action.delete'),
        s.catalog ? t('page.mcp.action.removeNamed', { name: name }) : t('page.mcp.action.deleteNamed', { name: name }),
        function () { mcpConfirm = { id: s.id, action: 'delete' }; paintMcpList(); }));
    }
    var row = el('div', 'mcp-buttons');
    buttons.forEach(function (b) { b.disabled = busy; row.appendChild(b); });
    box.appendChild(row);
    return box;
  }
  function paintMcpList() {
    var list = $('mcp-list');
    list.innerHTML = '';
    // Adding and changing servers needs the user's servers file; one that could not be read
    // is kept as it is, and the host refuses every change until it is fixed.
    var manage = mcpSheet.loaded && !mcpSheet.storeError;
    mcpSheet.servers.forEach(function (s) {
      var name = s.name || s.id;
      var busy = !!mcpBusy[s.id];
      var row = el('div', 'skillrow mcp-row');
      row.setAttribute('data-mcp', s.id);
      var meta = el('div', 'meta');
      var title = el('div', 'nm');
      title.appendChild(el('span', 'mcp-name', name));
      var badge = mcpBadge(s);
      if (badge) title.appendChild(el('span', 'mcp-badge', badge));
      meta.appendChild(title);
      meta.appendChild(el('div', 'ds', s.description || ''));
      meta.appendChild(el('div', 'ds mcp-where', mcpWhere(s)));
      var stateLine = mcpStateLine(s);
      if (stateLine) meta.appendChild(el('div', 'ds mcp-state' + (s.enabled && !s.connected && !busy ? ' bad' : ''), stateLine));
      var noticeLine = mcpNoticeLine(s);
      if (noticeLine) meta.appendChild(el('div', 'ds mcp-state mcp-notice bad', noticeLine));
      if (manage && s.editable) meta.appendChild(mcpRowActions(s, name, busy));
      row.appendChild(meta);
      var choice = el('label', 'switch mcp-choice');
      var box = el('input', 'mcp-toggle');
      box.type = 'checkbox';
      box.checked = !!s.enabled;
      // Any server can be turned on, the user's own included, unless it cannot start here.
      box.disabled = busy || (!s.enabled && !!s.unavailable);
      box.setAttribute('aria-label', t('page.mcp.use', { name: name }));
      box.addEventListener('change', function () { switchMcp(s, box.checked); });
      choice.appendChild(box);
      choice.appendChild(el('span', 'track'));
      row.appendChild(choice);
      list.appendChild(row);
    });
    paintMcpRemoved(manage);
    $('mcp-manage').style.display = manage ? '' : 'none';
    var stored = $('mcp-store-error');
    stored.textContent = mcpSheet.storeError ? t('page.mcp.storeError', { error: mcpSheet.storeError }) : '';
    stored.style.display = mcpSheet.storeError ? '' : 'none';
    watchMcpNotices();
  }
  // The catalog servers the user took off the list, each with a way back.
  function paintMcpRemoved(manage) {
    var section = $('mcp-removed'), list = $('mcp-removed-list');
    list.innerHTML = '';
    var shown = manage && mcpSheet.removed.length > 0;
    section.style.display = shown ? '' : 'none';
    if (!shown) return;
    mcpSheet.removed.forEach(function (r) {
      var name = r.name || r.id;
      var row = el('div', 'skillrow mcp-row mcp-removed-row');
      row.setAttribute('data-mcp-removed', r.id);
      var meta = el('div', 'meta');
      meta.appendChild(el('div', 'nm', name));
      if (r.description) meta.appendChild(el('div', 'ds', r.description));
      if (mcpBusy[r.id]) meta.appendChild(el('div', 'ds mcp-state', t(mcpBusy[r.id])));
      row.appendChild(meta);
      var back = mcpButton('mcp-restore', t('page.mcp.action.restore'), t('page.mcp.action.restoreNamed', { name: name }),
        function () { restoreMcp(r.id, 'page.mcp.restoring'); });
      back.disabled = !!mcpBusy[r.id];
      row.appendChild(back);
      list.appendChild(row);
    });
  }
  // One request that changes a server: its row says what is happening and waits, and the
  // answer -- the whole list again -- is painted when it comes.
  function mcpChange(id, busyKey, request) {
    if (mcpBusy[id]) return Promise.resolve();
    mcpBusy[id] = busyKey;
    mcpError('');
    paintMcpList();
    return request().then(function (d) {
      delete mcpBusy[id];
      mcpChanged(d);
    }).catch(function (e) {
      delete mcpBusy[id];
      mcpError(t('page.mcp.switchFailed', { error: (e && e.message) || e }));
      return loadMcp().catch(function () { paintMcpList(); });
    });
  }
  function switchMcp(s, on) {
    return mcpChange(s.id, on ? 'page.mcp.starting' : 'page.mcp.stopping', function () {
      return mcpSend('POST', '/api/agent/mcp/' + encodeURIComponent(s.id), { enabled: on });
    });
  }
  // A custom server is deleted; a catalog server leaves the list until it is restored.
  function deleteMcp(s) {
    return mcpChange(s.id, 'page.mcp.removing', function () { return mcpSend('DELETE', mcpServerUrl(s.id)); });
  }
  // Puts a removed catalog server back, and drops the user's edit of one (Reset).
  function restoreMcp(id, busyKey) {
    return mcpChange(id, busyKey, function () { return mcpSend('POST', mcpServerUrl(id) + '/restore'); });
  }

  // ---- the MCP server editor -------------------------------------------------
  //
  // One sheet for adding a server, editing one and importing an mcpServers document. The
  // form writes the server object the host keeps ({command, args, env}, {url, headers} or
  // {builtin}, and the tool filters); "Edit as JSON" shows the whole object as text instead, for the
  // keys the form has no field for -- which the form keeps as it found them.
  var MCP_ID = /^[A-Za-z0-9][A-Za-z0-9_.\-]{0,47}$/;
  var mcpEdit = { mode: 'add', id: null, base: {}, json: false, replace: null, loading: false, saving: false, version: 0 };
  function mcpEditMessage(error, status) {
    var box = $('mcp-edit-error');
    box.textContent = error || '';
    box.style.display = error ? '' : 'none';
    $('mcp-edit-status').textContent = status || '';
  }
  function mcpField(id) { return String($(id).value || '').trim(); }
  function mcpLines(text) {
    return String(text || '').split('\n').map(function (line) { return line.trim(); })
      .filter(function (line) { return line.length > 0; });
  }
  function mcpItems(text) {
    return String(text || '').split(',').map(function (item) { return item.trim(); })
      .filter(function (item) { return item.length > 0; });
  }
  function mcpPairs(map, separator) {
    if (!map || typeof map !== 'object' || Array.isArray(map)) return '';
    return Object.keys(map).map(function (k) { return k + separator + map[k]; }).join('\n');
  }
  // What the host lists for a server that was given no description of its own.
  function mcpSummary(server) {
    if (typeof server.url === 'string') return server.url;
    if (typeof server.builtin === 'string') return "TensorSharp's own " + server.builtin + ' server';
    var words = [];
    if (typeof server.command === 'string') words.push(server.command);
    if (Array.isArray(server.args)) server.args.forEach(function (a) { if (typeof a === 'string') words.push(a); });
    var text = words.join(' ');
    return text.length > 120 ? text.slice(0, 117) + '...' : text;
  }
  function mcpRemoteKind() { return !!$('mcp-edit-kind-remote').checked; }
  function showMcpKind() {
    var builtin = !!mcpEdit.base.builtin, remote = !builtin && mcpRemoteKind(), local = !builtin && !remote;
    $('mcp-edit-builtin').style.display = builtin ? '' : 'none';
    $('mcp-edit-kinds').style.display = builtin ? 'none' : '';
    $('mcp-edit-placeholders').style.display = builtin ? 'none' : '';
    $('mcp-edit-local').style.display = local ? '' : 'none';
    $('mcp-edit-remote').style.display = remote ? '' : 'none';
    $('mcp-edit-phone').style.display = local && !mcpSheet.canStartLocal ? '' : 'none';
  }
  // The form as a server object, over the keys of the object the editor was opened with
  // (startupTimeoutSec, toolTimeoutSec, cwd, envVars ...) that the form does not show.
  function mcpFormToServer() {
    var server = {};
    Object.keys(mcpEdit.base).forEach(function (k) { server[k] = mcpEdit.base[k]; });
    ['type', 'command', 'args', 'env', 'url', 'headers', 'enabledTools', 'disabledTools'].forEach(function (k) { delete server[k]; });
    if (server.builtin) {
      // Only the choice of its tools is in the form.
    } else if (mcpRemoteKind()) {
      server.url = mcpField('mcp-edit-url');
      var headers = {}, anyHeader = false;
      mcpLines($('mcp-edit-headers').value).forEach(function (line) {
        var at = line.indexOf(':');
        if (at > 0) { headers[line.slice(0, at).trim()] = line.slice(at + 1).trim(); anyHeader = true; }
      });
      if (anyHeader) server.headers = headers;
      // Only a process has a working folder and inherits variables.
      delete server.cwd;
      delete server.envVars;
    } else {
      server.command = mcpField('mcp-edit-command');
      var args = mcpLines($('mcp-edit-args').value);
      if (args.length) server.args = args;
      var env = {}, anyEnv = false;
      mcpLines($('mcp-edit-env').value).forEach(function (line) {
        var at = line.indexOf('=');
        if (at > 0) { env[line.slice(0, at).trim()] = line.slice(at + 1); anyEnv = true; }
      });
      if (anyEnv) server.env = env;
    }
    var only = mcpItems($('mcp-edit-enabled-tools').value);
    if (only.length) server.enabledTools = only;
    var never = mcpItems($('mcp-edit-disabled-tools').value);
    if (never.length) server.disabledTools = never;
    return server;
  }
  function mcpServerToForm(server) {
    var b = server && typeof server === 'object' && !Array.isArray(server) ? server : {};
    mcpEdit.base = b;
    var remote = b.type === 'http' || (typeof b.url === 'string' && !b.command);
    $('mcp-edit-kind-remote').checked = remote;
    $('mcp-edit-kind-local').checked = !remote;
    $('mcp-edit-command').value = typeof b.command === 'string' ? b.command : '';
    $('mcp-edit-args').value = Array.isArray(b.args) ? b.args.join('\n') : '';
    $('mcp-edit-env').value = mcpPairs(b.env, '=');
    $('mcp-edit-url').value = typeof b.url === 'string' ? b.url : '';
    $('mcp-edit-headers').value = mcpPairs(b.headers, ': ');
    $('mcp-edit-enabled-tools').value = Array.isArray(b.enabledTools) ? b.enabledTools.join(', ') : '';
    $('mcp-edit-disabled-tools').value = Array.isArray(b.disabledTools) ? b.disabledTools.join(', ') : '';
    showMcpKind();
  }
  function showMcpJson(on) {
    mcpEdit.json = on;
    $('mcp-edit-fields').style.display = on ? 'none' : '';
    $('mcp-edit-json-field').style.display = on ? '' : 'none';
    $('mcp-edit-json-toggle').textContent = on ? t('page.mcp.edit.asForm') : t('page.mcp.edit.asJson');
  }
  // The JSON box as a server object, or null with the reason shown.
  function mcpParseServer() {
    var server;
    try {
      server = JSON.parse(String($('mcp-edit-json').value || ''));
    } catch (e) {
      mcpEditMessage(t('page.mcp.edit.badJson', { error: (e && e.message) || e }), '');
      return null;
    }
    if (!server || typeof server !== 'object' || Array.isArray(server)) {
      mcpEditMessage(t('page.mcp.edit.notObject'), '');
      return null;
    }
    return server;
  }
  function toggleMcpJson() {
    if (!mcpEdit.json) {
      $('mcp-edit-json').value = JSON.stringify(mcpFormToServer(), null, 2);
      mcpEditMessage('', '');
      showMcpJson(true);
      return;
    }
    var server = mcpParseServer();
    if (!server) return;
    mcpEditMessage('', '');
    mcpServerToForm(server);
    showMcpJson(false);
  }
  function paintMcpSave() {
    var save = $('mcp-edit-save');
    if (mcpEdit.mode === 'import') {
      save.textContent = t('page.mcp.import.save');
    } else {
      // Saving starts a new server and restarts a running one; one that is off stays off.
      var row = mcpEdit.id ? mcpFind(mcpEdit.id) : null;
      save.textContent = !row || row.enabled ? t('page.mcp.edit.saveStart') : t('page.mcp.edit.save');
    }
    save.disabled = mcpEdit.saving || mcpEdit.loading;
  }
  function mcpEditorOpen() { return $('mcp-edit-sheet').classList.contains('on'); }
  function backToMcpSheet() {
    closeSheets();
    openSheet('mcp-sheet');
    paintMcpList();
  }
  function openMcpEditorSheet(mode, title) {
    mcpEdit.version++;
    mcpEdit.mode = mode;
    mcpEdit.replace = null;
    mcpConfirm = null;
    mcpEdit.loading = false;
    mcpEdit.saving = false;
    mcpEditMessage('', '');
    $('mcp-edit-title').textContent = title;
    var json = $('mcp-edit-json-label');
    json.textContent = mode === 'import' ? t('page.mcp.import.label') : t('page.mcp.edit.jsonLabel');
    $('mcp-edit-names').style.display = mode === 'import' ? 'none' : '';
    $('mcp-edit-json-toggle').style.display = mode === 'import' ? 'none' : '';
    closeSheets();
    openSheet('mcp-edit-sheet');
  }
  // A new server (row null) or an existing one; for a catalog server the edit is the
  // user's own copy of it, which Reset drops.
  function openMcpEditor(row) {
    var adding = !row;
    openMcpEditorSheet(adding ? 'add' : 'edit',
      adding ? t('page.mcp.edit.addTitle') : t('page.mcp.edit.editTitle', { name: row.name || row.id }));
    mcpEdit.id = adding ? null : row.id;
    var id = $('mcp-edit-id');
    id.value = adding ? '' : row.id;
    id.disabled = !adding;
    var name = $('mcp-edit-name'), description = $('mcp-edit-desc');
    name.value = '';
    description.value = '';
    name.placeholder = '';
    description.placeholder = '';
    $('mcp-edit-note').textContent = row && row.catalog ? t('page.mcp.edit.catalogNote') : '';
    showMcpJson(false);
    if (adding) {
      // A phone cannot start a program, so a new server there is a URL unless the user says otherwise.
      mcpServerToForm(mcpSheet.canStartLocal ? { command: 'npx' } : { url: '' });
      paintMcpSave();
      return Promise.resolve();
    }
    mcpServerToForm({});
    mcpEdit.loading = true;
    paintMcpSave();
    mcpEditMessage('', t('page.mcp.edit.loading'));
    var version = mcpEdit.version;
    return mcpSend('GET', mcpServerUrl(row.id)).then(function (d) {
      if (version !== mcpEdit.version) return;
      var server = (d && d.server) || {};
      mcpServerToForm(server);
      // The fields hold only what the user chose: a catalog server's own name and
      // description, and a custom one's defaults (its id, its command line), are what
      // an empty field gives, so they are shown as placeholders and never saved over.
      var plain = row.catalog && !row.customized;
      var shownName = (d && d.name) || row.name || '', shownDescription = (d && d.description) || '';
      name.value = plain || shownName === row.id ? '' : shownName;
      description.value = plain || (!row.catalog && shownDescription === mcpSummary(server)) ? '' : shownDescription;
      name.placeholder = plain ? shownName : '';
      description.placeholder = plain ? shownDescription : '';
      mcpEdit.loading = false;
      mcpEditMessage('', '');
      paintMcpSave();
    }).catch(function (e) {
      // Save stays off: an object that was never read would replace the saved one.
      if (version === mcpEdit.version) mcpEditMessage(t('page.mcp.edit.loadFailed', { error: (e && e.message) || e }), '');
    });
  }
  function openMcpImport() {
    openMcpEditorSheet('import', t('page.mcp.import.title'));
    mcpEdit.id = null;
    mcpEdit.base = {};
    $('mcp-edit-note').textContent = t('page.mcp.import.help');
    showMcpJson(true);
    $('mcp-edit-json').value = '{\n  "mcpServers": {\n  }\n}';
    paintMcpSave();
  }
  // Warnings (keys this host does not read) and a server that was saved but did not start.
  function mcpSaveNotes(d) {
    var notes = [];
    if (d && d.warnings && d.warnings.length) notes.push(t('page.mcp.edit.ignored', { keys: d.warnings.join(', ') }));
    if (d && d.error) notes.push(t('page.mcp.edit.notStarted', { error: d.error }));
    return notes.join('\n');
  }
  function saveMcpEditor() {
    if (mcpEdit.saving || mcpEdit.loading) return Promise.resolve();
    if (mcpEdit.mode === 'import') return importMcp();
    var id = mcpEdit.id || mcpField('mcp-edit-id');
    if (!MCP_ID.test(id)) { mcpEditMessage(t('page.mcp.edit.badId'), ''); return Promise.resolve(); }
    var server = mcpEdit.json ? mcpParseServer() : mcpFormToServer();
    if (!server) return Promise.resolve();
    if (mcpBusy[id]) return Promise.resolve();
    // Adding a name that is taken replaces that server's settings: said once, then done on the second Save.
    var taken = mcpFind(id) || mcpSheet.removed.some(function (r) { return r.id === id; });
    if (mcpEdit.mode === 'add' && taken && mcpEdit.replace !== id) {
      mcpEdit.replace = id;
      mcpEditMessage(t('page.mcp.edit.exists', { id: id }), '');
      return Promise.resolve();
    }
    var row = mcpFind(id);
    var starts = !row || row.enabled;
    var name = mcpField('mcp-edit-name'), description = mcpField('mcp-edit-desc');
    var version = mcpEdit.version;
    mcpEdit.saving = true;
    mcpBusy[id] = 'page.mcp.saving';
    mcpError('');
    paintMcpList();
    paintMcpSave();
    mcpEditMessage('', starts ? t('page.mcp.edit.savingStart') : t('page.mcp.saving'));
    return mcpSend('PUT', mcpServerUrl(id), { server: server, name: name || null, description: description || null })
      .then(function (d) {
        delete mcpBusy[id];
        mcpChanged(d && d.mcp);
        if (version !== mcpEdit.version) return;
        var notes = mcpSaveNotes(d);
        if (!notes) {
          if (mcpEditorOpen()) backToMcpSheet();
          return;
        }
        // It is saved: from here the editor edits it, whatever it was opened for.
        mcpEdit.mode = 'edit';
        mcpEdit.id = (d && d.id) || id;
        mcpEdit.base = server;
        $('mcp-edit-id').value = mcpEdit.id;
        $('mcp-edit-id').disabled = true;
        var saved = mcpFind(mcpEdit.id);
        $('mcp-edit-title').textContent = t('page.mcp.edit.editTitle', { name: (saved && saved.name) || mcpEdit.id });
        mcpEditMessage(notes, '');
      })
      .catch(function (e) {
        delete mcpBusy[id];
        paintMcpList();
        if (version === mcpEdit.version) mcpEditMessage(t('page.mcp.edit.failed', { error: (e && e.message) || e }), '');
      })
      .then(function () {
        if (version !== mcpEdit.version) return;
        mcpEdit.saving = false;
        paintMcpSave();
      });
  }
  function importMcp() {
    var text = String($('mcp-edit-json').value || '');
    // The servers it names wait in the list while they are saved and started.
    var ids = [];
    try {
      var doc = JSON.parse(text);
      if (doc && doc.mcpServers && typeof doc.mcpServers === 'object' && !Array.isArray(doc.mcpServers)) ids = Object.keys(doc.mcpServers);
    } catch (e) { ids = []; }
    ids = ids.filter(function (id) { return !mcpBusy[id]; });
    var version = mcpEdit.version;
    mcpEdit.saving = true;
    ids.forEach(function (id) { mcpBusy[id] = 'page.mcp.saving'; });
    mcpError('');
    paintMcpList();
    paintMcpSave();
    mcpEditMessage('', t('page.mcp.import.saving'));
    function done() { ids.forEach(function (id) { delete mcpBusy[id]; }); }
    return mcpSend('POST', '/api/agent/mcp/servers', text).then(function (d) {
      done();
      mcpChanged(d && d.mcp);
      if (version !== mcpEdit.version) return;
      var problems = [];
      ((d && d.results) || []).forEach(function (r) {
        if (r.error) problems.push(r.id + ': ' + r.error);
        if (r.warnings && r.warnings.length) problems.push(r.id + ': ' + t('page.mcp.edit.ignored', { keys: r.warnings.join(', ') }));
      });
      if (!problems.length) {
        if (mcpEditorOpen()) backToMcpSheet();
        return;
      }
      mcpEditMessage(t('page.mcp.import.problems', { list: problems.join('\n') }), '');
    }).catch(function (e) {
      done();
      paintMcpList();
      if (version === mcpEdit.version) mcpEditMessage(t('page.mcp.import.failed', { error: (e && e.message) || e }), '');
    }).then(function () {
      if (version !== mcpEdit.version) return;
      mcpEdit.saving = false;
      paintMcpSave();
    });
  }

  (function () {
    function on(id, event, handler) {
      var node = $(id);
      if (node) node.addEventListener(event, handler);
    }
    on('mcp-add', 'click', function () { openMcpEditor(null); });
    on('mcp-import', 'click', openMcpImport);
    on('mcp-edit-kind-local', 'change', showMcpKind);
    on('mcp-edit-kind-remote', 'change', showMcpKind);
    on('mcp-edit-json-toggle', 'click', toggleMcpJson);
    on('mcp-edit-save', 'click', saveMcpEditor);
    // Back to the list. A save still out finishes there, and its row shows how it went.
    on('mcp-edit-cancel', 'click', function () { mcpEdit.version++; backToMcpSheet(); });
  })();

  function loadSkills() {
    var version = ++skillsLoadVersion;
    var settingsVersion = skillSettingsVersion;
    return fetch('/api/skills').then(skillJson).then(function (d) {
      if (version !== skillsLoadVersion) return state.catalogSkills;
      state.catalogSkills = (d && d.skills) || [];
      skillsCatalogLoaded = true;
      // The host is the authority on whether the feature is on; the settings copy
      // this page holds may predate a change made anywhere else.
      if (!skillsMasterBusy && settingsVersion === skillSettingsVersion && d && typeof d.enabled === 'boolean') {
        state.settings = Object.assign({}, state.settings || {}, { skillsEnabled: d.enabled });
      }
      paintSkillsMaster();
      paintSkillsList();
      return state.catalogSkills;
    });
  }

  function paintSkillsList() {
    var list = $('skills-list');
    list.innerHTML = '';
    skillControls = [];
    if (!state.catalogSkills.length) list.appendChild(el('div', 'notice', t('page.skills.none')));
    state.catalogSkills.forEach(function (s) {
      var row = el('div', 'skillrow skill-manage-row');
      row.setAttribute('data-skill', s.name);
      var meta = el('div', 'meta');
      var info = el('button', 'nm skill-info', s.name + ' ›');
      info.type = 'button';
      info.setAttribute('aria-label', t('page.skill.details', { name: s.name }));
      info.addEventListener('click', function () { openSkill(s); });
      meta.appendChild(info);
      meta.appendChild(el('div', 'ds', s.description || ''));
      if (s.source && s.source.package) meta.appendChild(el('div', 'ds', skillSourceLine(s.source)));
      row.appendChild(meta);
      var actions = el('div', 'skill-actions');
      var choice = el('label', 'switch skill-choice');
      var box = el('input', 'skill-toggle');
      box.type = 'checkbox';
      box.setAttribute('aria-label', t('page.skill.use', { name: s.name }));
      box.addEventListener('change', function () { setSkillSelected(s, box.checked); });
      choice.appendChild(box);
      choice.appendChild(el('span', 'track'));
      choice.appendChild(el('span', '', t('markup.skill.useInChat')));
      actions.appendChild(choice);
      var remove = el('button', 'mini quiet skill-remove', t('markup.skill.remove'));
      remove.type = 'button';
      remove.setAttribute('aria-label', t('page.skill.removeNamed', { name: s.name }));
      remove.addEventListener('click', function () { removeSkill(s); });
      actions.appendChild(remove);
      row.appendChild(actions);
      list.appendChild(row);
      skillControls.push({ name: s.name, box: box, remove: remove, info: info });
    });
    syncSkillControls();
  }

  function skillJson(r) {
    return r.json().then(function (d) {
      if (!r.ok) throw new Error((d && d.error) || ('HTTP ' + r.status));
      return d;
    });
  }
  function removeSkill(skill) {
    if (skillRemovals[skill.name]) return;
    skillRemovals[skill.name] = true;
    skillsLoadVersion++;
    skillsError('');
    syncSkillControls();
    return fetch('/api/skills/' + encodeURIComponent(skill.name), { method: 'DELETE' })
      .then(skillJson).then(function (d) {
        if (!d || d.removed !== true) throw new Error((d && d.error) || t('page.skill.removeNotConfirmed'));
        // Invalidate any list read started before deletion finished. It must not
        // put the removed row back while the sheet stays open.
        skillsLoadVersion++;
        state.catalogSkills = state.catalogSkills.filter(function (s) { return s.name !== skill.name; });
        var i = state.skills.indexOf(skill.name);
        if (i >= 0) { state.skills.splice(i, 1); state.skillSelectionExplicit = true; }
        paintSkillChips();
        paintSkillsList();
        notice(t('page.skill.removed', { name: skill.name }));
      }).catch(function (e) {
        skillsError(t('page.skill.removeFailed', { error: (e && e.message) || e }));
      }).then(function () {
        delete skillRemovals[skill.name];
        syncSkillControls();
      });
  }

  // Where a skill installed from the skill hub came from, in one line.
  function skillSourceLine(source) {
    var revision = String(source.revision || '');
    return t('page.skill.fromHub', { package: String(source.package), revision: revision.slice(0, 12) })
      + (source.renamed_from ? ' · ' + t('page.skill.renamedFrom', { name: String(source.renamed_from) }) : '');
  }

  // One skill, in full: the name, everything the description says, whether it is
  // on for this chat, and the way to remove it.
  function openSkill(s) {
    if (skillRemovals[s.name] || !state.catalogSkills.some(function (skill) { return skill.name === s.name; })) return;
    closeSheets();
    detailSkill = s;
    $('skill-name').textContent = s.name;
    var body = $('skill-body');
    body.innerHTML = '';
    var bits = [];
    if (s.scripts) bits.push(tn('page.skill.scripts', s.scripts));
    // The host reports where a skill came from as a word of its protocol.
    if (s.origin) {
      bits.push(s.origin === 'installed' ? t('page.skill.origin.installed')
        : s.origin === 'discovered' ? t('page.skill.origin.discovered') : String(s.origin));
    }
    if (bits.length) body.appendChild(el('div', 'meta', bits.join(' · ')));
    if (s.source && s.source.package) {
      var from = el('div', 'meta', skillSourceLine(s.source));
      body.appendChild(from);
      if (s.source.url && /^https:\/\/github\.com\//.test(String(s.source.url))) {
        var link = document.createElement('a');
        link.href = String(s.source.url);
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = String(s.source.url);
        body.appendChild(el('div', 'meta')).appendChild(link);
      }
    }
    body.appendChild(document.createTextNode(s.description || t('page.skill.noDescription')));

    var on = $('skill-on');
    on.onchange = function () { setSkillSelected(s, on.checked); };

    $('skill-remove').onclick = function () {
      closeSheets();
      openSheet('skills-sheet');
      removeSkill(s);
    };
    syncSkillControls();
    openSheet('skill-sheet');
  }

  // ---- adding a skill ------------------------------------------------------
  $('skill-add').addEventListener('click', function () { closeSheets(); openSheet('skill-add-sheet'); });
  $('skill-zip').addEventListener('click', function () {
    var input = $('skill-zip-input');
    input.value = '';
    input.click();
  });
  $('skill-zip-input').addEventListener('change', function (e) {
    var file = (e.target.files || [])[0];
    if (!file) return;
    var fd = new FormData();
    fd.append('file', file, file.name);
    fetch('/api/skills', { method: 'POST', body: fd })
      .then(function (r) { return r.json().then(function (b) { return { ok: r.ok, body: b }; }); })
      .then(function (res) { afterInstall(res); })
      .catch(function (err) { notice(t('page.skillAdd.zipFailed', { error: err }), 'error'); });
  });
  $('skill-fetch').addEventListener('click', function () {
    var url = ($('skill-url').value || '').trim();
    if (!url) return;
    $('skill-fetch').disabled = true;
    post('/api/skills/from-url', { url: url })
      .then(function (r) { return r.json().then(function (b) { return { ok: r.ok, body: b }; }); })
      .then(function (res) { $('skill-fetch').disabled = false; $('skill-url').value = ''; afterInstall(res); })
      .catch(function (err) { $('skill-fetch').disabled = false; notice(t('page.skillAdd.linkFailed', { error: err }), 'error'); });
  });
  function afterInstall(res) {
    if (!res.ok) {
      var msg = (res.body && (res.body.error || res.body.message)) || t('page.skillAdd.refused');
      notice(typeof msg === 'string' ? msg : JSON.stringify(msg), 'error');
      return;
    }
    closeSheets();
    // A list install reports both halves; say how many landed and how many did not.
    if (res.body && typeof res.body.count === 'number') {
      var failed = (res.body.failed || []).length;
      notice(failed
        ? tn('page.skillAdd.installedSomeFailed', res.body.count, { failed: failed })
        : tn('page.skillAdd.installed', res.body.count));
    } else {
      notice(res.body && res.body.name
        ? t('page.skillAdd.installedNamed', { name: res.body.name })
        : t('page.skillAdd.installedUnnamed'));
    }
    loadSkills().then(function () { openSheet('skills-sheet'); });
  }
  function paintSkillChips() {
    var box = $('skillchips');
    box.innerHTML = '';
    syncSkillControls();
    if (!skillsOn()) return;
    state.skills.forEach(function (n) { box.appendChild(el('span', 'skillchip', '🧩 ' + n)); });
  }

  // ---- composer ------------------------------------------------------------
  function autoGrow() {
    text.style.height = 'auto';
    text.style.height = Math.min(text.scrollHeight, window.innerHeight * 0.26) + 'px';
  }
  text.addEventListener('input', function () { autoGrow(); paintSend(); });
  text.addEventListener('keydown', function (e) {
    // Let Shift+Enter insert a newline and IME Enter finish composing text.
    if (e.key !== 'Enter' || e.shiftKey || e.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    // Enter submits guidance during inference. An empty draft leaves it running.
    if (!e.repeat && (!state.generating || text.value.trim() || state.attachments.length)) sendMessage();
  });
  send.addEventListener('click', sendMessage);
  $('new').addEventListener('click', function () { openConversation(null); });
  $('call').addEventListener('click', startCall);

  // ---- voice ---------------------------------------------------------------
  //
  // There is no Voice switch. It spent a permanent slot on the only row of
  // chrome this design has, to say something the composer can say by changing
  // shape — and it made speaking a two-step act: find the switch, then find the
  // button. Holding the message box is the gesture every phone messenger has
  // already taught, and it lands the thumb on the hold-to-talk button it just
  // conjured, ready to be held.
  function setVoice(on) {
    state.voice = !!on;
    document.body.classList.toggle('voice', state.voice);
    if (!state.voice) text.focus();
  }

  var pressTimer = 0, pressAt = null, touching = false;
  function cancelPress() {
    if (pressTimer) { clearTimeout(pressTimer); pressTimer = 0; }
    pressAt = null;
  }
  function movePress(x, y) {
    // A press that travels is a scroll or a selection drag, not a hold.
    if (pressAt && (Math.abs(x - pressAt.x) > 10 || Math.abs(y - pressAt.y) > 10)) cancelPress();
  }
  function beginPress(x, y) {
    if (state.voice || activeCall || (state.native && !state.dictation)) return;
    cancelPress();
    pressAt = { x: x, y: y };
    pressTimer = setTimeout(function () {
      pressTimer = 0;
      pressAt = null;
      if (!state.native) {
        // In a browser there is no recogniser to switch to, and a composer that
        // turned into a dead button would be worse than not switching.
        notice(t('page.voice.appOnly'), 'error');
        return;
      }
      // Blurring first is what dismisses the selection callout iOS raises for a
      // long press on a text field, and it collapses the keyboard so the button
      // lands where the thumb already is.
      text.blur();
      setVoice(true);
    }, 450);
  }

  // TOUCH events lead and pointer events fill in, rather than pointer alone. WebKit
  // fires `pointercancel` the moment it decides a touch belongs to its own gesture —
  // and a long press on a text field is one of its own gestures, the selection
  // callout — so a timer cancelled by that would never reach the half-second this
  // needs. The touch sequence is not cancelled the same way, so it wins while it is
  // running; pointer events still drive a mouse, and a page opened in a desktop
  // browser behaves the same.
  text.addEventListener('touchstart', function (e) {
    touching = true;
    var t = e.touches[0];
    if (t) beginPress(t.clientX, t.clientY);
  }, { passive: true });
  text.addEventListener('touchmove', function (e) {
    var t = e.touches[0];
    if (t) movePress(t.clientX, t.clientY);
  }, { passive: true });
  ['touchend', 'touchcancel'].forEach(function (n) {
    text.addEventListener(n, function () { touching = false; cancelPress(); });
  });

  text.addEventListener('pointerdown', function (e) { if (!touching) beginPress(e.clientX, e.clientY); });
  text.addEventListener('pointermove', function (e) { if (!touching) movePress(e.clientX, e.clientY); });
  ['pointerup', 'pointercancel', 'pointerleave'].forEach(function (n) {
    text.addEventListener(n, function () { if (!touching) cancelPress(); });
  });
  // A keystroke means they meant to type, whatever the finger was doing.
  text.addEventListener('input', cancelPress);

  abc.addEventListener('click', function () { setVoice(false); });

  function startRec() {
    if (!state.native) { notice(t('page.voice.appOnly'), 'error'); return; }
    if (!state.dictation) return;
    hold.classList.add('rec');
    $('holdlabel').textContent = t('page.voice.listening');
    post('/api/agent/events', { type: 'dictate-start' });
  }
  function stopRec() {
    if (!hold.classList.contains('rec')) return;
    $('holdlabel').textContent = t('page.voice.transcribing');
    post('/api/agent/events', { type: 'dictate-stop' });
  }
  // The app says when the session has really ended, because the transcription
  // arrives after the finger lifts and the button must not look idle before it does.
  function dictationEnded() {
    hold.classList.remove('rec');
    $('holdlabel').textContent = t('page.voice.hold');
    // Hand back to the text box with what was said already in it. Speaking is how
    // the message STARTS; reading it back, fixing a word and pressing send is how it
    // finishes, and staying in voice mode hides the very text the user needs to
    // check. Only leave voice mode if we are still in it -- the user may have
    // switched already.
    if (state.voice) setVoice(false);
    autoGrow();
    text.focus();
    // Put the caret at the end so typing continues the sentence rather than
    // landing in front of it.
    try { text.setSelectionRange(text.value.length, text.value.length); } catch (e) {}
  }

  // iOS recognises ONE language per session and does not detect which is being
  // spoken, so a bilingual user has to say which -- and the place to say it is next
  // to the button they are about to hold, not three screens away in Settings. Each
  // language is named in itself, so only Auto is translated.
  var LANGS = [
    { id: '', label: t('page.voice.langAuto') },
    { id: 'en-US', label: 'EN' },
    { id: 'zh-CN', label: '中文' }
  ];
  function paintLang() {
    var box = $('lang');
    box.innerHTML = '';
    LANGS.forEach(function (l) {
      var b = el('button', 'langbtn' + (state.speech === l.id ? ' on' : ''), l.label);
      b.type = 'button';
      b.addEventListener('click', function () {
        state.speech = l.id;
        paintLang();
        post('/api/agent/settings', Object.assign({}, state.settings || {}, { speechLanguage: l.id }));
      });
      box.appendChild(b);
    });
  }
  ['pointerdown'].forEach(function (e) { hold.addEventListener(e, function (ev) { ev.preventDefault(); startRec(); }); });
  ['pointerup', 'pointercancel', 'pointerleave'].forEach(function (e) { hold.addEventListener(e, stopRec); });

  // ---- settings ------------------------------------------------------------
  // Requirement 8: "Show reasoning by default" is a setting the composer must
  // actually start from. It used to be read into a control the page then reset.
  // What the host is, and what it is doing about the model the user last used. Both
  // come from the same place because the page needs them at the same moment: as it
  // paints for the first time, before anything can be sent.
  function refreshEngine() {
    return fetch('/api/agent/engine').then(function (r) { return r.json(); }).then(function (e) {
      if (e && typeof e.networkDisabledMessage === 'string') state.netMsg = e.networkDisabledMessage;
      state.modelInfo = (e && e.model) || null;
      paintModelButton();
      if (loadingModel()) watchModelLoad();
      return e;
    }).catch(function () { return null; });
  }

  /**
   * Re-read the settings.
   *
   * `seed` is the difference between "start a chat from these" and "these have
   * changed": reasoning and the skill selection belong to the CHAT once it exists, and
   * this runs again every time the app comes back to the chat page. Overwriting them
   * unconditionally silently unticked a skill the user had chosen for this
   * conversation, every time they glanced at any other screen.
   */
  function applySettings(seed) {
    return fetch('/api/agent/settings').then(function (r) { return r.json(); }).then(function (s) {
      state.settings = s || null;
      if (s && typeof s.speechLanguage === 'string') state.speech = s.speechLanguage;
      if (s && typeof s.speechVoice === 'string') { state.speechVoice = s.speechVoice || null; paintSpeech(); }
      if (seed) {
        state.think = thinkDefault();
        state.effort = effortDefault();
        state.skills = defaultSkills();
        state.skillSelectionExplicit = state.skills.length > 0;
      } else if (!state.history.length && !state.generating) {
        // Back from Settings to a chat nothing has been sent in yet: its first message
        // thinks as Settings now says, not as they said when the chat was opened.
        state.think = thinkDefault();
        state.effort = effortDefault();
      }
      // Not only on seed: the setting can be changed from the native Settings
      // screen, and a page that came back with skills still chipped under the
      // composer would be showing something that is no longer true.
      if (!skillsOn()) {
        state.skills = [];
        state.skillSelectionExplicit = true;
      }
      paintSkillChips();
      paintSkillsMaster();
      paintLang();
      return s;
    }).catch(function () { return null; });
  }

  function thinkDefault() {
    return !!(state.settings && state.settings.thinkByDefault);
  }
  function effortDefault() {
    var level = state.settings && state.settings.reasoningEffort;
    return typeof level === 'string' && /^(low|medium|high|xhigh)$/.test(level) ? level : '';
  }
  function defaultSkills() {
    if (!skillsOn()) return [];
    return state.settings && Array.isArray(state.settings.defaultSkills)
      ? state.settings.defaultSkills.slice() : [];
  }

  // ---- the bridge the native side uses ------------------------------------

  /**
   * Decode what the app sent, which always arrives base64'd. See `__fromHost`.
   */
  function fromBase64Utf8(b64) {
    var binary = atob(b64), escaped = '';
    for (var i = 0; i < binary.length; i++)
      escaped += '%' + ('0' + binary.charCodeAt(i).toString(16)).slice(-2);
    return decodeURIComponent(escaped);
  }

  /**
   * What each host call does with its decoded argument.
   *
   * A table rather than a lookup on window.TensorAgent, so that the app can only reach
   * the calls meant for it, and so each one can say what shape it expects.
   */
  var hostCalls = {
    nativeReady: function (a) { window.TensorAgent.nativeReady(a); },
    knowledgeDirectoryProgress: function (a) { knowledgeDirectoryProgress(a); },
    addAttachment: function (a) { window.TensorAgent.addAttachment(a); },
    insertText: function (a) { window.TensorAgent.insertText(a && a.text); },
    takeShare: function () { window.TensorAgent.takeShare(); },
    notice: function (a) { notice(a && a.text, (a && a.kind) || 'error'); },
    noticeWithSettings: function (a) { window.TensorAgent.noticeWithSettings(a && a.text); },
    openConversation: function (a) { window.TensorAgent.openConversation(a && a.id); },
  };

  // A language change reloads the translated page. Keep the unsent composer in
  // this WebView's session storage for that one reload, including saved selections
  // and share ownership, so switching languages cannot discard or duplicate a draft.
  var languageDraftKey = 'tensoragent-language-draft';
  function prepareLanguageReload() {
    // Wait for mutations and send acceptance to settle. In particular a sent share
    // is still owned by the composer until the chat response's headers arrive.
    if ((state.abort && state.abort.awaitingHeaders) || state.visionChecking
        || shareDiscarding || shareDrain || conversationOpening || pendingUploadCount || knowledgeBusy || state.maskEditing)
      return 'busy';
    try {
      window.sessionStorage.setItem(languageDraftKey, JSON.stringify({
        conversation: state.conversation,
        text: text.value,
        attachments: state.attachments,
        skills: state.skills,
        skillsExplicit: state.skillSelectionExplicit,
        knowledgeCollections: state.knowledgeCollections,
        think: state.think,
        effort: state.effort,
        shareOrder: appliedShareOrder,
        shareParts: appliedShareParts,
      }));
      return true;
    } catch (e) {
      note('language-draft-save-failed', (e && e.message) || e);
      return false;
    }
  }

  function restoreLanguageDraft() {
    try {
      var saved = window.sessionStorage.getItem(languageDraftKey);
      if (!saved) return;
      var draft = JSON.parse(saved);
      window.sessionStorage.removeItem(languageDraftKey);
      // A cold launch or a deleted chat must not inherit another conversation's draft.
      if (!draft || draft.conversation !== state.conversation) return;
      text.value = typeof draft.text === 'string' ? draft.text : '';
      state.attachments = Array.isArray(draft.attachments) ? draft.attachments : [];
      state.skills = skillsOn() && Array.isArray(draft.skills) ? draft.skills : [];
      state.skillSelectionExplicit = draft.skillsExplicit === true;
      state.knowledgeCollections = Array.isArray(draft.knowledgeCollections) ? draft.knowledgeCollections.slice() : [];
      state.think = draft.think === true;
      state.effort = typeof draft.effort === 'string' ? draft.effort : '';
      (Array.isArray(draft.shareOrder) ? draft.shareOrder : []).forEach(function (id) {
        rememberAppliedShare(id, draft.shareParts && draft.shareParts[id]);
      });
      autoGrow();
      paintChips();
      paintSkillChips();
      paintKnowledgeChips();
    } catch (e) {
      note('language-draft-restore-failed', (e && e.message) || e);
    }
  }

  window.TensorAgent = {
    notice: notice,
    knowledgeDirectoryProgress: knowledgeDirectoryProgress,
    prepareLanguageReload: prepareLanguageReload,

    /**
     * The one door host data comes in through.
     *
     * <para>Everything the app used to send was spliced into a JavaScript SOURCE
     * string: `window.TensorAgent.addAttachment({...json...})`, handed to
     * EvaluateJavaScriptAsync. MAUI then wraps that in
     * `try{JSON.stringify(eval('<script>'))}catch(e){'null'};` -- so the script becomes
     * the contents of a single-quoted literal, and the escapes belong to the LITERAL
     * before they ever belong to the JSON. A file with two lines carries a \n, the
     * outer literal turns it into a real newline, and eval is handed a string that is
     * not closed. That is a SyntaxError, MAUI's own catch turns it into the string
     * "null", and the app throws that away: the upload succeeded, nothing attached,
     * and nobody was told. An apostrophe in a file name did the same thing by closing
     * the literal early.</para>
     *
     * <para>Base64 has no quote, no backslash and no newline in its alphabet, so it
     * passes through that wrapper unchanged. The answer is a word rather than nothing,
     * so the app can tell a call that arrived from one that did not.</para>
     */
    __fromHost: function (name, payload) {
      try {
        var call = Object.prototype.hasOwnProperty.call(hostCalls, name) ? hostCalls[name] : null;
        if (!call) return 'nomethod:' + name;
        call(JSON.parse(fromBase64Utf8(payload)));
        return 'ok';
      } catch (e) {
        return 'failed:' + ((e && e.message) || e);
      }
    },

    /** How many files are chipped under the composer. For tests and the app's own checks. */
    attachmentCount: function () { return state.attachments.length; },
    /** Switch Speak replies, as the switch does; false when the model does not speak. For the app's own checks. */
    setSpeakReplies: function (on) {
      var toggle = $('speech-toggle');
      if (toggle) { toggle.checked = !!on; toggle.dispatchEvent(new Event('change')); }
      return speaksReplies();
    },
    /** The newest spoken turn in three numbers, cheap enough to poll while it streams: 'done,chunks,texts'. */
    speechStatus: function () {
      return speechLog ? speechLog.done + ',' + speechLog.chunkAt.length + ',' + speechLog.texts : 'null';
    },
    /** The newest spoken turn's timeline (see speechLog), as one JSON string, or 'null'. */
    speechTimeline: function () {
      if (speechLog) speechLogState('asked');
      return JSON.stringify(speechLog);
    },

    addAttachment: function (a) {
      if (!a || !a.ok) { notice((a && a.error) || t('page.upload.failed'), 'error'); return; }
      state.attachments.push(a); paintChips();
    },
    insertText: function (t) {
      if (!t) return;
      text.value = text.value && !/\s$/.test(text.value) ? text.value + ' ' + t : text.value + t;
      autoGrow();
      if (!state.voice) text.focus();
    },
    /** Native nudge: the host still owns the payload, so pull it over HTTP. */
    takeShare: function () { takePendingShare(); return true; },
    send: sendMessage,
    stop: stop,
    isGenerating: function () { return state.generating; },
    setThink: function (on) { state.think = !!on; },
    /** Re-read the settings, because Settings is a native page and this one outlives it. */
    refreshSettings: function () { applySettings(false); return true; },
    /**
     * Show a saved chat, or start a new one. Called by the native Chats page instead of
     * navigating the WebView, which used to be how this worked and which threw away
     * every generation in flight along with the page.
     */
    openConversation: function (id) { openConversation(id || null); return true; },
    /** The menu's list of chats, after something outside the page changed it. */
    refreshChats: function () { loadConversations().then(paintNavChats); return true; },
    /** What the app is doing about the model, after the Models page changed it. */
    refreshEngine: function () { refreshEngine(); return true; },
    /** Take the generation back up, after this page was away and could not read it. */
    resumeTurn: resumeTurn,
    /**
     * What this page has been through lately, as one JSON string: the transport
     * events it noted and where it stands. The app writes it into its own trace on
     * every return to the foreground, which is the only way anything the page saw
     * while the app was away ever reaches a log.
     */
    diagnostics: function () {
      return JSON.stringify({
        native: state.native,
        dictation: state.dictation,
        conversation: state.conversation,
        turn: state.turn,
        attached: !!state.abort,
        delivering: streamLooksAlive(),
        generating: state.generating,
        resuming: state.resuming,
        retries: recovery.attempts,
        visibility: document.visibilityState,
        events: diag.slice(-40),
      });
    },
    /**
     * Open the main menu. For a screenshot, and it exists because neither simctl nor
     * devicectl can touch the screen: without it, the one surface this app's navigation
     * lives on could never be pictured, only measured.
     */
    openMenu: function () {
      openSheet('nav-sheet');
      paintNavChats();
      loadConversations().then(paintNavChats);
      return true;
    },
    setSkills: function (n) {
      state.skills = skillsOn() ? (n || []).slice() : [];
      state.skillSelectionExplicit = true;
      paintSkillChips();
    },
    /** Whether the skills feature is on at all, for the app's own checks. */
    skillsEnabled: skillsOn,
    history: function () { return state.history; },
    // Synchronous on purpose: WKWebView's evaluateJavaScript does not await a
    // promise, so an async function here can never report success to native code.
    refreshModel: function () { refreshEngine().then(refreshModel); return true; },
    hasModel: function () { return !!state.model; },
    dictationEnded: dictationEnded,
    /** A refusal only the user can lift, with a button that opens iOS Settings. */
    noticeWithSettings: function (msg) {
      noticeWithAction(msg, t('page.action.openSettings'), function () {
        post('/api/agent/events', { type: 'open-settings' });
        return true;
      });
    },
    /** Native pickers and dictation are separate capabilities on Windows. */
    nativeReady: function (capabilities) {
      state.native = true;
      state.knowledgeDirectory = !!(capabilities && capabilities.knowledgeDirectory);
      state.dictation = !capabilities || capabilities.dictation !== false;
      state.sound = (capabilities && capabilities.sound) || null;
      state.composerHint = (capabilities && capabilities.composerHint) || t('page.composer.message');
      paintComposerHint();
      if (!state.dictation) {
        cancelPress();
        if (state.voice) setVoice(false);
      }
      return true;
    },
    canDictate: function () { return state.native && state.dictation; },
    /**
     * Knobs for the page's own tests and nothing else: the timings above are what
     * make recovery invisible on a phone and would make a test take a minute.
     */
    __testing: {
      streamTrustMs: function (ms) { STREAM_TRUST_MS = ms; return true; },
      watchdogMs: function (ms) { WATCHDOG_MS = ms; stopWatchdog(); armWatchdog(); return true; },
      resumeDelays: function (list) { RESUME_DELAYS = list.slice(); return true; },
      recovery: function () { return { attempts: recovery.attempts, pending: !!recovery.timer, lastByteAt: state.lastByteAt }; },
    },
  };

  // ---- a file the model made -----------------------------------------------
  //
  // Every link to /api/code/artifacts/... -- the file card this page renders, and the
  // markdown link the model copies into its own answer, which is a different anchor
  // built by render() -- is caught HERE, on the document, rather than by the anchor
  // that happens to have been created.
  //
  // Navigating one inside the app does nothing useful in either direction. The route
  // serves it as an attachment (program-written content must never render in the origin
  // that holds the launch token) and a WKWebView with no download delegate silently
  // drops an attachment; the link also carries target="_blank", which WebKit routes to
  // its create-web-view path rather than to the navigation delegate the app listens on.
  // So the app is ASKED, over the transport every other native request already uses,
  // and it opens the file in a native previewer with a share sheet behind it.
  //
  // Outside the app there is nothing to ask and the browser's own download is right, so
  // this only claims the click when the page is running natively.
  var ARTIFACT_PREFIX = '/api/code/artifacts/';
  // Plain string work rather than `new URL`: this file also runs under a bare
  // JavaScriptCore in the page tests, where URL is a WebKit binding that does not
  // exist. An artifact link is either the route's own path or that path on this
  // origin, and no third spelling reaches here.
  function pageOrigin() {
    var href = String(window.location.href || '');
    var scheme = href.indexOf('://');
    if (scheme < 0) return '';
    var slash = href.indexOf('/', scheme + 3);
    return slash < 0 ? href : href.slice(0, slash);
  }
  function knowledgeSourceHref(node) {
    for (var n = node; n && n !== document; n = n.parentNode) {
      if (n.tagName !== 'A') continue;
      if (n.getAttribute && n.getAttribute('download') !== null) return null;
      var path = String((n.getAttribute && n.getAttribute('href')) || n.href || '');
      if (path.charAt(0) !== '/') {
        var origin = pageOrigin();
        if (!origin || path.indexOf(origin + '/') !== 0) return null;
        path = path.slice(origin.length);
      }
      var match = /^\/api\/knowledge\/collections\/([a-zA-Z0-9_-]{1,128})\/documents\/([a-zA-Z0-9_-]{1,128})\/source\?version=([1-9][0-9]*)(?:#.*)?$/.exec(path);
      if (!match || !Number.isSafeInteger(Number(match[3]))) return null;
      return { doc: { collectionId: match[1], documentId: match[2], version: Number(match[3]), fileName: n.textContent || '' }, link: n };
    }
    return null;
  }
  // Model-written Markdown source links use the same viewer as the source cards.
  document.addEventListener('click', function (event) {
    if (event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    var hit = knowledgeSourceHref(event.target);
    if (!hit) return;
    event.preventDefault(); openKnowledgeSource(hit.doc, hit.link);
  });
  function artifactPath(href) {
    var path = href;
    if (href.charAt(0) !== '/') {
      var origin = pageOrigin();
      // Anything on another origin is somebody else's link and stays the browser's.
      if (!origin || href.indexOf(origin + '/') !== 0) return null;
      path = href.slice(origin.length);
    }
    if (path.indexOf(ARTIFACT_PREFIX) !== 0) return null;
    var cut = path.search(/[?#]/);
    return cut < 0 ? path : path.slice(0, cut);
  }
  function artifactHref(node) {
    for (var n = node; n && n !== document; n = n.parentNode) {
      if (n.tagName !== 'A') continue;
      // Both spellings: the attribute a rendered markdown link carries, and the
      // property the file card sets (which a browser reflects into the attribute and
      // the page tests' DOM does not).
      var href = (n.getAttribute && n.getAttribute('href')) || n.href;
      if (!href) return null;
      var path = artifactPath(String(href));
      return path ? { url: path, name: n.textContent || '' } : null;
    }
    return null;
  }
  document.addEventListener('click', function (ev) {
    if (!state.native || ev.defaultPrevented || ev.button) return;
    var hit = artifactHref(ev.target);
    if (!hit) return;
    ev.preventDefault();
    post('/api/agent/events', { type: 'open-file', url: hit.url, name: hit.name });
  });

  // A WebView's target="_blank" handling differs by platform: a web link can
  // replace the conversation or open nothing at all. Ask the app to show its own
  // browser popup, leaving this page and its composer alive underneath it.
  document.addEventListener('click', function (ev) {
    if (!state.native || ev.defaultPrevented || ev.button) return;
    for (var n = ev.target; n && n !== document; n = n.parentNode) {
      if (n.tagName !== 'A') continue;
      if (n.getAttribute && n.getAttribute('download') !== null) return;
      var href = String((n.getAttribute && n.getAttribute('href')) || n.href || '').trim();
      if (!href || href.charAt(0) === '#' || artifactPath(href) || knowledgeSourceHref(n)) return;
      // The browser resolves the property against the document's base URL, so
      // relative and protocol-relative hyperlinks work too. Only web pages belong
      // in this viewer; mail and other application links keep their usual handling.
      var url = String(n.href || href);
      if (!/^https?:\/\//i.test(url)) return;
      ev.preventDefault();
      post('/api/agent/events', { type: 'open-link', url: url, name: n.textContent || '' });
      return;
    }
  });

  // The page heals itself, without needing the app to tell it to. Opening any other
  // screen takes this WebView out of the window, and WebKit suspends a content process
  // whose view is not in one -- so the reader stops mid-answer and the page is told
  // nothing. `visibilitychange` is the event WebKit fires for exactly that transition,
  // in both directions, which makes it the one hook that cannot be missed: it works
  // when the app forgets to call, when the app is backgrounded and comes back, and when
  // the content process was killed and reloaded.
  document.addEventListener('visibilitychange', function () {
    note('visibility', document.visibilityState);
    if (document.visibilityState !== 'visible') return;
    // A reply still being spoken comes back with the app: WebKit interrupts the
    // AudioContext while the app is away, and nothing else would resume it.
    if (liveSpeech && liveSpeech.speaking()) wakeSpeech();
    // A moment later rather than inside the handler: WebKit on iOS 18 and later can
    // fail a fetch issued synchronously here with "Load failed" against a server that
    // is perfectly well, and the app's own check of its listener is under way at the
    // same instant. A quarter of a second is invisible; the failure was not.
    setTimeout(function () {
      if (document.visibilityState !== 'visible') return;
      resumeTurn();
      refreshEngine().then(refreshModel);
      takePendingShare();
    }, 250);
  });
  window.addEventListener('pageshow', function () { resumeTurn(); takePendingShare(); });

  // ---- start ---------------------------------------------------------------
  refreshEngine()
    .then(function () { return applySettings(true); })
    .then(refreshModel)
    .then(openAtLaunch)
    .then(restoreLanguageDraft)
    .then(function () {
      return post('/api/agent/events', { type: 'ready', conversation: state.conversation });
    })
    .then(function () { shareIntakeReady = true; return takePendingShare(); })
    .catch(function (e) {
      note('start-failed', (e && e.message) || e);
      notice(t('page.start.failed', { error: (e && e.message) || e }), 'error');
      // Whatever failed, the page is here and a share waiting on the host must still
      // reach it: leaving this false meant one lost request at startup disabled sharing
      // for the life of the page. The host is told again too -- it is what makes the
      // composer's native pickers work.
      shareIntakeReady = true;
      post('/api/agent/events', { type: 'ready', conversation: state.conversation }).catch(function () {});
      takePendingShare();
    });
})();
