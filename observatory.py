# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""observatory.py — Zero-Collision Live Browser Observatory for SubLM (port 8766).

Runs cleanly alongside Langlands Observatory (port 8765) with:
  - Dedicated split-pane dark UI: live color-coded EXT / INT / EPI / FUT / AUTO-FUT stream on the right,
    clean uninterrupted typing & one-click Teach / Feel / Believe / Fill / Zoom controls on the left!
  - Associative background daydreaming (hops across related real memories instead of repeating one sentence!)
  - Live `docs/` drop-folder auto-watcher (drop any .txt, .md, .jsonl, or .pdf -> instant O(N) VRAM ingest!)

Usage:
  python observatory.py                      # 60K real English contexts (~4.3 MB VRAM) on http://127.0.0.1:8766
  python observatory.py --contexts 100000    # 100K contexts (~7.2 MB VRAM)
  python observatory.py --auto               # Start with continuous associative background loop ON
"""

from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional

from chat import (
    _seed_experiential_timeline,
    associative_daydream_step,
    extract_file_sentences,
    split_sentences,
)
from demo import _load_real_sentences
from sublm import (
    HierarchicalSubcontextCompressor,
    SubLM,
    TRACK_EPI,
    TRACK_EXT,
    TRACK_FUT,
    TRACK_INT,
)
from sublm.engine import tokenize

REPO_ROOT = Path(__file__).resolve().parent

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SubLM Multi-Track Observatory</title>
<style>
  :root {
    --bg: #0b0f17; --panel: #121826; --panel-2: #172033; --border: #243047;
    --text: #e6edf7; --muted: #8a9bb8;
    --cyan: #38bdf8; --emerald: #34d399; --amber: #fbbf24; --violet: #a78bfa; --rose: #fb7185;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top right, #162238 0%, var(--bg) 55%);
    color: var(--text); min-height: 100vh;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 22px; border-bottom: 1px solid var(--border);
    background: rgba(11, 15, 23, 0.88); backdrop-filter: blur(10px);
    position: sticky; top: 0; z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 11px; }
  .dot { width: 11px; height: 11px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 12px var(--cyan); }
  h1 { margin: 0; font-size: 17px; }
  .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .grid { display: grid; grid-template-columns: 345px 1fr; gap: 16px; padding: 16px 22px; max-width: 1500px; margin: 0 auto; }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 14px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); }
  .stats { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .stat { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 9px; }
  .stat-k { font-size: 11px; color: var(--muted); }
  .stat-v { font-size: 16px; font-weight: 600; margin-top: 2px; }
  textarea, input[type=text] {
    width: 100%; background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 9px 11px; font-size: 13px; font-family: inherit; outline: none;
  }
  textarea:focus, input[type=text]:focus { border-color: var(--cyan); }
  button {
    cursor: pointer; border: 1px solid var(--border); border-radius: 10px;
    background: var(--panel-2); color: var(--text); padding: 8px 12px; font-size: 12px; font-weight: 600;
  }
  button:hover { border-color: var(--cyan); color: var(--cyan); }
  button.primary { background: linear-gradient(135deg, #0284c7, #6366f1); border: none; color: #fff; }
  button.on { background: linear-gradient(135deg, #059669, #10b981); border: none; color: #fff; }
  .row { display: flex; gap: 8px; margin-top: 8px; }
  .stream-wrap { display: flex; flex-direction: column; height: calc(100vh - 102px); min-height: 540px; }
  .stream { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 9px; padding-right: 4px; margin-bottom: 10px; }
  .ev {
    background: var(--panel-2); border: 1px solid var(--border); border-left: 3px solid var(--cyan);
    border-radius: 10px; padding: 10px 13px; font-size: 13px; line-height: 1.48;
  }
  .ev.ext { border-left-color: var(--cyan); }
  .ev.int { border-left-color: var(--rose); background: #1c1522; }
  .ev.epi { border-left-color: var(--amber); background: #1f1b14; }
  .ev.fut { border-left-color: var(--violet); background: #18162b; }
  .ev.sys { border-left-color: var(--emerald); background: #11211c; }
  .ev-head { display: flex; align-items: center; gap: 8px; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  .badge { padding: 2px 7px; border-radius: 6px; font-weight: 700; text-transform: uppercase; font-size: 10px; background: rgba(255,255,255,0.07); color: var(--text); }
  .meta-line { font-size: 12px; color: #b7c8e6; margin-top: 4px; font-family: ui-monospace, Consolas, monospace; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="dot"></div>
    <div>
      <h1>SubLM Multi-Track Observatory</h1>
      <div class="sub" id="bootNote">Loading...</div>
    </div>
  </div>
  <div style="display:flex; gap:8px; align-items:center;">
    <button onclick="saveState()">Save Checkpoint</button>
    <button onclick="rebuildHier()">Rebuild Hierarchy</button>
    <button id="autoBtn" onclick="toggleAuto()">Auto-Think: OFF</button>
  </div>
</header>

<div class="grid">
  <div>
    <div class="card">
      <h2>VRAM &amp; Multi-Track Memory</h2>
      <div class="stats">
        <div class="stat"><div class="stat-k">VRAM Footprint</div><div class="stat-v" id="sVram">-</div></div>
        <div class="stat"><div class="stat-k">Clock / Vocab</div><div class="stat-v" id="sVocab">-</div></div>
        <div class="stat"><div class="stat-k">EXT Contexts</div><div class="stat-v" id="sExt">-</div></div>
        <div class="stat"><div class="stat-k">INT / EPI / FUT</div><div class="stat-v" id="sTracks">-</div></div>
      </div>
    </div>

    <div class="card">
      <h2>Teach Material Live (O(N) Instant)</h2>
      <textarea id="teachBox" rows="4" placeholder="Paste any facts, story, or article here — ingested into GPU VRAM in milliseconds!"></textarea>
      <div class="row">
        <button class="primary" style="flex:1" onclick="sendTeach()">Teach to EXT</button>
        <button onclick="sendBelieveFromBox()">Pin to EPI</button>
      </div>
      <div class="sub" style="margin-top:7px;">Or drop any <code>.txt</code>, <code>.md</code>, <code>.jsonl</code>, or <code>.pdf</code> file into <code>SubLM/docs/</code> for instant auto-ingest!</div>
    </div>

    <div class="card">
      <h2>Quick Track Tools</h2>
      <input type="text" id="feelBox" placeholder="Bind INT emotion (e.g. [JOY] warmth grateful)" />
      <div class="row"><button style="flex:1" onclick="sendFeel()">Bind /feel to Last EXT</button></div>
      <input type="text" id="toolBox" style="margin-top:10px" placeholder="Sentence for ___ slot fill or L0->L1->L2 zoom..." />
      <div class="row">
        <button style="flex:1" onclick="runTool('fill')">GPU /fill ___</button>
        <button style="flex:1" onclick="runTool('zoom')">Hierarchy /zoom</button>
      </div>
    </div>
  </div>

  <div class="card stream-wrap">
    <h2>Live 4-Track Experience Stream (Zero Typing Interruption)</h2>
    <div class="stream" id="stream"></div>
    <div class="row" style="margin-top:0">
      <input type="text" id="stimBox" placeholder="Type any external EXT stimulus and press Enter..." onkeydown="if(event.key==='Enter') sendStim()" />
      <button class="primary" onclick="sendStim()">Send EXT</button>
    </div>
  </div>
</div>

<script>
let lastSeq = -1;
let autoOn = false;

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

async function poll() {
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    document.getElementById('bootNote').textContent = d.boot_note;
    document.getElementById('sVram').textContent = d.vram_mb.toFixed(2) + ' MB';
    document.getElementById('sVocab').textContent = 't=' + d.clock.toFixed(0) + ' | ' + d.vocab.toLocaleString();
    document.getElementById('sExt').textContent = d.n_ext.toLocaleString();
    document.getElementById('sTracks').textContent = d.n_int + ' / ' + d.n_epi + ' / ' + d.n_fut;
    autoOn = d.auto;
    const ab = document.getElementById('autoBtn');
    ab.textContent = 'Auto-Think: ' + (autoOn ? 'ON' : 'OFF');
    ab.className = autoOn ? 'on' : '';

    const evs = d.events || [];
    const latestSeq = evs.length ? evs[evs.length - 1].seq : -1;
    if (latestSeq !== lastSeq) {
      lastSeq = latestSeq;
      const el = document.getElementById('stream');
      const nearBottom = (el.scrollHeight - el.scrollTop - el.clientHeight) < 80;
      const prevTop = el.scrollTop;
      el.innerHTML = evs.map(e => {
        let extra = '';
        if (e.lines && e.lines.length) {
          extra = e.lines.map(l => '<div class="meta-line">' + esc(l) + '</div>').join('');
        }
        return '<div class="ev ' + esc(e.kind) + '">' +
          '<div class="ev-head"><span class="badge">' + esc(e.label) + '</span><span>' + esc(e.ts) + '</span><span>' + esc(e.metrics || '') + '</span></div>' +
          '<div>' + esc(e.text) + '</div>' + extra + '</div>';
      }).join('');
      if (nearBottom) {
        el.scrollTop = el.scrollHeight;
      } else {
        el.scrollTop = prevTop;
      }
    }
  } catch (e) {}
}

async function post(url, body) {
  await fetch(url, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
  await poll();
}

async function sendStim() {
  const b = document.getElementById('stimBox');
  const txt = b.value.trim();
  if (!txt) return;
  b.value = '';
  await post('/api/stimulus', { text: txt });
}

async function sendTeach() {
  const b = document.getElementById('teachBox');
  const txt = b.value.trim();
  if (!txt) return;
  b.value = '';
  await post('/api/teach', { text: txt, track: 'EXT' });
}

async function sendBelieveFromBox() {
  const b = document.getElementById('teachBox');
  const txt = b.value.trim();
  if (!txt) return;
  b.value = '';
  await post('/api/teach', { text: txt, track: 'EPI' });
}

async function sendFeel() {
  const b = document.getElementById('feelBox');
  const txt = b.value.trim();
  if (!txt) return;
  b.value = '';
  await post('/api/feel', { text: txt });
}

async function runTool(kind) {
  const b = document.getElementById('toolBox');
  const txt = b.value.trim();
  if (!txt) return;
  await post('/api/tool', { kind: kind, text: txt });
}

async function toggleAuto() {
  await post('/api/auto', { enabled: !autoOn });
}

async function saveState() {
  await post('/api/save', {});
}

async function rebuildHier() {
  await post('/api/rebuild_hierarchy', {});
}

setInterval(poll, 1000);
poll();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="SubLM Zero-Collision Live Browser Observatory")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--contexts", type=int, default=60_000, help="Real English contexts to stream into VRAM")
    ap.add_argument("--window", type=int, default=128, help="Fixed token window width W per context")
    ap.add_argument("--auto", action="store_true", help="Start with continuous associative daydreaming ON")
    ap.add_argument("--fresh", action="store_true", help="Ignore saved results/sublm_state.pt checkpoint and start fresh")
    ap.add_argument("--state", default="", help="Optional custom checkpoint path (default: results/sublm_state.pt)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    eng = SubLM(window_size=args.window)
    state_path = Path(args.state) if args.state else (REPO_ROOT / "results" / "sublm_state.pt")
    ingested_docs: Dict[str, float] = {}

    if not args.fresh and state_path.exists():
        meta = eng.load_state(state_path)
        ingested_docs = dict(meta.get("ingested_docs", {}))
        src = f"resumed {state_path.name} ({eng.num_contexts:,} contexts)"
    else:
        if args.contexts > 0:
            sents, src = _load_real_sentences(max_total=args.contexts)
            if sents:
                eng.ingest_corpus(sents, track=TRACK_EXT, max_contexts=args.contexts)
        else:
            src = "seed only"
        eng.clock = eng.clock + 10.0
        _seed_experiential_timeline(eng)
        eng.compile()

    hier_box: List[Optional[HierarchicalSubcontextCompressor]] = [None]

    def _build_hier() -> str:
        if eng.num_contexts < 500:
            hier_box[0] = None
            return "flat"
        h = HierarchicalSubcontextCompressor(n_classes=64, max_harris_rules=100, device=eng.device)
        st = h.fit_and_compress(eng)
        hier_box[0] = h
        return f"L0->L2 ({st.n_classes} classes, {st.n_collapsed_rules} Harris rules in {st.build_s:.1f}s)"

    h_note = _build_hier()
    boot_note_box = [f"Ready in {time.perf_counter()-t0:.1f}s | {str(eng.device).upper()} | {src} | {h_note}"]
    docs_dir = REPO_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    events: Deque[Dict[str, Any]] = deque(maxlen=120)
    seq_box = [0]
    auto_enabled = threading.Event()
    if args.auto:
        auto_enabled.set()
    stop_flag = threading.Event()
    last_stimulus = ["a tiger chased the deer near the camp"]
    last_t = [eng.clock]
    recent_rows: Deque[int] = deque(maxlen=64)

    def emit(kind: str, label: str, text: str, metrics: str = "", lines: Optional[List[str]] = None) -> None:
        seq_box[0] += 1
        events.append({
            "seq": seq_box[0],
            "ts": time.strftime("%H:%M:%S"),
            "kind": kind,
            "label": label,
            "text": text,
            "metrics": metrics,
            "lines": lines or [],
        })

    emit("sys", "ready", boot_note_box[0], f"{eng.vram_mb():.2f} MB VRAM")

    def _save_checkpoint(reason: str = "manual") -> float:
        with lock:
            mb = eng.save_state(state_path, extra_meta={"ingested_docs": ingested_docs})
            n_ctx = eng.num_contexts
        emit("sys", "checkpoint saved", f"Saved {n_ctx:,} contexts ({reason}) -> {state_path.name}", f"{mb:.2f} MB on disk")
        return mb

    def _bg_loop() -> None:
        tick_n = 0
        while not stop_flag.is_set():
            # Auto-scan SubLM/docs/ for newly dropped .txt/.md/.jsonl/.pdf files
            ingested_any = False
            try:
                for p in sorted(docs_dir.iterdir()):
                    if not p.is_file() or p.suffix.lower() not in (".txt", ".md", ".pdf", ".jsonl"):
                        continue
                    mt = p.stat().st_mtime
                    if ingested_docs.get(p.name) == mt or (time.time() - mt) < 1.2:
                        continue
                    sents = extract_file_sentences(p, max_sents=8000)
                    with lock:
                        for s in sents:
                            eng.add_context(s, track=TRACK_EXT, duration=1.0)
                        eng.compile()
                        vmb = eng.vram_mb()
                    ingested_docs[p.name] = mt
                    ingested_any = True
                    emit("sys", "doc ingested", f"Loaded {p.name} (+{len(sents):,} EXT contexts)", f"VRAM={vmb:.2f} MB")
            except Exception:
                pass
            if ingested_any:
                try:
                    _save_checkpoint("docs batch")
                except Exception:
                    pass

            if auto_enabled.is_set():
                tick_n += 1
                with lock:
                    nxt, fut_txt, nov, meta = associative_daydream_step(eng, last_stimulus[0], recent_rows, tick_n)
                    last_stimulus[0] = nxt
                    t_now = eng.clock
                emit("fut", f"auto-fut #{tick_n}", fut_txt, f"t={t_now:.1f} | nov={nov:.2f} | {meta}")
                time.sleep(3.5)
            else:
                time.sleep(1.0)

    threading.Thread(target=_bg_loop, name="SubLMObservatoryLoop", daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a) -> None:
            return

        def _json(self, obj: Dict[str, Any], code: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/state"):
                with lock:
                    eng.compile()
                    self._json({
                        "boot_note": boot_note_box[0],
                        "clock": eng.clock,
                        "vocab": eng.vocab_size,
                        "vram_mb": eng.vram_mb(),
                        "n_ext": int((eng.track == TRACK_EXT).sum().item()),
                        "n_int": int((eng.track == TRACK_INT).sum().item()),
                        "n_epi": int((eng.track == TRACK_EPI).sum().item()),
                        "n_fut": int((eng.track == TRACK_FUT).sum().item()),
                        "auto": auto_enabled.is_set(),
                        "events": list(events),
                    })
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/api/stimulus":
                txt = str(data.get("text", "")).strip()
                if txt:
                    with lock:
                        t_now = eng.clock + 1.0
                        rep = eng.propagate_experience(txt, t_now=t_now, record_ext=True)
                        eng.compile()
                        last_t[0] = t_now
                        last_stimulus[0] = txt
                        reply_txt, src_mem, swaps = eng.respond_associatively(
                            txt, seed=int(t_now * 10) % 10000, n_swaps=1
                        )
                    lines = []
                    if rep.substitutes:
                        short_s = {k: [w for w, _ in v[:3]] for k, v in list(rep.substitutes.items())[:4]}
                        lines.append(f"SUB twins : {short_s}")
                    if rep.internal_valence:
                        lines.append("INT state : " + ", ".join(f"{w}({sc:.1f})" for w, sc in rep.internal_valence[:5]))
                    if rep.epistemic_beliefs:
                        lines.append("EPI truth : " + ", ".join(f"{w}@t={lt:.0f}({rw:.2f})" for w, lt, rw in rep.epistemic_beliefs[:4]))
                    if rep.causal_links:
                        lines.append(f"CAUSAL    : {rep.causal_links[0]}")
                    emit("ext", "ext stimulus", txt, f"t={rep.t_now:.1f} | hits={rep.direct_matches} | nov={rep.novelty:.3f}", lines)
                    if reply_txt:
                        r_lines = []
                        if src_mem and src_mem != reply_txt:
                            r_lines.append(f"Grounded memory : {src_mem}")
                        if swaps:
                            r_lines.append(f"Substitutions   : {[(a, '->', b) for a, b, _ in swaps]}")
                        emit("sys", "sublm reply", reply_txt, f"t={rep.t_now:.1f}", r_lines)
                self._json({"ok": True})
            elif self.path == "/api/teach":
                txt = str(data.get("text", "")).strip()
                tr_name = str(data.get("track", "EXT")).upper()
                tr = TRACK_EPI if tr_name == "EPI" else TRACK_EXT
                sents = split_sentences(txt) or ([txt] if txt else [])
                with lock:
                    for s in sents:
                        eng.add_context(s, track=tr, duration=1.0)
                    eng.compile()
                    vmb = eng.vram_mb()
                emit("epi" if tr == TRACK_EPI else "sys", f"taught ({tr_name})", f"+{len(sents)} context(s): {sents[0][:140]}", f"VRAM={vmb:.2f} MB")
                self._json({"ok": True, "added": len(sents)})
            elif self.path == "/api/feel":
                emo = str(data.get("text", "")).strip()
                if emo:
                    with lock:
                        t0_f = max(0.0, last_t[0])
                        eng.add_context(f"[SELF] felt {emo}", t_start=t0_f, t_end=t0_f + 1.5, track=TRACK_INT)
                        eng.compile()
                    emit("int", "int bound", f"[SELF] felt {emo}", f"overlaps t={t0_f:.1f}..{t0_f+1.5:.1f}")
                self._json({"ok": True})
            elif self.path == "/api/tool":
                kind = str(data.get("kind", ""))
                txt = str(data.get("text", "")).strip()
                if kind == "fill" and "___" in txt:
                    with lock:
                        tq = time.perf_counter()
                        cands, _ = eng.substitute_in_context(txt, top_k=8, content_only=True)
                        ms = (time.perf_counter() - tq) * 1000.0
                    emit("sys", f"gpu fill ({ms:.2f} ms)", txt, "", [f"Top substitutes: {[w for w, _ in cands]}"])
                elif kind == "zoom" and txt and hier_box[0] is not None:
                    with lock:
                        z = hier_box[0].describe_zoom(tokenize(txt), eng)
                    emit("sys", "hierarchy zoom", txt, "", [f"L0: {z['L0_words']}", f"L1: {z['L1_classes']}", f"L2: {z['L2_harris']}"])
                self._json({"ok": True})
            elif self.path == "/api/save":
                mb = _save_checkpoint("manual")
                self._json({"ok": True, "mb": round(mb, 2)})
            elif self.path == "/api/rebuild_hierarchy":
                with lock:
                    h_note_new = _build_hier()
                    boot_note_box[0] = f"Live | {str(eng.device).upper()} | {eng.num_contexts:,} contexts | {h_note_new}"
                emit("sys", "hierarchy rebuilt", h_note_new, f"{eng.num_contexts:,} contexts")
                self._json({"ok": True, "note": h_note_new})
            elif self.path == "/api/auto":
                if data.get("enabled"):
                    auto_enabled.set()
                else:
                    auto_enabled.clear()
                self._json({"ok": True, "auto": auto_enabled.is_set()})
            else:
                self.send_error(404)

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[{boot_note_box[0]}]")
    print(f"  SubLM Observatory UI : http://{args.host}:{args.port}")
    print(f"  Drop-Folder Teaching : {docs_dir}  (.txt / .md / .jsonl / .pdf)")
    print(f"  Auto-Checkpoint Path : {state_path}")
    print("  Press Ctrl+C to save checkpoint & stop cleanly.\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()
        httpd.server_close()
        try:
            mb = eng.save_state(state_path, extra_meta={"ingested_docs": ingested_docs})
            print(f"\n[Saved {eng.num_contexts:,} contexts -> {state_path} ({mb:.2f} MB)]")
        except Exception as exc:
            print(f"\n[WARN] Could not save checkpoint: {exc}")


if __name__ == "__main__":
    main()
