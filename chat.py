# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""chat.py — Interactive Live Prompt & Multi-Track CLI for SubLM.

Includes:
  - Associative daydream drift (no more 1-word repetition loops!)
  - Clean Windows/POSIX non-colliding input (never breaks text while typing!)
  - Live teaching commands: `/teach <text>`, `/load <file_or_dir>`, `/save`, `/feel`, `/believe`,
    `/expect`, `/fill`, `/sub`, `/zoom`, `/auto on|off`, `/status`, `/quit`.

For a full split-pane live browser UI (runs cleanly alongside Langlands on port 8766), use:
  python observatory.py --contexts 100000
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import re
import sys
import threading
import time
from typing import Deque, List, Optional, Tuple

import torch

from demo import _load_real_sentences
from sublm import (
    HierarchicalSubcontextCompressor,
    SubLM,
    TRACK_EPI,
    TRACK_EXT,
    TRACK_FUT,
    TRACK_INT,
)
from sublm.engine import _FUNCTION_WORDS, tokenize


def _seed_experiential_timeline(eng: SubLM) -> None:
    """Seed grounded EXT/INT/EPI/FUT episodes so valence & temporal belief revision work live."""
    eng.add_context("a wolf chased the deer near the river", t_start=0.0, t_end=4.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [FEAR] danger flee immediately", t_start=0.5, t_end=4.0, track=TRACK_INT)
    eng.add_context("a wolf causes injury because teeth bite", t_start=1.0, t_end=4.0, track=TRACK_EXT)
    eng.add_context("[EXPECT] wolf attacks prey run to shelter", t_start=1.5, t_end=4.0, track=TRACK_FUT)

    eng.add_context("a bear chased the deer near the camp", t_start=10.0, t_end=14.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [FEAR] danger flee immediately", t_start=10.5, t_end=14.0, track=TRACK_INT)
    eng.add_context("a bear causes injury because claws strike", t_start=11.0, t_end=14.0, track=TRACK_EXT)

    eng.add_context("a rabbit ate the grass near the river", t_start=20.0, t_end=24.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [CALM] safe peaceful curiosity", t_start=20.5, t_end=24.0, track=TRACK_INT)

    eng.add_context("the traveler drank the poison from the cup", t_start=30.0, t_end=34.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [PAIN] sickness danger avoid", t_start=30.5, t_end=34.0, track=TRACK_INT)
    eng.add_context("the poison causes sickness and [PAIN]", t_start=31.0, t_end=34.0, track=TRACK_EXT)

    eng.add_context("the traveler drank the medicine from the cup", t_start=40.0, t_end=44.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [RELIEF] healing comfort seek", t_start=40.5, t_end=44.0, track=TRACK_INT)
    eng.add_context("the medicine causes healing and [RELIEF]", t_start=41.0, t_end=44.0, track=TRACK_EXT)

    eng.add_context("astronomers taught that pluto is a major planet", t_start=50.0, t_end=54.0, track=TRACK_EXT)
    eng.add_context("pluto planet status [TRUE] confirmed textbook", t_start=50.5, t_end=54.0, track=TRACK_EPI)

    eng.add_context("astronomers revised that pluto is a dwarf planet", t_start=80.0, t_end=84.0, track=TRACK_EXT)
    eng.add_context("pluto planet status [FALSE] reclassified dwarf", t_start=80.5, t_end=84.0, track=TRACK_EPI)


def split_sentences(raw: str, max_chars: int = 750) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", raw.strip())
    out = []
    for p in parts:
        s = re.sub(r"\s+", " ", p.strip())
        if 8 <= len(s) <= max_chars and sum(ch.isalpha() for ch in s) >= 5:
            out.append(s)
    return out


def extract_file_sentences(path: Path, max_sents: int = 5000) -> List[str]:
    """Read sentences from .txt, .md, .jsonl, or .pdf (via PyMuPDF if installed)."""
    suf = path.suffix.lower()
    raw = ""
    if suf in (".txt", ".md"):
        raw = path.read_text(encoding="utf-8", errors="ignore")
    elif suf == ".pdf":
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(str(path))
            pages = [page.get_text("text") for page in doc]
            doc.close()
            raw = "\n".join(pages)
        except Exception as exc:
            print(f"  [WARN] Could not read PDF {path.name}: {exc}")
            return []
    elif suf == ".jsonl":
        import json
        chunks = []
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                    chunks.append(str(obj.get("text", obj.get("sentence", ""))))
                except Exception:
                    continue
        raw = "\n".join(chunks)
    sents = split_sentences(raw)
    if len(sents) > max_sents:
        step = len(sents) / float(max_sents)
        sents = [sents[int(i * step)] for i in range(max_sents)]
    return sents


def associative_daydream_step(
    eng: SubLM,
    seed_text: str,
    recent_rows: Deque[int],
    tick_n: int,
) -> Tuple[str, str, float, str]:
    """Associative background step across ALL EXT contexts:
      - Uses IDF-weighted cue matching so rare substantive concepts (algebra, raspberry, galaxy...)
        outweigh high-frequency TinyStories glue ('once', 'time', 'little', 'said')!
      - Every 4th tick, fires a curiosity jump across the full 0..M-1 corpus span so AUTO-FUT
        actively explores WT-103, Dialogue, TinyStories, AND all ingested PDFs instead of
        getting trapped inside one dense basin!
    """
    import math

    eng.compile()
    toks = [w for w in tokenize(seed_text) if w not in _FUNCTION_WORDS and not w.startswith("[")]
    chosen_base = seed_text
    hop_mode = "assoc"

    ext_indices = torch.nonzero((eng.track == TRACK_EXT) & (eng.lengths >= 6), as_tuple=False).squeeze(-1)
    n_ext_valid = int(ext_indices.numel())

    if n_ext_valid > 20:
        # Every 4th tick: curiosity jump across the entire EXT span (explores all books/domains!)
        if tick_n % 4 == 0 or not toks:
            gen_j = torch.Generator(device="cpu").manual_seed(9001 + tick_n * 37)
            for _ in range(8):
                r_pos = int(torch.randint(0, n_ext_valid, (1,), generator=gen_j).item())
                pick = int(ext_indices[r_pos].item())
                if pick not in recent_rows:
                    recent_rows.append(pick)
                    chosen_base = eng._raw_texts[pick]
                    hop_mode = "explore"
                    break
        else:
            # IDF-weighted cue matching (rare topic concepts beat common 'once/time/little'!)
            cues: List[Tuple[str, float]] = []
            # Rank seed content words by rarity (lowest frequency first!)
            ranked_toks = sorted(toks, key=lambda w: eng.freq[eng.w2i[w]] if w in eng.w2i else 1)
            for w in ranked_toks[:4]:
                wid = eng.w2i.get(w)
                idf = (1.0 / math.log(2.0 + eng.freq[wid])) if (wid is not None and wid > 0) else 1.2
                cues.append((w, 3.0 * idf))
            for w in ranked_toks[:2]:
                subs = eng.find_substitutes(w, track=TRACK_EXT, top_k=2, max_frames=6)
                for sw, _ in subs:
                    swid = eng.w2i.get(sw)
                    sidf = (1.0 / math.log(2.0 + eng.freq[swid])) if (swid is not None and swid > 0) else 1.0
                    cues.append((sw, 1.3 * sidf))

            ext_w = eng._contexts_matching_any(cues, TRACK_EXT)
            if recent_rows:
                for r in recent_rows:
                    if 0 <= r < ext_w.shape[0]:
                        ext_w[r] = 0.0
            ext_w = ext_w * (eng.lengths >= 6).float()
            top_k = min(32, int((ext_w > 0).sum().item()))
            if top_k > 0:
                _, idxs = torch.topk(ext_w, k=top_k)
                pick = int(idxs[(tick_n * 7) % top_k].item())
                recent_rows.append(pick)
                chosen_base = eng._raw_texts[pick]

    imagined, swaps = eng.generate_by_substitution(chosen_base, n_swaps=2, seed=700 + tick_n * 13)
    t_now = eng.clock + 1.0
    rep = eng.propagate_experience(imagined, t_now=t_now, record_ext=False)
    top_val = rep.internal_valence[0][0] if rep.internal_valence else "curious"
    fut_txt = f"[EXPECT] {imagined}"
    eng.add_context(fut_txt, t_start=t_now, t_end=t_now + 1.0, track=TRACK_FUT)
    eng.compile()
    swap_note = str([(a, "->", b) for a, b, _ in swaps]) if swaps else "[]"
    return imagined, fut_txt, rep.novelty, f"{top_val} | {hop_mode} | swaps={swap_note}"


def _noncolliding_input(prompt: str, out_queue: List[str], out_lock: threading.Lock) -> str:
    """Windows-safe line reader that NEVER lets background prints tear through your typing!
    Background thoughts print cleanly ONLY when your current input buffer is empty, or right after Enter."""
    if sys.platform != "win32":
        return input(prompt)
    import msvcrt

    buf: List[str] = []
    sys.stdout.write(prompt)
    sys.stdout.flush()
    while True:
        # Flush background messages ONLY when the user isn't mid-sentence (empty buffer)!
        if not buf:
            pending: List[str] = []
            with out_lock:
                if out_queue:
                    pending = list(out_queue)
                    out_queue.clear()
            if pending:
                sys.stdout.write("\r" + " " * (len(prompt) + 4) + "\r")
                for msg in pending:
                    sys.stdout.write(msg + "\n")
                sys.stdout.write(prompt)
                sys.stdout.flush()

        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(buf)
            elif ch == "\x03":  # Ctrl+C
                raise KeyboardInterrupt
            elif ch == "\x08":  # Backspace
                if buf:
                    buf.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch in ("\x00", "\xe0"):  # Special key prefix (arrows, etc.)
                _ = msvcrt.getwch()
            elif ch >= " ":
                buf.append(ch)
                sys.stdout.write(ch)
                sys.stdout.flush()
        else:
            time.sleep(0.03)


def main() -> None:
    ap = argparse.ArgumentParser(description="SubLM Interactive Live Multi-Track CLI")
    ap.add_argument("--contexts", type=int, default=30_000, help="Real English contexts to stream into VRAM")
    ap.add_argument("--window", type=int, default=128, help="Fixed token window width W per context")
    ap.add_argument("--fresh", action="store_true", help="Load only the tiny seed experiential timeline")
    ap.add_argument("--auto", action="store_true", help="Start with continuous associative background loop ON")
    args = ap.parse_args()

    print("=" * 88)
    print("SubLM Live Multi-Track CLI  (EXT / INT / EPI / FUT | Zero Weights)")
    print("Tip: For a split-pane browser UI (zero terminal clutter), run `python observatory.py`!")
    print("=" * 88)
    t0 = time.perf_counter()
    eng = SubLM(window_size=args.window)

    n_corpus = 0 if args.fresh else int(args.contexts)
    if n_corpus > 0:
        sents, src = _load_real_sentences(max_total=n_corpus)
        if sents:
            eng.ingest_corpus(sents, track=TRACK_EXT, max_contexts=n_corpus)
            print(f"Loaded {eng.num_contexts:,} corpus contexts ({src}) into {eng.device} ({eng.vram_mb():.2f} MB VRAM)")

    eng.clock = eng.clock + 10.0
    _seed_experiential_timeline(eng)
    eng.compile()

    hier: Optional[HierarchicalSubcontextCompressor] = None
    if eng.num_contexts >= 500:
        hier = HierarchicalSubcontextCompressor(n_classes=64, max_harris_rules=100, device=eng.device)
        st = hier.fit_and_compress(eng)
        print(
            f"Built L0->L1->L2 Hierarchy in {st.build_s:.2f}s | {st.n_classes} classes | "
            f"{st.n_collapsed_rules} Harris rules | mean len {st.mean_len_l0:.1f} -> {st.mean_len_l2:.1f}"
        )

    print(f"[Ready in {time.perf_counter() - t0:.2f}s | clock t={eng.clock:.1f}]")
    print("Commands: /teach <text> | /load <file_or_dir> | /feel <emo> | /believe <fact>")
    print("          /fill <... ___ ...> | /sub <word> | /zoom <sent> | /auto on|off | /status | /quit\n")

    lock = threading.Lock()
    out_lock = threading.Lock()
    bg_queue: List[str] = []
    auto_enabled = threading.Event()
    if args.auto:
        auto_enabled.set()
    stop_flag = threading.Event()
    last_stimulus = ["a tiger chased the deer near the camp"]
    last_t = [eng.clock]
    recent_rows: Deque[int] = deque(maxlen=64)

    def _print_report(stim: str, record: bool = True) -> None:
        with lock:
            t_now = eng.clock + 1.0
            rep = eng.propagate_experience(stim, t_now=t_now, record_ext=record)
            if record:
                eng.compile()
                last_t[0] = t_now
            reply_txt, src_mem, swaps = eng.respond_associatively(stim, seed=int(t_now * 10) % 10000, n_swaps=1)

        print(f"  [EXT t={rep.t_now:.1f}] Recorded | direct_hits={rep.direct_matches} | novelty={rep.novelty:.3f}")
        if rep.substitutes:
            short_subs = {k: [w for w, _ in v[:3]] for k, v in list(rep.substitutes.items())[:4]}
            print(f"  [SUB] Structural twins : {short_subs}")
        if rep.internal_valence:
            val_str = ", ".join(f"{w}({sc:.1f})" for w, sc in rep.internal_valence[:5])
            print(f"  [INT] Emergent valence : {val_str}")
        else:
            print("  [INT] Emergent valence : (neutral — teach live with `/feel <emotion>`)")
        if rep.epistemic_beliefs:
            epi_str = ", ".join(f"{w}@t={lt:.0f}({rw:.2f})" for w, lt, rw in rep.epistemic_beliefs[:4])
            print(f"  [EPI] Subjective truth : {epi_str}")
        if rep.causal_links:
            print(f"  [CAU] Causal memories  : {rep.causal_links[:2]}")
        if reply_txt:
            print(f"  [REP] SubLM reply      : {reply_txt}")
            if src_mem and src_mem != reply_txt:
                print(f"        (grounded in: {src_mem} | swaps={[(a, '->', b) for a, b, _ in swaps]})")
        print()

    def _bg_thinker() -> None:
        tick_n = 0
        while not stop_flag.is_set():
            if not auto_enabled.wait(timeout=0.5):
                continue
            if stop_flag.is_set():
                break
            time.sleep(4.0)
            if not auto_enabled.is_set() or stop_flag.is_set():
                continue
            tick_n += 1
            with lock:
                nxt, fut_txt, nov, meta = associative_daydream_step(eng, last_stimulus[0], recent_rows, tick_n)
                last_stimulus[0] = nxt
                t_now = eng.clock
            with out_lock:
                bg_queue.append(f"  [AUTO-FUT tick={tick_n} t={t_now:.1f} | nov={nov:.2f} | {meta}] {fut_txt}")

    bg = threading.Thread(target=_bg_thinker, name="SubLMAutoMind", daemon=True)
    bg.start()

    try:
        while True:
            try:
                line = _noncolliding_input("sublm> ", bg_queue, out_lock).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in ("/quit", "/exit", "quit", "exit"):
                break
            elif line == "/save":
                sp = Path(__file__).resolve().parent / "results" / "sublm_state.pt"
                with lock:
                    mb = eng.save_state(sp)
                    n_c = eng.num_contexts
                print(f"  [SAVED] {n_c:,} contexts -> {sp} ({mb:.2f} MB)\n")
            elif line == "/status":
                with lock:
                    eng.compile()
                    n_ext = int((eng.track == TRACK_EXT).sum().item())
                    n_int = int((eng.track == TRACK_INT).sum().item())
                    n_epi = int((eng.track == TRACK_EPI).sum().item())
                    n_fut = int((eng.track == TRACK_FUT).sum().item())
                    print(
                        f"  clock={eng.clock:.1f} | VRAM={eng.vram_mb():.2f} MB | Vocab={eng.vocab_size:,} | "
                        f"EXT={n_ext:,} INT={n_int} EPI={n_epi} FUT={n_fut} | auto={'ON' if auto_enabled.is_set() else 'OFF'}\n"
                    )
            elif line.startswith("/auto"):
                arg = line[5:].strip().lower()
                if arg in ("on", "1", "true"):
                    auto_enabled.set()
                    print("  Continuous associative loop: ON (prints only between your inputs!)\n")
                elif arg in ("off", "0", "false"):
                    auto_enabled.clear()
                    print("  Continuous associative loop: OFF (reactive-only)\n")
                else:
                    print("  Usage: /auto on | /auto off\n")
            elif line.startswith("/teach "):
                raw = line[7:].strip()
                sents = split_sentences(raw) or [raw]
                with lock:
                    for s in sents:
                        eng.add_context(s, track=TRACK_EXT, duration=1.0)
                    eng.compile()
                    vmb = eng.vram_mb()
                    tot = eng.num_contexts
                print(f"  [TAUGHT] +{len(sents)} EXT context(s) instantly -> total={tot:,} ({vmb:.2f} MB VRAM)\n")
            elif line.startswith("/load "):
                target = Path(line[6:].strip().strip('"'))
                if not target.exists():
                    print(f"  Path not found: {target}\n")
                    continue
                files = [target] if target.is_file() else [
                    p for p in sorted(target.rglob("*")) if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf", ".jsonl")
                ]
                t_l = time.perf_counter()
                added_total = 0
                with lock:
                    for fp in files:
                        sents = extract_file_sentences(fp, max_sents=5000)
                        for s in sents:
                            eng.add_context(s, track=TRACK_EXT, duration=1.0)
                        added_total += len(sents)
                    eng.compile()
                    vmb = eng.vram_mb()
                    tot = eng.num_contexts
                print(
                    f"  [LOADED] {len(files)} file(s) -> +{added_total:,} contexts in {time.perf_counter()-t_l:.2f}s "
                    f"(total={tot:,}, VRAM={vmb:.2f} MB)\n"
                )
            elif line.startswith("/feel "):
                emo = line[6:].strip()
                with lock:
                    t0_f = max(0.0, last_t[0])
                    eng.add_context(f"[SELF] felt {emo}", t_start=t0_f, t_end=t0_f + 1.5, track=TRACK_INT)
                    eng.compile()
                print(f"  [INT bound @ t={t0_f:.1f}..{t0_f+1.5:.1f}] [SELF] felt {emo}\n")
            elif line.startswith("/believe "):
                body = line[9:].strip()
                with lock:
                    t0_b = eng.clock + 1.0
                    eng.add_context(body, t_start=t0_b, t_end=t0_b + 1.0, track=TRACK_EPI)
                    eng.compile()
                print(f"  [EPI recorded @ t={t0_b:.1f}] {body}\n")
            elif line.startswith("/expect "):
                body = line[8:].strip()
                with lock:
                    t0_e = eng.clock + 1.0
                    eng.add_context(f"[EXPECT] {body}", t_start=t0_e, t_end=t0_e + 1.0, track=TRACK_FUT)
                    eng.compile()
                print(f"  [FUT recorded @ t={t0_e:.1f}] [EXPECT] {body}\n")
            elif line.startswith("/fill "):
                q = line[6:].strip()
                if "___" not in q:
                    print("  Include a '___' slot, e.g.: /fill the little ___ ran to her mother\n")
                    continue
                with lock:
                    tq = time.perf_counter()
                    cands, _ = eng.substitute_in_context(q, top_k=8, content_only=True)
                    ms = (time.perf_counter() - tq) * 1000.0
                print(f"  [FILL {ms:.2f} ms] {[w for w, _ in cands]}\n")
            elif line.startswith("/sub "):
                w = line[5:].strip()
                with lock:
                    subs = eng.find_substitutes(w, top_k=10)
                print(f"  [SUB '{w}'] {subs}\n")
            elif line.startswith("/zoom "):
                s = line[6:].strip()
                if hier is None:
                    print("  Hierarchy unavailable in --fresh mode (need >=500 contexts).\n")
                    continue
                with lock:
                    z = hier.describe_zoom(tokenize(s), eng)
                print(f"  L0 (words)   : {z['L0_words']}")
                print(f"  L1 (classes) : {z['L1_classes']}")
                print(f"  L2 (Harris)  : {z['L2_harris']}\n")
            else:
                last_stimulus[0] = line
                _print_report(line, record=True)
    finally:
        stop_flag.set()
        print("Goodbye!")


if __name__ == "__main__":
    main()
