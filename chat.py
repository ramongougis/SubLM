# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""chat.py — Interactive Live Prompt & Continuous Multi-Track Observatory for SubLM.

Talk to SubLM in real time and watch its four overlapping tracks (EXT / INT / EPI / FUT)
operate purely from Concepts, Contexts, Time, and GPU-Parallel Substitution!

Commands:
  <any text>                 Inject an EXT stimulus (preempts idle thinking immediately!)
  /feel <words>              Bind an simultaneous INT emotional/valence state to the current moment
  /believe <text> [TRUE|FALSE] Record a timestamped EPI truth/belief revision (recency overrides past!)
  /expect <text>             Record a prospective FUT expectation
  /fill <sent with ___>      Run <6 ms GPU aligned-window slot substitution
  /sub <concept>             Show top structural substitutes for a concept
  /zoom <sentence>           Show L0 (words) -> L1 (subst classes) -> L2 (Harris subcontexts) compression!
  /auto on|off               Toggle continuous background INT/FUT thinking loop
  /status                    Show clock, VRAM, context counts per track, and hierarchy stats
  /quit                      Exit cleanly

Usage:
  python chat.py                        # Load seed experiential timeline + 30K real English contexts
  python chat.py --contexts 100000      # Full 100K real contexts (~7.2 MB VRAM)
  python chat.py --fresh                # Start as a blank-slate newborn with only the seed timeline
"""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Optional

from sublm import (
    HierarchicalSubcontextCompressor,
    SubLM,
    TRACK_EPI,
    TRACK_EXT,
    TRACK_FUT,
    TRACK_INT,
)
from sublm.engine import tokenize
from demo import _load_real_sentences


def _seed_experiential_timeline(eng: SubLM) -> None:
    """Seed a small grounded EXT/INT/EPI/FUT experiential history so valence & belief revision work live."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description="SubLM Interactive Live Multi-Track Observatory")
    ap.add_argument("--contexts", type=int, default=30_000, help="Real English contexts to stream into VRAM (0 = seed only)")
    ap.add_argument("--fresh", action="store_true", help="Load only the tiny seed experiential timeline (no corpus)")
    ap.add_argument("--auto", action="store_true", help="Start with continuous background INT/FUT thinking enabled")
    args = ap.parse_args()

    print("=" * 88)
    print("SubLM Live Multi-Track Observatory  (EXT / INT / EPI / FUT | Zero Weights)")
    print("=" * 88)
    t0 = time.perf_counter()
    eng = SubLM(window_size=16)

    n_corpus = 0 if args.fresh else int(args.contexts)
    if n_corpus > 0:
        sents, src = _load_real_sentences(max_total=n_corpus)
        if sents:
            eng.ingest_corpus(sents, track=TRACK_EXT, max_contexts=n_corpus)
            print(f"Loaded {eng.num_contexts:,} corpus contexts ({src}) into {eng.device} ({eng.vram_mb():.2f} MB VRAM)")

    # Add grounded multi-track experiential episodes AFTER corpus so timestamps are clean & recent
    base_t = eng.clock + 10.0
    eng.clock = base_t
    _seed_experiential_timeline(eng)
    eng.compile()

    hier: Optional[HierarchicalSubcontextCompressor] = None
    if eng.num_contexts >= 500:
        hier = HierarchicalSubcontextCompressor(n_classes=64, max_harris_rules=100, device=eng.device)
        st = hier.fit_and_compress(eng)
        print(
            f"Built L0->L1->L2 Hierarchy in {st.build_s:.2f}s | {st.n_classes} classes | "
            f"{st.n_collapsed_rules} Harris rules | mean len {st.mean_len_l0:.1f} -> {st.mean_len_l2:.1f} ({st.compression_ratio:.2f}x)"
        )

    print(f"[Ready in {time.perf_counter() - t0:.2f}s | clock t={eng.clock:.1f}]")
    print("Type any EXT stimulus, or: /feel /believe /expect /fill /sub /zoom /auto on|off /status /quit\n")

    lock = threading.Lock()
    auto_enabled = threading.Event()
    if args.auto:
        auto_enabled.set()
    stop_flag = threading.Event()
    last_stimulus = ["a tiger chased the deer near the camp"]
    last_t = [eng.clock]

    def _print_report(stim: str, record: bool = True) -> None:
        with lock:
            t_now = eng.clock + 1.0
            rep = eng.propagate_experience(stim, t_now=t_now, record_ext=record)
            if record:
                eng.compile()
                last_t[0] = t_now
            novel_gen, swaps = eng.generate_by_substitution(stim, n_swaps=2, seed=int(t_now * 10) % 10000)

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
        if rep.future_expectations:
            print(f"  [FUT] Expectations     : {rep.future_expectations[:2]}")
        if swaps:
            print(f"  [GEN] Sub-synthesis    : {novel_gen}  {[(a, '->', b) for a, b, _ in swaps]}")
        print()

    def _bg_thinker() -> None:
        tick_n = 0
        while not stop_flag.is_set():
            if not auto_enabled.wait(timeout=0.5):
                continue
            if stop_flag.is_set():
                break
            time.sleep(3.5)
            if not auto_enabled.is_set() or stop_flag.is_set():
                continue
            tick_n += 1
            with lock:
                seed_s = last_stimulus[0]
                t_now = eng.clock + 1.0
                imagined, swaps = eng.generate_by_substitution(seed_s, n_swaps=1, seed=500 + tick_n)
                rep = eng.propagate_experience(imagined, t_now=t_now, record_ext=False)
                top_val = rep.internal_valence[0][0] if rep.internal_valence else "curious"
                fut_txt = f"[EXPECT] if {imagined} then {top_val}"
                eng.add_context(fut_txt, t_start=t_now, t_end=t_now + 1.0, track=TRACK_FUT)
                eng.compile()
                last_stimulus[0] = imagined
            print(f"\n  [AUTO-FUT tick={tick_n} t={t_now:.1f} | nov={rep.novelty:.2f}] {fut_txt}")
            sys.stdout.write("sublm> ")
            sys.stdout.flush()

    bg = threading.Thread(target=_bg_thinker, name="SubLMAutoMind", daemon=True)
    bg.start()

    try:
        while True:
            try:
                line = input("sublm> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/quit", "/exit", "quit", "exit"):
                break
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
                    print("  Continuous background INT/FUT loop: ON\n")
                elif arg in ("off", "0", "false"):
                    auto_enabled.clear()
                    print("  Continuous background INT/FUT loop: OFF (reactive-only)\n")
                else:
                    print("  Usage: /auto on | /auto off\n")
            elif line.startswith("/feel "):
                emo = line[6:].strip()
                with lock:
                    # Overlap with the most recent EXT context timestamp!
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
                    cands, sup = eng.substitute_in_context(q, top_k=8, content_only=True)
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
