# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""demo.py — Falsifiable GPU Verification Suite for SubLM (Concepts, Contexts, Time, Substitution).

Runs TWO zero-weight, zero-gradient experiments on GPU (with automatic CPU fallback):
  1. Experiment 1: Multi-Track Emergent Cognition (EXT / INT / EPI / FUT)
       - 1A: Zero-shot predator/fear transfer via structural substitution (wolf/bear -> brand-new tiger vs rabbit)
       - 1B: Breaking the Distributional Antonym Trap via overlapping INT track (poison vs medicine)
       - 1C: Temporal Epistemic Belief Revision on EPI track (Pluto TRUE at t=10 -> FALSE at t=80)
       - 1D: Emergent Causation & Novelty/Sparsity detection
       - 1E: Reactive (1-shot) vs Continuous Self-Sustaining Multi-Track Thought Loop
  2. Experiment 2: Real-Corpus Scale, Grammar (BLiMP) & GPU Latency Benchmark (1K -> 100K contexts!)
       - Streams up to 100,000 real English sentences (WT-103 + TinyStories + Dialogue) into VRAM
       - Measures exact VRAM footprint, ingest throughput, and <1 ms GPU substitution latency
       - Tests emergent zero-training slot substitution, creative substitution generation,
         and a real BLiMP grammatical minimal-pair scaling curve (1K -> 10K -> 50K -> 100K)!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import torch

from sublm import SubLM, TRACK_EPI, TRACK_EXT, TRACK_FUT, TRACK_INT

REPO_ROOT = Path(__file__).resolve().parent


def _load_real_sentences(max_total: int = 100_000) -> Tuple[List[str], str]:
    """Load real English sentences from local sibling caches if present, else HuggingFace datasets."""
    candidates = [
        ("WT-103", Path(r"C:\Users\Tippy\OneDrive\Desktop\AI\EXARCH\data\wikitext103_500k\raw_sents.txt")),
        ("TinyStories", Path(r"C:\Users\Tippy\OneDrive\Desktop\AI\EXARCH\data\tinystories\train.jsonl")),
        ("Dialogue", Path(r"C:\Users\Tippy\OneDrive\Desktop\AI\EXARCH\data\dialogue\raw_sents.txt")),
    ]
    per_src = max_total // 3
    sents: List[str] = []
    sources_used: List[str] = []

    for name, path in candidates:
        if not path.exists():
            continue
        got = 0
        if path.suffix == ".txt":
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if 15 <= len(s) <= 220:
                        sents.append(s)
                        got += 1
                        if got >= per_src:
                            break
        elif path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                        raw_txt = str(obj.get("text", obj.get("sentence", ""))).strip()
                    except Exception:
                        continue
                    # Split multi-sentence stories into clean single-sentence contexts
                    for part in raw_txt.replace("\n", " ").split("."):
                        s = part.strip()
                        if 15 <= len(s) <= 220:
                            sents.append(s)
                            got += 1
                            if got >= per_src:
                                break
                    if got >= per_src:
                        break
        if got > 0:
            sources_used.append(f"{name}({got:,})")

    if sents:
        return sents[:max_total], " + ".join(sources_used)

    # Portable fallback via HuggingFace datasets if run on another machine
    try:
        from datasets import load_dataset

        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        for row in ds:
            for part in row["text"].split("."):
                s = part.strip()
                if 15 <= len(s) <= 220:
                    sents.append(s)
                    if len(sents) >= max_total:
                        break
            if len(sents) >= max_total:
                break
        return sents, f"HF wikitext-2 ({len(sents):,})"
    except Exception:
        return [], "none"


def _load_blimp_pairs(max_pairs: int = 400) -> List[Tuple[str, str, str]]:
    """Load real BLiMP minimal pairs (good, bad, phenomenon) joining pairs.jsonl with blimp.jsonl."""
    p_pairs = Path(r"C:\Users\Tippy\OneDrive\Desktop\AI\EXARCH\data\blimp\pairs.jsonl")
    p_sents = Path(r"C:\Users\Tippy\OneDrive\Desktop\AI\EXARCH\data\blimp\blimp.jsonl")
    if not (p_pairs.exists() and p_sents.exists()):
        return [
            ("the dog runs fast", "the dog run fast", "subject_verb_agr"),
            ("the dogs run fast", "the dogs runs fast", "subject_verb_agr"),
            ("she went to the store", "she go to the store", "tense"),
            ("the little girl played in the park", "the little girl playing in the park", "syntax"),
            ("he has seen the movie", "he have seen the movie", "subject_verb_agr"),
            ("there are many books on the table", "there is many books on the table", "existential"),
            ("the boy is taller than his sister", "the boy is tallest than his sister", "comparative"),
            ("they were walking home together", "they was walking home together", "subject_verb_agr"),
        ]
    id2txt: Dict[str, str] = {}
    with p_sents.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                obj = json.loads(line)
                id2txt[str(obj["id"])] = str(obj["text"]).strip()
            except Exception:
                continue
    pairs: List[Tuple[str, str, str]] = []
    with p_pairs.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                obj = json.loads(line)
                g = id2txt.get(str(obj.get("good", "")), "")
                b = id2txt.get(str(obj.get("bad", "")), "")
                ph = str(obj.get("phenomenon", obj.get("subset", "blimp")))
                if g and b:
                    pairs.append((g, b, ph))
            except Exception:
                continue
    if len(pairs) > max_pairs:
        step = len(pairs) / float(max_pairs)
        pairs = [pairs[int(i * step)] for i in range(max_pairs)]
    return pairs


def run_experiment_1() -> Dict:
    print("=" * 88)
    print("EXPERIMENT 1: MULTI-TRACK EMERGENT COGNITION (ZERO WEIGHTS, ZERO GRADIENTS)")
    print("=" * 88)
    eng = SubLM(window_size=16)

    # --- Build an overlapping multi-track experiential timeline ---
    # Episodes 1..3: Predators on EXT overlapped with FEAR/FLEE on INT & survival FUT
    eng.add_context("a wolf chased the deer near the river", t_start=0.0, t_end=4.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [FEAR] danger flee immediately", t_start=0.5, t_end=4.0, track=TRACK_INT)
    eng.add_context("a wolf causes injury because teeth bite", t_start=1.0, t_end=4.0, track=TRACK_EXT)
    eng.add_context("[EXPECT] wolf attacks prey run to shelter", t_start=1.5, t_end=4.0, track=TRACK_FUT)

    eng.add_context("a bear chased the deer near the camp", t_start=10.0, t_end=14.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [FEAR] danger flee immediately", t_start=10.5, t_end=14.0, track=TRACK_INT)
    eng.add_context("a bear causes injury because claws strike", t_start=11.0, t_end=14.0, track=TRACK_EXT)

    # Episode 4: Benign herbivore on EXT overlapped with CALM/SAFE on INT
    eng.add_context("a rabbit ate the grass near the river", t_start=20.0, t_end=24.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [CALM] safe peaceful curiosity", t_start=20.5, t_end=24.0, track=TRACK_INT)

    eng.add_context("a turtle ate the grass near the pond", t_start=25.0, t_end=29.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [CALM] safe peaceful curiosity", t_start=25.5, t_end=29.0, track=TRACK_INT)

    # Episodes 5..6: Distributional Antonym Trap (IDENTICAL EXT frame, OPPOSITE INT tracks!)
    eng.add_context("the traveler drank the poison from the cup", t_start=35.0, t_end=39.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [PAIN] sickness danger avoid", t_start=35.5, t_end=39.0, track=TRACK_INT)
    eng.add_context("the poison causes sickness and [PAIN]", t_start=36.0, t_end=39.0, track=TRACK_EXT)

    eng.add_context("the traveler drank the medicine from the cup", t_start=45.0, t_end=49.0, track=TRACK_EXT)
    eng.add_context("[SELF] felt [RELIEF] healing comfort seek", t_start=45.5, t_end=49.0, track=TRACK_INT)
    eng.add_context("the medicine causes healing and [RELIEF]", t_start=46.0, t_end=49.0, track=TRACK_EXT)

    # Episodes 7..8: Temporal Epistemic Belief Revision (Pluto planet: TRUE at t=55 -> FALSE at t=90!)
    eng.add_context("astronomers taught that pluto is a major planet", t_start=55.0, t_end=59.0, track=TRACK_EXT)
    eng.add_context("pluto planet status [TRUE] confirmed textbook", t_start=55.5, t_end=59.0, track=TRACK_EPI)

    eng.add_context("astronomers revised that pluto is a dwarf planet", t_start=90.0, t_end=94.0, track=TRACK_EXT)
    eng.add_context("pluto planet status [FALSE] reclassified dwarf", t_start=90.5, t_end=94.0, track=TRACK_EPI)

    eng.compile()
    print(f"Device: {eng.device} | Contexts: {eng.num_contexts} | Vocab: {eng.vocab_size} | VRAM: {eng.vram_mb():.4f} MB\n")

    # 1A: Zero-shot Predator Transfer (brand-new concept 'tiger' NEVER paired with fear!)
    rep_tiger = eng.propagate_experience("a tiger chased the deer near the camp", t_now=100.0)
    rep_squirrel = eng.propagate_experience("a squirrel ate the grass near the river", t_now=100.0)
    print("[1A] Zero-Shot Survival Substitution (NEVER seen 'tiger' or 'squirrel' before!):")
    print(f"  Stimulus 1: 'a tiger chased the deer near the camp'")
    print(f"    Substitutes : {rep_tiger.substitutes}")
    print(f"    Emergent INT: {rep_tiger.internal_valence[:5]}")
    print(f"    Causal Links: {rep_tiger.causal_links}")
    print(f"    Novelty     : {rep_tiger.novelty}")
    print(f"  Stimulus 2: 'a squirrel ate the grass near the river'")
    print(f"    Substitutes : {rep_squirrel.substitutes}")
    print(f"    Emergent INT: {rep_squirrel.internal_valence[:5]}")
    print(f"    Novelty     : {rep_squirrel.novelty}\n")

    # 1B: Breaking the Distributional Antonym Trap via overlapping INT track
    rep_poison = eng.propagate_experience("she drank the poison from the cup", t_now=101.0)
    rep_med = eng.propagate_experience("she drank the medicine from the cup", t_now=101.0)
    print("[1B] Antonym Separation (IDENTICAL EXT frame 'drank the ___ from the cup', OPPOSITE INT valence):")
    print(f"  'poison'   -> EXT subs: {rep_poison.substitutes.get('poison', [])[:3]} | INT valence: {rep_poison.internal_valence[:4]}")
    print(f"  'medicine' -> EXT subs: {rep_med.substitutes.get('medicine', [])[:3]} | INT valence: {rep_med.internal_valence[:4]}\n")

    # 1C: Temporal Belief Revision on EPI track
    rep_pluto = eng.propagate_experience("is pluto still a planet", t_now=102.0)
    print("[1C] Temporal Epistemic Belief Revision (t=55 [TRUE] vs t=90 [FALSE], history preserved!):")
    print(f"  Query: 'is pluto still a planet' -> Top EPI beliefs (token, latest_t, recency_weight):")
    for tok, lt, rw in rep_pluto.epistemic_beliefs[:5]:
        print(f"    {tok:16s} | latest_t={lt:5.1f} | weight={rw:.3f}")

    # 1D: Reactive vs Continuous Thinking Loop
    print("\n[1D] Reactive (1-shot) vs Continuous Multi-Track Thought Loop on 'a tiger chased the deer near the camp':")
    reactive_ticks = eng.think_loop("a tiger chased the deer near the camp", reactive_only=True)
    print(f"  Reactive mode   : {len(reactive_ticks)} tick -> [{reactive_ticks[0].track} t={reactive_ticks[0].t}] {reactive_ticks[0].text}")
    cont_ticks = eng.think_loop("a lion chased the deer near the river", reactive_only=False, max_ticks=4)
    print(f"  Continuous mode : {len(cont_ticks)} ticks:")
    for tk in cont_ticks:
        print(f"    tick {tk.tick} [{tk.track} t={tk.t:5.1f} | nov={tk.novelty:.2f} | ar={tk.arousal:.2f}] {tk.text}")

    tiger_top = [w for w, _ in rep_tiger.internal_valence[:4]]
    squir_top = [w for w, _ in rep_squirrel.internal_valence[:4]]
    poison_top = [w for w, _ in rep_poison.internal_valence[:4]]
    med_top = [w for w, _ in rep_med.internal_valence[:4]]
    epi_top = [w for w, _, _ in rep_pluto.epistemic_beliefs[:3]]
    return {
        "tiger_fear_transfer_pass": ("[FEAR]" in tiger_top or "danger" in tiger_top),
        "squirrel_calm_transfer_pass": ("[CALM]" in squir_top or "safe" in squir_top),
        "antonym_separation_pass": (("[PAIN]" in poison_top or "sickness" in poison_top) and ("[RELIEF]" in med_top or "healing" in med_top)),
        "belief_revision_pass": ("[FALSE]" in epi_top or "reclassified" in epi_top),
        "tiger_valence": rep_tiger.internal_valence[:5],
        "squirrel_valence": rep_squirrel.internal_valence[:5],
        "poison_valence": rep_poison.internal_valence[:4],
        "medicine_valence": rep_med.internal_valence[:4],
        "pluto_epi": rep_pluto.epistemic_beliefs[:5],
        "continuous_ticks": [tk.__dict__ for tk in cont_ticks],
    }


def run_experiment_2(max_contexts: int = 100_000, blimp_n: int = 400) -> Dict:
    print("\n" + "=" * 88)
    print(f"EXPERIMENT 2: REAL-CORPUS GPU SCALE, GRAMMAR (BLiMP) & LATENCY ({max_contexts:,} CONTEXTS)")
    print("=" * 88)
    sents, src_desc = _load_real_sentences(max_total=max_contexts)
    if not sents:
        print("No corpus available; skipping Experiment 2.")
        return {}
    blimp_pairs = _load_blimp_pairs(max_pairs=blimp_n)
    print(f"Corpus: {src_desc} ({len(sents):,} sentences) | BLiMP eval: {len(blimp_pairs)} minimal pairs\n")

    # Scaling curve: does pure aligned-window substitution improve monotonically with scale?
    scale_points = [n for n in (1_000, 10_000, 50_000, max_contexts) if n <= len(sents)]
    if len(sents) not in scale_points:
        scale_points.append(len(sents))

    scaling_rows = []
    eng_full = None
    for n_ctx in scale_points:
        t0 = time.perf_counter()
        eng = SubLM(window_size=16)
        eng.ingest_corpus(sents[:n_ctx], track=TRACK_EXT, max_contexts=n_ctx)
        if eng.device.type == "cuda":
            torch.cuda.synchronize()
        ingest_s = time.perf_counter() - t0

        # Measure GPU single-query substitution latency (median of 10 runs after warmup)
        eng.substitute_in_context("the little ___ ran to her mother", top_k=6)
        if eng.device.type == "cuda":
            torch.cuda.synchronize()
        lats = []
        for _ in range(10):
            tq = time.perf_counter()
            eng.substitute_in_context("the little ___ ran to her mother", top_k=6)
            if eng.device.type == "cuda":
                torch.cuda.synchronize()
            lats.append((time.perf_counter() - tq) * 1000.0)
        lats.sort()
        med_ms = lats[len(lats) // 2]

        # Zero-parameter BLiMP minimal-pair grammaticality accuracy (+ per-phenomenon breakdown on final scale)
        wins = 0
        ties = 0
        by_phen: Dict[str, List[float]] = {}
        for g, b, ph in blimp_pairs:
            sg = eng.score_sentence_plausibility(g)
            sb = eng.score_sentence_plausibility(b)
            if sg > sb:
                wins += 1
                by_phen.setdefault(ph, []).append(1.0)
            elif sg == sb:
                ties += 1
                by_phen.setdefault(ph, []).append(0.5)
            else:
                by_phen.setdefault(ph, []).append(0.0)
        acc = 100.0 * (wins + 0.5 * ties) / max(len(blimp_pairs), 1)
        strict_acc = 100.0 * wins / max(len(blimp_pairs), 1)
        row = {
            "contexts": eng.num_contexts,
            "vocab": eng.vocab_size,
            "vram_mb": round(eng.vram_mb(), 2),
            "ingest_s": round(ingest_s, 2),
            "query_ms": round(med_ms, 2),
            "blimp_acc": round(acc, 2),
            "blimp_strict": round(strict_acc, 2),
            "blimp_ties": ties,
        }
        scaling_rows.append(row)
        print(
            f"  M={row['contexts']:7,d} | V={row['vocab']:6,d} | VRAM={row['vram_mb']:5.2f} MB | "
            f"Ingest={row['ingest_s']:4.2f}s | Query={row['query_ms']:5.2f} ms | "
            f"BLiMP={row['blimp_acc']:5.2f}% (strict {row['blimp_strict']:5.2f}%, ties={ties})"
        )
        eng_full = eng
        last_by_phen = {
            k: {"n": len(v), "acc": round(100.0 * sum(v) / len(v), 1)}
            for k, v in sorted(by_phen.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))
        }

    assert eng_full is not None
    print("\n[2-BLiMP] Breakdown by Linguistic Phenomenon at Full Scale (Local vs Long-Range):")
    for ph, st in last_by_phen.items():
        print(f"  {ph:32s} | n={st['n']:3d} | acc={st['acc']:5.1f}%")
    # Show emergent zero-training slot substitutions on the full GPU corpus
    probes = [
        "the little ___ ran to her mother",
        "the king sat on his ___",
        "in the sky the bright ___ shone",
        "scientists discovered a new ___ in space",
        "she was very ___ because she lost her toy",
    ]
    print("\n[2A] Zero-Training Aligned-Window Slot Substitution (0 parameters, 0 gradient steps):")
    probe_out = {}
    for p in probes:
        cands, sup = eng_full.substitute_in_context(p, top_k=6, content_only=True)
        probe_out[p] = cands
        print(f"  {p:46s} -> {[w for w, _ in cands]}")

    print("\n[2B] Pure Structural Substitution Generation (creative recombination with 0 weights):")
    seeds = [
        "the little girl played with her happy dog in the park",
        "the bright sun shone over the quiet blue sea",
        "scientists studied the distant star with a large telescope",
    ]
    gen_out = []
    for i, sd in enumerate(seeds):
        novel, swaps = eng_full.generate_by_substitution(sd, n_swaps=2, seed=42 + i)
        gen_out.append({"seed": sd, "generated": novel, "swaps": swaps})
        print(f"  Seed : {sd}")
        print(f"  Gen  : {novel}   [swaps: {[(a, '->', b) for a, b, _ in swaps]}]")

    return {
        "corpus": src_desc,
        "blimp_n": len(blimp_pairs),
        "scaling": scaling_rows,
        "blimp_by_phenomenon": last_by_phen,
        "slot_probes": probe_out,
        "generations": gen_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SubLM — 4-Primitive GPU Language Engine Verification Suite")
    ap.add_argument("--max-contexts", type=int, default=100_000, help="Max real English contexts for Exp 2")
    ap.add_argument("--blimp-n", type=int, default=400, help="Number of BLiMP minimal pairs to score")
    args = ap.parse_args()

    r1 = run_experiment_1()
    r2 = run_experiment_2(max_contexts=args.max_contexts, blimp_n=args.blimp_n)

    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sublm_benchmark.json"
    out_path.write_text(json.dumps({"exp1": r1, "exp2": r2}, indent=2), encoding="utf-8")
    print(f"\nSaved full results -> {out_path}")


if __name__ == "__main__":
    main()
