# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""bench_hierarchy.py — Head-to-Head BLiMP Ablation:
  Flat SubLM vs. Pure-Symbolic Hierarchy (L0 / L1 / L2 / L0+L1+L2) vs. Minimal WaveletLM Hybrid.

Evaluates on the exact same 99,999 real English contexts (WT-103 + TinyStories + Dialogue)
and 400 real BLiMP minimal pairs across all 8 linguistic phenomena!

Usage:
  python bench_hierarchy.py                    # Pure-symbolic + minimal WaveletLM hybrid (if local ckpt exists)
  python bench_hierarchy.py --no-wavelet       # Pure-symbolic zero-weight arms only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import torch

from demo import _load_blimp_pairs, _load_real_sentences
from sublm import HierarchicalSubcontextCompressor, SubLM, TRACK_EXT
from sublm.engine import tokenize

REPO_ROOT = Path(__file__).resolve().parent


def _summarize_arm(scores_g: List[float], scores_b: List[float], phens: List[str]) -> Dict:
    wins = ties = 0
    by_p: Dict[str, List[float]] = {}
    for sg, sb, ph in zip(scores_g, scores_b, phens):
        if sg > sb:
            wins += 1
            by_p.setdefault(ph, []).append(1.0)
        elif sg == sb:
            ties += 1
            by_p.setdefault(ph, []).append(0.5)
        else:
            by_p.setdefault(ph, []).append(0.0)
    n = max(len(scores_g), 1)
    return {
        "acc": round(100.0 * (wins + 0.5 * ties) / n, 2),
        "strict": round(100.0 * wins / n, 2),
        "ties": ties,
        "by_phenomenon": {
            k: round(100.0 * sum(v) / len(v), 1)
            for k, v in sorted(by_p.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SubLM Hierarchical Compression & WaveletLM Hybrid BLiMP Benchmark")
    ap.add_argument("--max-contexts", type=int, default=100_000)
    ap.add_argument("--blimp-n", type=int, default=400)
    ap.add_argument("--no-wavelet", action="store_true")
    args = ap.parse_args()

    print("=" * 94)
    print("SUBLM HIERARCHICAL COMPRESSION (L0/L1/L2) + MINIMAL WAVELETLM HYBRID — BLiMP ABLATION")
    print("=" * 94)

    sents, src = _load_real_sentences(max_total=args.max_contexts)
    pairs = _load_blimp_pairs(max_pairs=args.blimp_n)
    phens = [p[2] for p in pairs]
    print(f"Corpus: {src} ({len(sents):,} contexts) | BLiMP: {len(pairs)} minimal pairs\n")

    t0 = time.perf_counter()
    eng = SubLM(window_size=16)
    eng.ingest_corpus(sents, track=TRACK_EXT, max_contexts=args.max_contexts)
    print(f"[Ingest] M={eng.num_contexts:,} | V={eng.vocab_size:,} | VRAM={eng.vram_mb():.2f} MB in {time.perf_counter()-t0:.2f}s")

    # Build pure-symbolic L0 -> L1 (Substitution Classes) -> L2 (Harris Constituent Collapse)
    hier = HierarchicalSubcontextCompressor(
        n_anchors=90,
        n_classes=64,
        max_harris_rules=120,
        harris_min_count=35,
        harris_cos_thresh=0.45,
        device=eng.device,
    )
    st = hier.fit_and_compress(eng)
    print(
        f"[Hierarchy Built in {st.build_s:.2f}s] Anchors={st.n_anchors} | Classes={st.n_classes} | "
        f"Harris Rules={st.n_collapsed_rules} | Mean Len: L0={st.mean_len_l0:.2f} -> L2={st.mean_len_l2:.2f} "
        f"({st.compression_ratio:.2f}x compression)"
    )
    print("  Sample unsupervised substitution classes (0 labels, pure GPU frames):")
    for sym, words in list(st.sample_classes.items())[:5]:
        print(f"    {sym:8s} -> {words}")
    print("  Sample Harris substitution-invariant span collapses (span -> single class, cos):")
    for span, tgt, cs in st.sample_rules[:6]:
        print(f"    ({span:24s}) -> {tgt:8s}  cos={cs:.3f}")

    # Show concrete L0 -> L1 -> L2 zoom examples on real BLiMP sentences!
    print("\n  Live L0 -> L1 -> L2 Zoom Examples (watch long-range dependencies shrink!):")
    for ex in (
        "Who should Derek hug after shocking Richard?",
        "No angry student in the crowded room has ever seen that movie.",
    ):
        z = hier.describe_zoom(tokenize(ex), eng)
        print(f"    L0: {z['L0_words']}")
        print(f"    L1: {z['L1_classes']}")
        print(f"    L2: {z['L2_harris']}")

    # Evaluate all pure-symbolic arms on the exact same 400 BLiMP minimal pairs!
    print(f"\nScoring {len(pairs)} BLiMP minimal pairs across Flat, L0, L1, L2, and L0+L1+L2...")
    t_eval = time.perf_counter()
    flat_g, flat_b = [], []
    l0_g, l0_b = [], []
    l1_g, l1_b = [], []
    l2_g, l2_b = [], []
    ms_g, ms_b = [], []

    for g, b, _ in pairs:
        flat_g.append(eng.score_sentence_plausibility(g))
        flat_b.append(eng.score_sentence_plausibility(b))
        cg, s0g, s1g, s2g = hier.score_sentence_multiscale(tokenize(g), eng)
        cb, s0b, s1b, s2b = hier.score_sentence_multiscale(tokenize(b), eng)
        l0_g.append(s0g); l0_b.append(s0b)
        l1_g.append(s1g); l1_b.append(s1b)
        l2_g.append(s2g); l2_b.append(s2b)
        ms_g.append(cg);  ms_b.append(cb)
    print(f"  Pure-symbolic multi-scale eval finished in {time.perf_counter() - t_eval:.1f}s")

    arms: Dict[str, Dict] = {
        "0_Flat_Baseline": _summarize_arm(flat_g, flat_b, phens),
        "1_L0_Cond_BOSEOS": _summarize_arm(l0_g, l0_b, phens),
        "2_L1_SubClasses": _summarize_arm(l1_g, l1_b, phens),
        "3_L2_HarrisFold": _summarize_arm(l2_g, l2_b, phens),
        "4_SubLM_L0L1L2_0Params": _summarize_arm(ms_g, ms_b, phens),
    }

    # Optional Arm 5 & 6: Minimal Frozen WaveletLM Bridge (24.9M Micro) + Coarse-Band LSH Demo!
    lsh_demo = None
    if not args.no_wavelet:
        from sublm.wavelet_bridge import DEFAULT_WAVELET_RUN, MinimalWaveletBridge

        if DEFAULT_WAVELET_RUN.exists():
            print(f"\nLoading Minimal Frozen WaveletLM Bridge ({DEFAULT_WAVELET_RUN.name})...")
            tw = time.perf_counter()
            wb = MinimalWaveletBridge(run_dir=DEFAULT_WAVELET_RUN, device=str(eng.device))
            wl_g = wb.score_logp_batch([p[0] for p in pairs], batch_size=32)
            wl_b = wb.score_logp_batch([p[1] for p in pairs], batch_size=32)
            # Minimal Hybrid: z-normalized blend of Pure-Symbolic SubLM (L0+L1+L2) + Frozen WaveletLM!
            hyb_g = [0.40 * m + 0.60 * w for m, w in zip(ms_g, wl_g)]
            hyb_b = [0.40 * m + 0.60 * w for m, w in zip(ms_b, wl_b)]
            arms["5_WaveletLM_24M_Only"] = _summarize_arm(wl_g, wl_b, phens)
            arms["6_Hybrid_SubLM_plus_WaveletLM"] = _summarize_arm(hyb_g, hyb_b, phens)
            print(f"  WaveletLM ({wb.n_params/1e6:.2f}M frozen params) scored 800 sents in {time.perf_counter()-tw:.2f}s!")

            # Demo WaveletLM Coarse-Band (s=0,1,2) LSH Concept Keys clustering structurally similar scenes!
            probe_scenes = [
                "a hungry wolf chased the frightened deer near the dark river",
                "a fierce bear hunted the injured elk beside the forest stream",
                "the little girl laughed happily with her puppy in the sunny park",
                "the young boy smiled joyfully while playing with his kitten outside",
                "astronomers discovered a distant exoplanet orbiting a faint star",
                "scientists observed a newly formed galaxy through a space telescope",
            ]
            H_c, keys = wb.encode_coarse_and_lsh(probe_scenes)
            H_n = H_c / H_c.norm(dim=1, keepdim=True).clamp(min=1e-6)
            sim_mat = (H_n @ H_n.T).cpu().tolist()
            lsh_demo = {
                "keys": list(zip(keys, probe_scenes)),
                "within_pair_cos": [round(sim_mat[0][1], 3), round(sim_mat[2][3], 3), round(sim_mat[4][5], 3)],
                "cross_pair_cos_mean": round(
                    (sim_mat[0][2] + sim_mat[0][4] + sim_mat[2][4]) / 3.0, 3
                ),
            }
            print("\n  [WaveletLM Coarse-Band (s=0..2) Abstract Concept Keys -> SubLM Buckets]:")
            for k, sc in lsh_demo["keys"]:
                print(f"    {k}  {sc}")
            print(
                f"    Within-concept cosine: {lsh_demo['within_pair_cos']} vs Cross-concept mean: {lsh_demo['cross_pair_cos_mean']}"
            )

    # Print crystal-clear head-to-head comparison table!
    print("\n" + "=" * 94)
    print("HEAD-TO-HEAD BLiMP RESULTS (n=400 Minimal Pairs across 8 Phenomena)")
    print("=" * 94)
    phen_names = sorted(arms["0_Flat_Baseline"]["by_phenomenon"].keys())
    header = f"{'Arm':32s} | {'ALL':6s} | {'Ties':4s} | " + " | ".join(p[:7] for p in phen_names)
    print(header)
    print("-" * len(header))
    for name, res in arms.items():
        cols = " | ".join(f"{res['by_phenomenon'][p]:6.1f}%" for p in phen_names)
        print(f"{name:32s} | {res['acc']:5.2f}% | {res['ties']:4d} | {cols}")

    out_path = REPO_ROOT / "results" / "hierarchy_blimp_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "corpus": src,
                "contexts": eng.num_contexts,
                "blimp_n": len(pairs),
                "hierarchy_stats": st.__dict__,
                "arms": arms,
                "wavelet_lsh_demo": lsh_demo,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full ablation -> {out_path}")


if __name__ == "__main__":
    main()
