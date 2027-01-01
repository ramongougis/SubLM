# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""bench_webtext_scale.py — Memory-Safe Cloud GPU Scaling Benchmark for SubLM (A40 / H100 / H200).

Streams real WebText / FineWeb-Edu / WikiText-103 directly into pre-allocated int32 numpy/CUDA tensors
(avoiding Python List[List[int]] CPU RAM explosion at 10M+ contexts!), benchmarks the exact scaling law
from 100K -> 1M -> 10M+ contexts on real BLiMP minimal pairs (Flat vs L1 vs L2 Harris Hierarchy),
and optionally saves a ready-to-serve checkpoint for `observatory.py` over an SSH tunnel!

Examples:
  # Local RTX 2060 smoke test (~10s):
  python bench_webtext_scale.py --scales 2000,10000 --window 32 --blimp-n 40

  # Cloud A40 (48 GB) WebText scaling run (100K -> 1M -> 5M -> 10M contexts at W=32, ~1.5 GB VRAM!):
  python bench_webtext_scale.py --dataset openwebtext --scales 100000,1000000,5000000,10000000 --window 32 --blimp-n 400 --save-state results/webtext_10m.pt

  # Cloud H200 (141 GB) massive run (up to 50M contexts at W=32, ~7.5 GB VRAM!):
  python bench_webtext_scale.py --dataset openwebtext --scales 100000,1000000,10000000,50000000 --window 32 --blimp-n 400

  # Tunnel the live Web Observatory from your cloud pod back to your Windows browser:
  #   On cloud pod:
  #     python observatory.py --state results/webtext_10m.pt --window 32 --port 8766 --auto
  #   On your local Windows PowerShell (use 8765/8766 if local servers are stopped, or 9765/9766 alongside):
  #     ssh -N -L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766 root@<POD_IP> -p <POD_PORT>
  #   Then open http://127.0.0.1:8766 in your local browser!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from sublm import HierarchicalSubcontextCompressor, SubLM, TRACK_EXT
from sublm.engine import tokenize

REPO_ROOT = Path(__file__).resolve().parent
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def stream_dataset_sentences(dataset_name: str, max_chars: int = 750) -> Iterator[str]:
    """Stream clean prose sentences from HuggingFace (streaming=True) or local caches."""
    # Optional fast local mode for quick desktop smoke tests
    if dataset_name == "local":
        from demo import _load_real_sentences
        sents, _ = _load_real_sentences(max_total=500_000)
        for s in sents:
            yield s
        return

    from datasets import load_dataset

    if dataset_name == "openwebtext":
        ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True, trust_remote_code=True)
        text_key = "text"
    elif dataset_name == "fineweb":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        text_key = "text"
    elif dataset_name == "wikitext103":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        text_key = "text"
    else:
        ds = load_dataset(dataset_name, split="train", streaming=True)
        text_key = "text"

    for row in ds:
        raw = str(row.get(text_key, "")).strip()
        if len(raw) < 20:
            continue
        for part in _SENT_SPLIT_RE.split(raw):
            s = re.sub(r"\s+", " ", part.strip())
            if 18 <= len(s) <= max_chars and sum(ch.isalpha() for ch in s) >= 12:
                yield s


def load_cloud_blimp_pairs(max_pairs: int = 400) -> List[Tuple[str, str, str]]:
    """Load real BLiMP minimal pairs from local cache if present, else HuggingFace `nyu-mll/blimp`."""
    from demo import _load_blimp_pairs

    local_pairs = _load_blimp_pairs(max_pairs=max_pairs)
    if len(local_pairs) >= min(max_pairs, 30):
        return local_pairs

    # Portable cloud fallback: pull balanced real BLiMP subsets straight from HuggingFace!
    try:
        from datasets import load_dataset

        subsets = [
            ("adjunct_island", "island_effects"),
            ("wh_island", "island_effects"),
            ("matrix_question_npi_licensor_present", "npi_licensing"),
            ("npi_present_1", "npi_licensing"),
            ("animate_subject_passive", "s-selection"),
            ("animate_subject_trans", "s-selection"),
            ("causative", "argument_structure"),
            ("drop_argument", "argument_structure"),
            ("principle_A_c_command", "binding"),
            ("ellipsis_n_bar_1", "ellipsis"),
            ("wh_questions_object_gap", "filler_gap_dependency"),
            ("tough_vs_raising_1", "control_raising"),
        ]
        per_sub = max(4, max_pairs // len(subsets))
        pairs: List[Tuple[str, str, str]] = []
        for sub, phen in subsets:
            ds = load_dataset("nyu-mll/blimp", sub, split="train")
            for i in range(min(per_sub, len(ds))):
                pairs.append((ds[i]["sentence_good"], ds[i]["sentence_bad"], phen))
        return pairs[:max_pairs]
    except Exception:
        return local_pairs


class FastContiguousIngestor:
    """Packs millions of contexts directly into contiguous int32 NumPy arrays (4 bytes/tok, zero Python list bloat!)."""

    def __init__(self, max_contexts: int, window_size: int, vocab_cap: int = 1_000_000):
        self.max_M = int(max_contexts)
        self.W = int(window_size)
        self.vocab_cap = int(vocab_cap)
        self.tokens_np = np.zeros((self.max_M, self.W), dtype=np.int32)
        self.w2i: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.i2w: List[str] = ["<PAD>", "<UNK>"]
        self.freq: List[int] = [0, 0]
        self.count: int = 0
        self.raw_sample: List[str] = []  # Keep compact sample (up to 100K) for display/replay

    def _intern(self, w: str) -> int:
        wid = self.w2i.get(w)
        if wid is not None:
            self.freq[wid] += 1
            return wid
        if len(self.i2w) >= self.vocab_cap:
            self.freq[1] += 1
            return 1
        wid = len(self.i2w)
        self.w2i[w] = wid
        self.i2w.append(w)
        self.freq.append(1)
        return wid

    def ingest_until(self, sent_iter: Iterator[str], target_m: int) -> int:
        target = min(int(target_m), self.max_M)
        W = self.W
        arr = self.tokens_np
        added = 0
        for s in sent_iter:
            if self.count >= target:
                break
            toks = tokenize(s)
            if len(toks) < 4:
                continue
            n = min(len(toks), W)
            row = arr[self.count]
            for j in range(n):
                row[j] = self._intern(toks[j])
            if len(self.raw_sample) < 100_000:
                self.raw_sample.append(" ".join(toks[:n]))
            self.count += 1
            added += 1
        return added

    def build_sublm_view(self, n_rows: int, device: torch.device) -> SubLM:
        """Zero-copy slice into a GPU-resident SubLM ready for sub-ms queries & hierarchy compression."""
        eng = SubLM(window_size=self.W, device=str(device))
        eng.w2i = dict(self.w2i)
        eng.i2w = list(self.i2w)
        eng.freq = list(self.freq)
        eng.first_seen = [0.0] * len(self.i2w)
        toks_t = torch.from_numpy(self.tokens_np[:n_rows]).to(device=device, dtype=torch.int32)
        eng.tokens = toks_t
        eng.lengths = (toks_t != 0).sum(dim=1).to(torch.int16)
        eng.t_start = torch.arange(n_rows, dtype=torch.float32, device=device)
        eng.t_end = eng.t_start + 1.0
        eng.track = torch.full((n_rows,), TRACK_EXT, dtype=torch.int8, device=device)
        freq_t = torch.tensor(eng.freq, dtype=torch.float32, device=device)
        eng.idf_vec = 1.0 / torch.log(2.0 + freq_t).pow(0.75)
        eng.idf_vec[0] = 0.0
        eng.idf_vec[1] = 0.0  # Exclude <UNK> from substitution scoring!
        eng._raw_texts = self.raw_sample[:n_rows]
        eng._buf_tokens = []  # Avoid huge host Python list duplicate!
        eng._dirty = False
        eng.clock = float(n_rows)
        return eng


def _eval_blimp_pair_list(scores_g: List[float], scores_b: List[float], phens: List[str]) -> Dict:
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
        "ties": ties,
        "by_phenomenon": {k: round(100.0 * sum(v) / len(v), 1) for k, v in sorted(by_p.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SubLM Cloud GPU WebText Scaling Benchmark")
    ap.add_argument("--dataset", default="local", help="'local' | 'openwebtext' | 'fineweb' | 'wikitext103'")
    ap.add_argument("--scales", default="100000,1000000", help="Comma-separated context scale points")
    ap.add_argument("--window", type=int, default=32, help="Token window width W (32 for WebText scale, 128 for paragraphs)")
    ap.add_argument("--blimp-n", type=int, default=400, help="Number of BLiMP minimal pairs")
    ap.add_argument("--vocab-cap", type=int, default=1_000_000, help="Max vocab IDs before mapping rare tail to <UNK> (default 1M)")
    ap.add_argument("--hier-fit-cap", type=int, default=500_000, help="Max contexts used to fit L1/L2 hierarchy (keeps build fast!)")
    ap.add_argument("--save-state", default="", help="Optional path to save final checkpoint for observatory.py")
    args = ap.parse_args()

    scales = sorted(set(int(x.strip()) for x in args.scales.split(",") if x.strip()))
    max_m = scales[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 94)
    print(f"SUBLM CLOUD SCALE BENCHMARK | Device={device} | Dataset={args.dataset} | W={args.window} | MaxM={max_m:,}")
    print("=" * 94)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / (1024**3):.1f} GB VRAM)")

    pairs = load_cloud_blimp_pairs(max_pairs=args.blimp_n)
    phens = [p[2] for p in pairs]
    print(f"Loaded {len(pairs)} BLiMP minimal pairs across {len(set(phens))} phenomena.\n")

    ing = FastContiguousIngestor(max_contexts=max_m, window_size=args.window, vocab_cap=args.vocab_cap)
    sent_iter = stream_dataset_sentences(args.dataset, max_chars=max(280, args.window * 6))

    probes = [
        "the little ___ ran to her mother",
        "scientists discovered a new ___ in space",
        "she was very ___ because she lost her toy",
    ]
    rows_out = []
    eng_last: Optional[SubLM] = None

    for target_m in scales:
        t0 = time.perf_counter()
        added = ing.ingest_until(sent_iter, target_m)
        dt_in = time.perf_counter() - t0
        cur_m = ing.count
        if cur_m == 0:
            print("No contexts ingested; aborting.")
            return

        eng = ing.build_sublm_view(cur_m, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        vram_mb = eng.vram_mb()

        # Median single-query GPU aligned-window substitution latency
        eng.substitute_in_context(probes[0], top_k=6, content_only=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lats = []
        for _ in range(7):
            tq = time.perf_counter()
            eng.substitute_in_context(probes[0], top_k=6, content_only=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lats.append((time.perf_counter() - tq) * 1000.0)
        lats.sort()
        med_ms = lats[len(lats) // 2]

        # Fit L0 -> L1 -> L2 Harris Hierarchy (caps fit slice for instant build even at 50M rows!)
        fit_m = min(cur_m, int(args.hier_fit_cap))
        eng_fit = eng if fit_m == cur_m else ing.build_sublm_view(fit_m, device=device)
        hier = HierarchicalSubcontextCompressor(
            n_anchors=110,
            n_classes=64,
            max_harris_rules=120,
            harris_min_count=max(20, fit_m // 3000),
            harris_cos_thresh=0.45,
            device=device,
        )
        hst = hier.fit_and_compress(eng_fit)

        l1_g, l1_b, l2_g, l2_b = [], [], [], []
        for g, b, _ in pairs:
            _, _, s1g, s2g = hier.score_sentence_multiscale(tokenize(g), eng_fit)
            _, _, s1b, s2b = hier.score_sentence_multiscale(tokenize(b), eng_fit)
            l1_g.append(s1g); l1_b.append(s1b)
            l2_g.append(s2g); l2_b.append(s2b)
        r_l1 = _eval_blimp_pair_list(l1_g, l1_b, phens)
        r_l2 = _eval_blimp_pair_list(l2_g, l2_b, phens)

        probe_res = {}
        for pr in probes:
            cands, _ = eng.substitute_in_context(pr, top_k=5, content_only=True)
            probe_res[pr] = [w for w, _ in cands]

        row = {
            "contexts": cur_m,
            "vocab": len(ing.i2w),
            "vram_mb": round(vram_mb, 2),
            "ingest_s": round(dt_in, 2),
            "ingest_rate": round(added / max(dt_in, 1e-6), 0),
            "query_ms": round(med_ms, 2),
            "hier_build_s": hst.build_s,
            "blimp_L1": r_l1,
            "blimp_L2": r_l2,
            "probes": probe_res,
        }
        rows_out.append(row)
        print(
            f"M={cur_m:10,d} | V={len(ing.i2w):7,d} | VRAM={vram_mb:7.1f} MB | "
            f"In={dt_in:5.1f}s ({row['ingest_rate']:,.0f}/s) | Query={med_ms:6.2f} ms | "
            f"BLiMP L1={r_l1['acc']:5.2f}% L2={r_l2['acc']:5.2f}% "
            f"(island={r_l2['by_phenomenon'].get('island_effects', 0):.1f}%, "
            f"arg={r_l2['by_phenomenon'].get('argument_structure', 0):.1f}%)"
        )
        for pr, ws in probe_res.items():
            print(f"    {pr:44s} -> {ws}")
        eng_last = eng
        if cur_m < target_m:
            print(f"  [Stream exhausted at {cur_m:,} contexts]")
            break

    out_path = REPO_ROOT / "results" / f"webtext_scale_{args.dataset}_W{args.window}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"dataset": args.dataset, "window": args.window, "rows": rows_out}, indent=2), encoding="utf-8")
    print(f"\nSaved scaling results -> {out_path}")

    if args.save_state and eng_last is not None:
        # Save compact checkpoint (caps raw_texts to 100K sample so .pt stays lean and fast!)
        sp = Path(args.save_state)
        sp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "W": eng_last.W,
            "clock": eng_last.clock,
            "i2w": eng_last.i2w,
            "first_seen": eng_last.first_seen,
            "freq": eng_last.freq,
            "tokens": eng_last.tokens.cpu(),
            "t_start": eng_last.t_start.cpu(),
            "t_end": eng_last.t_end.cpu(),
            "track": eng_last.track.cpu(),
            "raw_texts": eng_last._raw_texts,
            "extra_meta": {"dataset": args.dataset, "ingested_docs": {}},
        }
        torch.save(payload, sp)
        print(f"Saved cloud checkpoint -> {sp} ({sp.stat().st_size / (1024**2):.1f} MB)")


if __name__ == "__main__":
    main()
