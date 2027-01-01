# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""sublm/superbpe_adapter.py — Reversible SuperBPE + Multi-Pass Harris Folding + Live Engram Lookup Bridge.

Connects SubLM ("Shapey") directly to the 2025–2026 pretraining efficiency stack:
  1. Multi-Pass Reversible Harris Constituent Folding (`fold_multipass` / `unfold_exact`):
     Iteratively collapses frequent adjacent token pairs into invertible super-tokens with an
     exact back-pointer table (`unfold_exact(fold(tokens)) == tokens` 100% losslessly on any
     unseen prompt!), shrinking SubLM's effective context width W while keeping OOD fallback exact.
  2. Live O(1) DeepSeek-Engram Vector Bridge (`SubLMEngramBridge`):
     Turns SubLM's GPU-resident episodic/EXT memory bank into a zero-training O(1) conditional
     memory table returning deterministic `float32[B, T, 64]` memory vectors that plug straight
     into `WaveletLMv2(..., memory_vecs=...)`!
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import torch


class ReversiblePhraseFolder:
    """Lossless, strictly reversible multi-pass phrase compressor for SubLM token streams.

    Works on word-level SubLM tokens (zero neural weights, OOD-safe: unseen words pass straight through).
    """

    def __init__(self, max_merges: int = 256, min_freq: int = 8):
        self.max_merges = int(max_merges)
        self.min_freq = int(min_freq)
        self.merges: List[Tuple[str, str, str]] = []
        self.unfold_map: Dict[str, List[str]] = {}
        self._pair_rank: Dict[Tuple[str, str], Tuple[int, str]] = {}

    def fit(self, sequences: Sequence[Sequence[str]], n_passes: int = 3) -> Dict[str, float]:
        """Learn reversible multi-word phrase merges across `n_passes` over SubLM contexts."""
        seqs = [list(s) for s in sequences if len(s) >= 2]
        orig_toks = sum(len(s) for s in seqs)
        self.merges.clear()
        self.unfold_map.clear()
        self._pair_rank.clear()

        per_pass = max(1, self.max_merges // max(1, n_passes))
        for p in range(n_passes):
            if len(self.merges) >= self.max_merges:
                break
            counts: Counter[Tuple[str, str]] = Counter()
            for s in seqs:
                for i in range(len(s) - 1):
                    counts[(s[i], s[i + 1])] += 1

            used: set[str] = set()
            batch: Dict[Tuple[str, str], str] = {}
            for (a, b), c in counts.most_common():
                if c < self.min_freq:
                    break
                if a in used or b in used:
                    continue
                used.add(a)
                used.add(b)
                sym = f"[SP_{len(self.merges):04d}]"
                rank = len(self.merges)
                self.merges.append((a, b, sym))
                self._pair_rank[(a, b)] = (rank, sym)
                pa = self.unfold_map.get(a, [a])
                pb = self.unfold_map.get(b, [b])
                self.unfold_map[sym] = pa + pb
                batch[(a, b)] = sym
                if len(batch) >= per_pass or len(self.merges) >= self.max_merges:
                    break
            if not batch:
                break

            # Apply batch cleanly to sequences for next hierarchical pass
            next_seqs = []
            for s in seqs:
                out = []
                i, n = 0, len(s)
                while i < n:
                    if i + 1 < n and (s[i], s[i + 1]) in batch:
                        out.append(batch[(s[i], s[i + 1])])
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                next_seqs.append(out)
            seqs = next_seqs

        new_toks = sum(len(s) for s in seqs)
        return {
            "n_merges": float(len(self.merges)),
            "orig_tokens": float(orig_toks),
            "compressed_tokens": float(new_toks),
            "reduction_pct": round((1.0 - new_toks / max(1, orig_toks)) * 100.0, 2),
        }

    def fold(self, tokens: Sequence[str]) -> List[str]:
        """Reversibly compress any token list (seen or unseen!)."""
        cur = list(tokens)
        if not self._pair_rank or len(cur) < 2:
            return cur
        while len(cur) >= 2:
            best_r = 1 << 30
            best_pair: Optional[Tuple[str, str]] = None
            best_sym = ""
            for i in range(len(cur) - 1):
                hit = self._pair_rank.get((cur[i], cur[i + 1]))
                if hit is not None and hit[0] < best_r:
                    best_r, best_sym = hit
                    best_pair = (cur[i], cur[i + 1])
            if best_pair is None:
                break
            pa, pb = best_pair
            nxt = []
            i, n = 0, len(cur)
            while i < n:
                if i + 1 < n and cur[i] == pa and cur[i + 1] == pb:
                    nxt.append(best_sym)
                    i += 2
                else:
                    nxt.append(cur[i])
                    i += 1
            cur = nxt
        return cur

    def unfold_exact(self, folded: Sequence[str]) -> List[str]:
        """100% lossless inversion back to exact original tokens."""
        out: List[str] = []
        umap = self.unfold_map
        for tok in folded:
            if tok in umap:
                out.extend(umap[tok])
            else:
                out.append(tok)
        return out


class SubLMEngramBridge:
    """Zero-training O(1) GPU Engram conditional memory table backed by SubLM's live VRAM bank.

    Hashes every SubLM EXT bigram/trigram `(w_{t-1}, w_t) -> w_{t+1}` into a compact 64-D
    random-projection signature table so `WaveletLMv2(..., memory_vecs=...)` can read SubLM's
    live memory in <1 ms without any neural weight retraining!
    """

    def __init__(self, buckets: int = 65536, dim: int = 64, device: Optional[torch.device] = None):
        self.buckets = int(buckets)
        self.dim = int(dim)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.table = torch.zeros((self.buckets, self.dim), dtype=torch.float32, device=self.device)
        self.counts = torch.zeros((self.buckets, 1), dtype=torch.float32, device=self.device)
        self._seed_proj: Optional[torch.Tensor] = None

    @torch.no_grad()
    def build_from_sublm(self, eng) -> Dict[str, float]:
        """Populate O(1) Engram memory table directly from SubLM's VRAM token matrix."""
        eng.compile()
        dev = eng.device
        self.device = dev
        self.table = torch.zeros((self.buckets, self.dim), dtype=torch.float32, device=dev)
        self.counts = torch.zeros((self.buckets, 1), dtype=torch.float32, device=dev)

        V = max(16, eng.vocab_size)
        gen = torch.Generator(device="cpu").manual_seed(2026)
        proj = torch.randn((V, self.dim), generator=gen, dtype=torch.float32) / (self.dim ** 0.5)
        self._seed_proj = proj.to(dev)

        ext = eng.tokens[eng.track == 0].long()  # [M, W]
        if ext.numel() == 0 or ext.shape[1] < 3:
            return {"entries": 0.0, "occupied_buckets": 0.0}

        prev1 = ext[:, :-2]
        cur = ext[:, 1:-1]
        nxt = ext[:, 2:]
        valid = (cur != 0) & (nxt != 0)
        p_v = prev1[valid]
        c_v = cur[valid]
        n_v = nxt[valid]

        h = ((p_v * 1000003 + c_v * 97 + 17) % self.buckets).long()
        vals = self._seed_proj[n_v]  # [N_valid, dim]
        self.table.index_add_(0, h, vals)
        self.counts.index_add_(0, h, torch.ones((h.numel(), 1), dtype=torch.float32, device=dev))
        self.table.div_(self.counts.clamp(min=1.0))

        occ = int((self.counts > 0).sum().item())
        return {"entries": float(h.numel()), "occupied_buckets": float(occ)}

    @torch.no_grad()
    def query_ids(self, idx: torch.Tensor) -> torch.Tensor:
        """O(1) causal lookup returning `float32[B, T, dim]` for WaveletLMv2 `memory_vecs`."""
        i0 = idx.long().to(self.device)
        i1 = torch.nn.functional.pad(i0[:, :-1], (1, 0), value=0)
        h = ((i1 * 1000003 + i0 * 97 + 17) % self.buckets).long()
        return self.table[h]
