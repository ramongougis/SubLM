# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""sublm/hierarchy.py — Pure-Symbolic Hierarchical Subcontext Compression (Zero Neural Weights).

Implements all three hierarchical levels on the exact same `int32[M, W]` GPU tensor format:
  - Level 0 (Surface Words + <BOS>/<EOS>): exact lexical idioms & local s-selection.
  - Level 1 (Unsupervised Substitution Classes [C_0..C_{K-1}]): groups open-class words
    purely by shared GPU (left1, right1) flanking-frame cosine similarity (Zipf-top anchors
    stay unmerged so grammatical glue like 'no', 'ever', 'who', 'after', 'is', 'are' stays exact!).
    Eliminates sparse proper-noun ties & generalizes across unseen vocabulary.
  - Level 2 (Harris Substitution-Invariant Constituent Collapse): identifies contiguous 2- and
    3-token Level-1 spans whose external flanking frames (l1, ___, r1) match a SINGLE Level-1
    concept class (Zellig Harris's 1951 substitution criterion!), collapsing phrases like
    'the [C_adj] [C_noun]' -> '[SUB_k]' so long-range dependencies (npi_licensing, island_effects)
    shrink into adjacent local frames inside the exact same GPU shifted-slice kernel!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"


@dataclass
class HierarchyStats:
    n_anchors: int
    n_classes: int
    n_collapsed_rules: int
    mean_len_l0: float
    mean_len_l1: float
    mean_len_l2: float
    compression_ratio: float
    build_s: float
    sample_classes: Dict[str, List[str]]
    sample_rules: List[Tuple[str, str, float]]


class HierarchicalSubcontextCompressor:
    """Zero-weight GPU compressor building L0 (words) -> L1 (subst classes) -> L2 (Harris subcontexts)."""

    def __init__(
        self,
        n_anchors: int = 90,
        n_classes: int = 64,
        n_proj_dim: int = 96,
        max_harris_rules: int = 120,
        harris_min_count: int = 35,
        harris_cos_thresh: float = 0.45,
        device: Optional[torch.device] = None,
    ):
        self.n_anchors = int(n_anchors)
        self.n_classes = int(n_classes)
        self.n_proj_dim = int(n_proj_dim)
        self.max_harris_rules = int(max_harris_rules)
        self.harris_min_count = int(harris_min_count)
        self.harris_cos_thresh = float(harris_cos_thresh)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # L1 vocabulary & word -> L1 id mapping
        self.l1_w2i: Dict[str, int] = {"<PAD>": 0, BOS_TOKEN: 1, EOS_TOKEN: 2, "<UNK_C>": 3}
        self.l1_i2w: List[str] = ["<PAD>", BOS_TOKEN, EOS_TOKEN, "<UNK_C>"]
        self.word_to_l1: Dict[str, int] = {}
        self.anchor_words: set[str] = set()
        self.class_centroids: Optional[torch.Tensor] = None  # float32[K, 2*D]
        self._proj_l: Optional[torch.Tensor] = None          # float32[V_sig, D]
        self._proj_r: Optional[torch.Tensor] = None          # float32[V_sig, D]
        self._sig_w2i: Dict[str, int] = {}

        # L2 Harris substitution-invariant span collapse rules: (a, b) -> target_l1_class_id
        self.harris_rules: Dict[Tuple[int, int], int] = {}
        self.harris_rule_meta: List[Tuple[str, str, float]] = []

        # Materialized multi-scale GPU tensors (int32[M, W+2] with <BOS>/<EOS>!)
        self.toks_l0: Optional[torch.Tensor] = None
        self.toks_l1: Optional[torch.Tensor] = None
        self.toks_l2: Optional[torch.Tensor] = None
        self.stats: Optional[HierarchyStats] = None

    def _add_l1_sym(self, sym: str) -> int:
        idx = self.l1_w2i.get(sym)
        if idx is None:
            idx = len(self.l1_i2w)
            self.l1_w2i[sym] = idx
            self.l1_i2w.append(sym)
        return idx

    @staticmethod
    def _add_bos_eos(toks: torch.Tensor, bos_id: int, eos_id: int) -> torch.Tensor:
        """Wrap each right-padded row [M, W] with <BOS> at col 0 and <EOS> right after last non-zero token."""
        M, W = toks.shape
        out = torch.zeros((M, W + 2), dtype=toks.dtype, device=toks.device)
        out[:, 0] = bos_id
        out[:, 1 : W + 1] = toks
        lengths = (toks != 0).sum(dim=1).to(torch.long)  # [M]
        eos_pos = (lengths + 1).clamp(max=W + 1)
        out[torch.arange(M, device=toks.device), eos_pos] = eos_id
        return out

    @torch.no_grad()
    def fit_and_compress(self, eng) -> HierarchyStats:
        """Discover L1 distributional substitution classes & L2 Harris constituent collapses purely from VRAM."""
        t0 = time.perf_counter()
        eng.compile()
        dev = eng.device
        self.device = dev

        ext_mask = eng.track == 0
        raw = eng.tokens[ext_mask]  # int32[M, W]
        M, W = raw.shape
        V = eng.vocab_size

        # Reserve <BOS>/<EOS> IDs for Level 0 tensor (without mutating core vocab)
        self.l0_bos = V
        self.l0_eos = V + 1
        self.toks_l0 = self._add_bos_eos(raw, self.l0_bos, self.l0_eos)  # [M, W+2]

        # ------------------------------------------------------------------
        # STEP 1 (Level 1): Unsupervised Distributional Substitution Classes
        # ------------------------------------------------------------------
        # Zipf-top `n_anchors` most frequent words act as exact grammatical anchors (the, a, is, no, ever, who...)
        unk_id = eng.w2i.get("<UNK>", -1)
        freq_pairs = [
            (eng.freq[i], i, eng.i2w[i])
            for i in range(1, V)
            if eng.freq[i] > 0 and i != unk_id and eng.i2w[i] not in ("<PAD>", "<UNK>")
        ]
        freq_pairs.sort(reverse=True)
        anchor_ids: List[int] = []
        # Also include key closed-class grammatical markers if present in vocab
        extra_gram = {
            "no", "not", "never", "ever", "any", "none", "nobody", "nothing", "hardly",
            "who", "what", "which", "whom", "whose", "where", "when", "why", "how",
            "is", "are", "was", "were", "am", "be", "been", "being", "has", "have", "had",
            "do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
            "if", "after", "before", "while", "because", "although", "unless", "until", "than", "that",
            "this", "these", "those", "some", "many", "much", "few", "several", "most", "all", "each", "every",
            "himself", "herself", "themselves", "itself", "myself", "yourself", "ourselves",
        }
        anchor_set: set[int] = set()
        for _, wid, w in freq_pairs[: self.n_anchors]:
            anchor_set.add(wid)
        for w in extra_gram:
            wid = eng.w2i.get(w)
            if wid is not None and wid > 0:
                anchor_set.add(wid)
        anchor_ids = sorted(anchor_set)

        self.l1_w2i = {"<PAD>": 0, BOS_TOKEN: 1, EOS_TOKEN: 2, "<UNK_C>": 3}
        self.l1_i2w = ["<PAD>", BOS_TOKEN, EOS_TOKEN, "<UNK_C>"]
        self.word_to_l1 = {}
        self.anchor_words = set()
        for wid in anchor_ids:
            w = eng.i2w[wid]
            self.anchor_words.add(w)
            self.word_to_l1[w] = self._add_l1_sym(w)

        # Build fast GPU random-projection (left1, right1) flanking-frame signatures for ALL words!
        # Context signature dim = 2 * D (left neighbor projection || right neighbor projection)
        D = self.n_proj_dim
        gen = torch.Generator(device="cpu").manual_seed(2026)
        proj_l = (torch.randn((V + 2, D), generator=gen, dtype=torch.float32) / math.sqrt(D)).to(dev)
        proj_r = (torch.randn((V + 2, D), generator=gen, dtype=torch.float32) / math.sqrt(D)).to(dev)
        proj_l[0] = 0.0
        proj_r[0] = 0.0
        if 0 < unk_id < V:
            proj_l[unk_id] = 0.0
            proj_r[unk_id] = 0.0
        self._proj_l = proj_l
        self._proj_r = proj_r

        # Accumulate left & right frame signatures across ALL M x W tokens on GPU in O(1) ops!
        l0 = self.toks_l0.to(torch.long)  # [M, W+2]
        centers = l0[:, 1:-1]             # [M, W]
        lefts = l0[:, :-2]                # [M, W]
        rights = l0[:, 2:]                # [M, W]
        valid = (centers > 0) & (centers < V)

        c_flat = centers[valid]           # [N_tok]
        l_flat = lefts[valid]
        r_flat = rights[valid]

        sig_l = torch.zeros((V, D), dtype=torch.float32, device=dev)
        sig_r = torch.zeros((V, D), dtype=torch.float32, device=dev)
        # Chunked index_add_ keeps peak VRAM tiny (<35 MB!) even at 100K contexts
        chunk = 120_000
        n_tok = c_flat.shape[0]
        for s in range(0, n_tok, chunk):
            e = min(s + chunk, n_tok)
            ci = c_flat[s:e]
            sig_l.index_add_(0, ci, proj_l[l_flat[s:e]])
            sig_r.index_add_(0, ci, proj_r[r_flat[s:e]])

        sig = torch.cat([sig_l, sig_r], dim=1)  # [V, 2*D]
        sig_norm = sig / sig.norm(dim=1, keepdim=True).clamp(min=1e-6)

        # Spherical k-means over frequent non-anchor open-class words (freq >= 5) -> K substitution classes!
        open_fit_ids = [wid for cnt, wid, _ in freq_pairs if wid not in anchor_set and cnt >= 5][:4000]
        open_all_ids = [wid for cnt, wid, _ in freq_pairs if wid not in anchor_set]

        K = min(self.n_classes, max(4, len(open_fit_ids) // 4))
        class_l1_ids = [self._add_l1_sym(f"[C_{k:02d}]") for k in range(K)]

        if open_fit_ids:
            fit_idx = torch.tensor(open_fit_ids, dtype=torch.long, device=dev)
            X = sig_norm[fit_idx]  # [N_fit, 2*D]
            # Deterministic k-means++ style spread init (fast max-min sampling on first 256)
            perm = torch.randperm(X.shape[0], generator=gen)[:K].to(dev)
            cents = X[perm].clone()
            for _ in range(18):
                assign = (X @ cents.T).argmax(dim=1)  # [N_fit]
                new_c = torch.zeros_like(cents)
                new_c.index_add_(0, assign, X)
                norms = new_c.norm(dim=1, keepdim=True)
                empty = (norms.squeeze(1) < 1e-6)
                if bool(empty.any()):
                    new_c[empty] = cents[empty]
                    norms = new_c.norm(dim=1, keepdim=True).clamp(min=1e-6)
                cents = new_c / norms
            self.class_centroids = cents  # [K, 2*D]

            # Assign EVERY open-class word in vocabulary to its nearest substitution class on GPU!
            all_idx = torch.tensor(open_all_ids, dtype=torch.long, device=dev)
            all_assign = (sig_norm[all_idx] @ cents.T).argmax(dim=1).tolist()
            for wid, ck in zip(open_all_ids, all_assign):
                self.word_to_l1[eng.i2w[wid]] = class_l1_ids[ck]

        # Build fast lookup tensor `l0_to_l1[V+2]` and project ALL M contexts to Level 1 on GPU!
        l0_to_l1 = torch.full((V + 2,), 3, dtype=torch.int32, device=dev)  # default <UNK_C>
        l0_to_l1[0] = 0
        l0_to_l1[self.l0_bos] = 1
        l0_to_l1[self.l0_eos] = 2
        for w, l1_id in self.word_to_l1.items():
            wid = eng.w2i.get(w)
            if wid is not None:
                l0_to_l1[wid] = l1_id
        self.toks_l1 = l0_to_l1[self.toks_l0.to(torch.long)]  # int32[M, W+2]

        # Collect readable examples of discovered classes (top-5 most frequent words per class)
        sample_classes: Dict[str, List[str]] = {}
        for _, wid, w in freq_pairs:
            if wid in anchor_set:
                continue
            sym = self.l1_i2w[self.word_to_l1.get(w, 3)]
            bucket = sample_classes.setdefault(sym, [])
            if len(bucket) < 6:
                bucket.append(w)

        # ------------------------------------------------------------------
        # STEP 2 (Level 2): Harris Substitution-Invariant Constituent Collapse
        # ------------------------------------------------------------------
        # Compute flanking-frame signatures of SINGLE Level-1 symbols (anchors + [C_k])
        V1 = len(self.l1_i2w)
        D2 = 64
        p1_l = (torch.randn((V1, D2), generator=gen, dtype=torch.float32) / math.sqrt(D2)).to(dev)
        p1_r = (torch.randn((V1, D2), generator=gen, dtype=torch.float32) / math.sqrt(D2)).to(dev)
        p1_l[0] = 0.0
        p1_r[0] = 0.0

        t1 = self.toks_l1.to(torch.long)  # [M, W+2]
        c1 = t1[:, 1:-1]
        l1_n = t1[:, :-2]
        r1_n = t1[:, 2:]
        v1_m = (c1 > 2)  # exclude PAD/BOS/EOS

        single_l = torch.zeros((V1, D2), dtype=torch.float32, device=dev)
        single_r = torch.zeros((V1, D2), dtype=torch.float32, device=dev)
        single_cnt = torch.zeros((V1,), dtype=torch.float32, device=dev)
        c1_f, l1_f, r1_f = c1[v1_m], l1_n[v1_m], r1_n[v1_m]
        for s in range(0, c1_f.shape[0], chunk):
            e = min(s + chunk, c1_f.shape[0])
            ci = c1_f[s:e]
            single_l.index_add_(0, ci, p1_l[l1_f[s:e]])
            single_r.index_add_(0, ci, p1_r[r1_f[s:e]])
            single_cnt.index_add_(0, ci, torch.ones_like(ci, dtype=torch.float32))

        single_sig = torch.cat([single_l, single_r], dim=1)  # [V1, 2*D2]
        single_sig = single_sig / single_sig.norm(dim=1, keepdim=True).clamp(min=1e-6)
        # Only allow collapsing spans INTO genuine open-class substitution categories ([C_00..C_K])!
        valid_target_ids = torch.tensor(class_l1_ids, dtype=torch.long, device=dev)
        target_sigs = single_sig[valid_target_ids]  # [K, 2*D2]

        # Score frequent adjacent Level-1 bigrams (a, b) by their EXTERNAL flanking frames (left_of_a, right_of_b)!
        # Harris Criterion: (a, b) is a true collapsible constituent iff its external frame matches a single [C_k]!
        a_tok = t1[:, 1:-2]   # [M, W-1]
        b_tok = t1[:, 2:-1]   # [M, W-1]
        ext_l = t1[:, 0:-3]   # left of a
        ext_r = t1[:, 3:]     # right of b
        pair_valid = (a_tok > 2) & (b_tok > 2)
        pair_keys = a_tok[pair_valid] * V1 + b_tok[pair_valid]
        uniq_keys, inv_idx, counts = torch.unique(pair_keys, return_inverse=True, return_counts=True)
        keep_mask = counts >= self.harris_min_count
        cand_keys = uniq_keys[keep_mask]
        cand_cnts = counts[keep_mask]

        self.harris_rules = {}
        self.harris_rule_meta = []

        if cand_keys.numel() > 0:
            # Take top 600 most frequent bigrams and compute their exact external flanking signatures on GPU
            top_n = min(600, int(cand_keys.numel()))
            top_cnts, top_ord = torch.topk(cand_cnts, k=top_n)
            sel_keys = cand_keys[top_ord]  # [top_n]
            # Map each occurrence in pair_keys -> [0..top_n-1] or -1
            key_to_slot = torch.full((V1 * V1,), -1, dtype=torch.long, device=dev)
            key_to_slot[sel_keys] = torch.arange(top_n, dtype=torch.long, device=dev)
            slots = key_to_slot[pair_keys]
            in_sel = slots >= 0
            sl_f = slots[in_sel]
            el_f = ext_l[pair_valid][in_sel]
            er_f = ext_r[pair_valid][in_sel]

            pair_l = torch.zeros((top_n, D2), dtype=torch.float32, device=dev)
            pair_r = torch.zeros((top_n, D2), dtype=torch.float32, device=dev)
            for s in range(0, sl_f.shape[0], chunk):
                e = min(s + chunk, sl_f.shape[0])
                si = sl_f[s:e]
                pair_l.index_add_(0, si, p1_l[el_f[s:e]])
                pair_r.index_add_(0, si, p1_r[er_f[s:e]])
            pair_sig = torch.cat([pair_l, pair_r], dim=1)
            pair_sig = pair_sig / pair_sig.norm(dim=1, keepdim=True).clamp(min=1e-6)

            # Cosine similarity between every candidate span (a, b) and every single-token class [C_k]!
            sims = pair_sig @ target_sigs.T  # [top_n, K]
            best_sim, best_k = sims.max(dim=1)

            scored_rules = []
            for idx_p in range(top_n):
                sc = float(best_sim[idx_p].item())
                if sc < self.harris_cos_thresh:
                    continue
                kval = int(sel_keys[idx_p].item())
                a_id, b_id = kval // V1, kval % V1
                # Never collapse critical polarity/wh/clause-boundary anchors away!
                a_sym, b_sym = self.l1_i2w[a_id], self.l1_i2w[b_id]
                protected_head = {
                    "no", "not", "never", "ever", "any", "nobody", "nothing", "hardly",
                    "who", "what", "which", "where", "when", "why", "how",
                    "if", "after", "before", "because", "while", "although", "unless", "until", "than",
                }
                if a_sym in protected_head or b_sym in protected_head:
                    continue
                tgt_l1 = int(valid_target_ids[int(best_k[idx_p].item())].item())
                cnt_v = int(top_cnts[idx_p].item())
                scored_rules.append((sc * math.log1p(cnt_v), sc, a_id, b_id, tgt_l1))

            scored_rules.sort(reverse=True)
            for _, sc, a_id, b_id, tgt_l1 in scored_rules[: self.max_harris_rules]:
                self.harris_rules[(a_id, b_id)] = tgt_l1
                self.harris_rule_meta.append(
                    (f"{self.l1_i2w[a_id]} + {self.l1_i2w[b_id]}", self.l1_i2w[tgt_l1], round(sc, 3))
                )

        # Apply 2 passes of Harris constituent folding to compress Level 1 -> Level 2 (`toks_l2`)!
        self.toks_l2 = self._compress_l1_tensor_to_l2(self.toks_l1)

        len_l0 = float((self.toks_l0 != 0).sum(dim=1).float().mean().item()) - 2.0
        len_l1 = float((self.toks_l1 != 0).sum(dim=1).float().mean().item()) - 2.0
        len_l2 = float((self.toks_l2 != 0).sum(dim=1).float().mean().item()) - 2.0
        comp_ratio = len_l0 / max(len_l2, 1e-6)

        self.stats = HierarchyStats(
            n_anchors=len(anchor_ids),
            n_classes=K,
            n_collapsed_rules=len(self.harris_rules),
            mean_len_l0=round(len_l0, 2),
            mean_len_l1=round(len_l1, 2),
            mean_len_l2=round(len_l2, 2),
            compression_ratio=round(comp_ratio, 2),
            build_s=round(time.perf_counter() - t0, 2),
            sample_classes=dict(list(sample_classes.items())[:8]),
            sample_rules=self.harris_rule_meta[:12],
        )
        return self.stats

    def _fold_seq_l1_to_l2(self, seq: List[int], passes: int = 2) -> List[int]:
        """Greedy left-to-right Harris constituent collapse on a single Level-1 ID sequence."""
        cur = list(seq)
        rules = self.harris_rules
        if not rules:
            return cur
        for _ in range(passes):
            nxt: List[int] = []
            i = 0
            n = len(cur)
            changed = False
            while i < n:
                if i + 1 < n:
                    rep = rules.get((cur[i], cur[i + 1]))
                    if rep is not None:
                        nxt.append(rep)
                        i += 2
                        changed = True
                        continue
                nxt.append(cur[i])
                i += 1
            cur = nxt
            if not changed:
                break
        return cur

    @torch.no_grad()
    def _compress_l1_tensor_to_l2(self, toks_l1: torch.Tensor) -> torch.Tensor:
        """Apply Harris constituent folding across all M Level-1 rows -> compact Level-2 GPU tensor."""
        M, W2 = toks_l1.shape
        if not self.harris_rules:
            return toks_l1.clone()
        rows_cpu = toks_l1.cpu().tolist()
        out_rows: List[List[int]] = []
        for row in rows_cpu:
            # Strip trailing PAD zeros, fold inner tokens (keeping <BOS> and <EOS>), re-pad!
            nz = [x for x in row if x != 0]
            folded = self._fold_seq_l1_to_l2(nz, passes=2)
            if len(folded) < W2:
                folded.extend([0] * (W2 - len(folded)))
            else:
                folded = folded[:W2]
            out_rows.append(folded)
        return torch.tensor(out_rows, dtype=torch.int32, device=self.device)

    # ------------------------------------------------------------------
    # Dynamic Projection of Any New Query Sentence (L0 -> L1 -> L2)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def project_sentence(self, toks: Sequence[str], eng) -> Tuple[List[int], List[int], List[int]]:
        """Project any sentence (including brand-new OOV words!) into (L0_ids, L1_ids, L2_ids)."""
        # Level 0 (with <BOS>/<EOS>)
        l0 = [self.l0_bos] + [eng.w2i.get(w, -1) for w in toks] + [self.l0_eos]

        # Level 1 (OOV words dynamically projected onto nearest substitution class via local (l1, r1) frame!)
        l1: List[int] = [1]  # <BOS>
        n = len(toks)
        for i, w in enumerate(toks):
            cid = self.word_to_l1.get(w)
            if cid is not None:
                l1.append(cid)
            elif self.class_centroids is not None and self._proj_l is not None and self._proj_r is not None:
                lw = eng.w2i.get(toks[i - 1], 0) if i > 0 else self.l0_bos
                rw = eng.w2i.get(toks[i + 1], 0) if i + 1 < n else self.l0_eos
                vec = torch.cat([self._proj_l[lw], self._proj_r[rw]], dim=0)
                vnorm = vec.norm().clamp(min=1e-6)
                best_k = int(((vec / vnorm) @ self.class_centroids.T).argmax().item())
                l1.append(self.l1_w2i[f"[C_{best_k:02d}]"])
            else:
                l1.append(3)
        l1.append(2)  # <EOS>

        # Level 2 (Harris constituent folding!)
        l2 = self._fold_seq_l1_to_l2(l1, passes=2)
        return l0, l1, l2

    def describe_zoom(self, toks: Sequence[str], eng) -> Dict[str, str]:
        """Human-readable L0 -> L1 -> L2 view of any sentence (for interactive /zoom inspection!)."""
        l0, l1, l2 = self.project_sentence(toks, eng)
        return {
            "L0_words": " ".join([BOS_TOKEN] + list(toks) + [EOS_TOKEN]),
            "L1_classes": " ".join(self.l1_i2w[i] for i in l1),
            "L2_harris": " ".join(self.l1_i2w[i] for i in l2),
        }

    # ------------------------------------------------------------------
    # Multi-Scale Conditional Frame Log-Probability Scoring on GPU
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _score_level_cond_logp(
        self,
        seq_ids: Sequence[int],
        mem_toks: torch.Tensor,
        alpha: float = 0.25,
    ) -> float:
        """Exact GPU conditional log-probability across 2-gram, 3-gram & bilateral sandwich frames!
        Unlike raw count sums, dividing by context frequency properly penalizes improbable continuations
        (such as transitive gerund + <EOS> in island violations or unlicensed 'ever' without 'no'!).
        """
        n = len(seq_ids)
        if n < 3 or mem_toks.shape[0] == 0:
            return -10.0

        M, W2 = mem_toks.shape
        # Left-to-right conditional + bilateral frame log-likelihood
        total_lp = 0.0
        scored = 0
        for i in range(1, n):  # include <EOS> at i = n-1 so truncated/island endings get scored!
            w = seq_ids[i]
            l1 = seq_ids[i - 1]
            l2 = seq_ids[i - 2] if i >= 2 else -1
            l3 = seq_ids[i - 3] if i >= 3 else -1
            r1 = seq_ids[i + 1] if i + 1 < n else -1

            if w <= 0 or l1 <= 0:
                continue

            # All aligned positions p >= 1 where mem[:, p-1] == l1
            m_l1 = mem_toks[:, :-1] == l1          # [M, W2-1]
            m_w = mem_toks[:, 1:] == w             # [M, W2-1]

            c_l1 = float(m_l1.sum().item())
            c_bi = float((m_l1 & m_w).sum().item())
            lp_bi = math.log((c_bi + alpha) / (c_l1 + 25.0 * alpha))

            lp_tri = lp_bi
            if l2 > 0:
                m_l2 = mem_toks[:, :-2] == l2      # [M, W2-2]
                m_l1_t = m_l1[:, 1:]
                m_w_t = m_w[:, 1:]
                ctx_2 = m_l2 & m_l1_t
                c_ctx2 = float(ctx_2.sum().item())
                if c_ctx2 > 0:
                    c_tri = float((ctx_2 & m_w_t).sum().item())
                    lp_tri = math.log((c_tri + alpha) / (c_ctx2 + 12.0 * alpha))

            # 4-gram lookback (captures longer-range L2 collapsed dependencies like 'no [C_np] has ever'!)
            lp_quad = lp_tri
            if l3 > 0 and l2 > 0:
                m_l3 = mem_toks[:, :-3] == l3
                m_l2_q = mem_toks[:, 1:-2] == l2
                m_l1_q = mem_toks[:, 2:-1] == l1
                m_w_q = mem_toks[:, 3:] == w
                ctx_3 = m_l3 & m_l2_q & m_l1_q
                c_ctx3 = float(ctx_3.sum().item())
                if c_ctx3 > 0:
                    c_quad = float((ctx_3 & m_w_q).sum().item())
                    lp_quad = math.log((c_quad + alpha) / (c_ctx3 + 8.0 * alpha))

            # Bilateral sandwich (l1, w, r1) / (l1, *, r1)
            lp_sand = lp_bi
            if r1 > 0:
                m_r1 = mem_toks[:, 2:] == r1       # [M, W2-2]
                ctx_s = m_l1[:, :-1] & m_r1
                c_ctxs = float(ctx_s.sum().item())
                if c_ctxs > 0:
                    c_sw = float((ctx_s & m_w[:, :-1]).sum().item())
                    lp_sand = math.log((c_sw + alpha) / (c_ctxs + 10.0 * alpha))

            total_lp += 0.20 * lp_bi + 0.30 * lp_tri + 0.25 * lp_quad + 0.25 * lp_sand
            scored += 1

        return total_lp / max(scored, 1)

    @torch.no_grad()
    def score_sentence_multiscale(
        self,
        toks: Sequence[str],
        eng,
        *,
        weights: Tuple[float, float, float] = (0.25, 0.45, 0.30),
    ) -> Tuple[float, float, float, float]:
        """Return (combined_score, score_L0, score_L1, score_L2) using pure GPU conditional frame likelihood."""
        assert self.toks_l0 is not None and self.toks_l1 is not None and self.toks_l2 is not None
        l0, l1, l2 = self.project_sentence(toks, eng)
        s0 = self._score_level_cond_logp(l0, self.toks_l0)
        s1 = self._score_level_cond_logp(l1, self.toks_l1)
        s2 = self._score_level_cond_logp(l2, self.toks_l2)
        w0, w1, w2 = weights
        comb = w0 * s0 + w1 * s1 + w2 * s2
        return comb, s0, s1, s2
