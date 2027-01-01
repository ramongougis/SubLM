# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""sublm/engine.py — Minimalist 4-Primitive GPU Language Engine (Concepts, Contexts, Time, Substitution).

Zero neural weights. Zero gradient descent. Zero backpropagation.
Everything operates directly on 4 contiguous GPU tensors:
  1. Concepts      : vocab mapping words & internal markers -> int32 IDs (0 = PAD)
  2. Contexts      : tokens  int32[M, W]   (fixed-width context windows in VRAM; 1M x 128 = 512 MB!)
  3. Time & Tracks : t_start float32[M], t_end float32[M], track int8[M] in {EXT, INT, EPI, FUT}
  4. Substitution  : batched frame-aligned GPU tensor matching + cross-track temporal overlap propagation
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

TRACK_EXT: int = 0  # External sensory / linguistic world
TRACK_INT: int = 1  # Internal emotional / valence / self-monitoring stream
TRACK_EPI: int = 2  # Epistemic / subjective truth & temporal belief-revision stream
TRACK_FUT: int = 3  # Prospective / imagined future expectation stream

TRACK_NAMES: Dict[int, str] = {
    TRACK_EXT: "EXT",
    TRACK_INT: "INT",
    TRACK_EPI: "EPI",
    TRACK_FUT: "FUT",
}

_TOKEN_RE = re.compile(r"\[[A-Za-z0-9_]+\]|[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+")

_VALENCE_CARRIERS = frozenset({"[SELF]", "felt", "feels", "feel", "about", "immediately"})

_FUNCTION_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "by",
    "for", "with", "from", "as", "is", "are", "was", "were", "be", "been",
    "that", "this", "it", "its", "he", "she", "they", "we", "you", "i",
    "his", "her", "their", "our", "my", "had", "has", "have", "do", "does",
    "did", "not", "no", "so", "if", "then", "than", "into", "out", "up",
    "about", "over", "after", "before", "when", "where", "who", "what",
    "which", "will", "would", "could", "should", "can", "may", "might",
})

_CAUSAL_MARKERS = frozenset({
    "causes", "caused", "cause", "because", "leads", "led", "triggers",
    "triggered", "makes", "made", "produces", "produced", "results", "[CAUSES]",
})


def tokenize(text: str) -> List[str]:
    return [t.lower() if not t.startswith("[") else t.upper() for t in _TOKEN_RE.findall(text)]


@dataclass
class PropagationReport:
    stimulus: str
    t_now: float
    novelty: float
    direct_matches: int
    substitutes: Dict[str, List[Tuple[str, float]]]
    internal_valence: List[Tuple[str, float]]
    epistemic_beliefs: List[Tuple[str, float, float]]  # (marker/word, latest_t, weight)
    causal_links: List[str]
    future_expectations: List[str]


@dataclass
class ThoughtTick:
    tick: int
    t: float
    track: str
    text: str
    novelty: float
    arousal: float
    top_valence: str


class SubLM:
    """Minimal GPU-parallel engine built purely on Concepts, Contexts, Time, and Substitution."""

    def __init__(self, window_size: int = 128, device: Optional[str] = None):
        self.W = int(window_size)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Primitive 1: Bag of Concepts
        self.w2i: Dict[str, int] = {"<PAD>": 0}
        self.i2w: List[str] = ["<PAD>"]
        self.first_seen: List[float] = [0.0]
        self.freq: List[int] = [0]

        # Staging host buffers before GPU tensorization (enables O(N) streaming ingest)
        self._buf_tokens: List[List[int]] = []
        self._buf_t0: List[float] = []
        self._buf_t1: List[float] = []
        self._buf_track: List[int] = []
        self._raw_texts: List[str] = []

        # Primitives 2 & 3: Contiguous GPU Context & Time Tensors (materialized on compile())
        self.tokens: Optional[torch.Tensor] = None   # int32[M, W]
        self.lengths: Optional[torch.Tensor] = None  # int16[M]
        self.t_start: Optional[torch.Tensor] = None  # float32[M]
        self.t_end: Optional[torch.Tensor] = None    # float32[M]
        self.track: Optional[torch.Tensor] = None    # int8[M]
        self.idf_vec: Optional[torch.Tensor] = None  # float32[V] mild IDF damping
        self._dirty: bool = True
        self.clock: float = 0.0

    # ------------------------------------------------------------------
    # Primitive 1 & 2 & 3: Streaming Ingestion & GPU Materialization
    # ------------------------------------------------------------------
    def _intern(self, word: str, t: float) -> int:
        wid = self.w2i.get(word)
        if wid is None:
            wid = len(self.i2w)
            self.w2i[word] = wid
            self.i2w.append(word)
            self.first_seen.append(t)
            self.freq.append(1)
        else:
            self.freq[wid] += 1
        return wid

    def decode_row(self, idx: int) -> str:
        """Return text of context row `idx` (from raw cache if present, else decoded directly from GPU int32 tensor)."""
        if 0 <= idx < len(self._raw_texts):
            return self._raw_texts[idx]
        if self.tokens is not None and 0 <= idx < self.tokens.shape[0]:
            ids = self.tokens[idx].tolist()
            return " ".join(self.i2w[t] for t in ids if 0 < t < len(self.i2w))
        return ""

    @property
    def num_contexts(self) -> int:
        base = int(self.tokens.shape[0]) if self.tokens is not None else 0
        return base + len(self._buf_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.i2w)

    def add_context(
        self,
        text: str,
        *,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
        track: int = TRACK_EXT,
        duration: float = 1.0,
    ) -> int:
        """Record a single timestamped context onto EXT / INT / EPI / FUT."""
        toks = tokenize(text)
        if not toks:
            return -1
        if t_start is None:
            t_start = self.clock
            self.clock += duration
        if t_end is None:
            t_end = t_start + duration
        else:
            self.clock = max(self.clock, t_end)

        # Split long contexts into overlapping fixed-width windows if > W
        stride = max(1, self.W - 2)
        first_idx = -1
        for start in range(0, len(toks), stride):
            chunk = toks[start : start + self.W]
            ids = [self._intern(w, t_start) for w in chunk]
            if len(ids) < self.W:
                ids.extend([0] * (self.W - len(ids)))
            base_n = int(self.tokens.shape[0]) if self.tokens is not None else 0
            idx = base_n + len(self._buf_tokens)
            if first_idx == -1:
                first_idx = idx
            self._buf_tokens.append(ids)
            self._buf_t0.append(float(t_start))
            self._buf_t1.append(float(t_end))
            self._buf_track.append(int(track))
            if len(self._raw_texts) == idx:
                self._raw_texts.append(" ".join(chunk))
            if start + self.W >= len(toks):
                break
        self._dirty = True
        return first_idx

    def ingest_corpus(
        self,
        sentences: Iterable[str],
        *,
        track: int = TRACK_EXT,
        max_contexts: Optional[int] = None,
    ) -> int:
        """Fast streaming ingest of plain text sentences into contiguous fixed-width windows."""
        added = 0
        for s in sentences:
            if max_contexts is not None and self.num_contexts >= max_contexts:
                break
            idx = self.add_context(s, track=track, duration=1.0)
            if idx >= 0:
                added += 1
        self.compile()
        return added

    def compile(self) -> None:
        """Incrementally append newly staged contexts onto contiguous GPU tensors (O(new) instead of O(M)!)."""
        if not self._dirty:
            return
        if not self._buf_tokens:
            if self.tokens is None:
                self.tokens = torch.empty((0, self.W), dtype=torch.int32, device=self.device)
                self.lengths = torch.empty((0,), dtype=torch.int16, device=self.device)
                self.t_start = torch.empty((0,), dtype=torch.float32, device=self.device)
                self.t_end = torch.empty((0,), dtype=torch.float32, device=self.device)
                self.track = torch.empty((0,), dtype=torch.int8, device=self.device)
            self._dirty = False
            return

        new_toks = torch.tensor(self._buf_tokens, dtype=torch.int32, device=self.device)
        new_lens = (new_toks != 0).sum(dim=1).to(torch.int16)
        new_t0 = torch.tensor(self._buf_t0, dtype=torch.float32, device=self.device)
        new_t1 = torch.tensor(self._buf_t1, dtype=torch.float32, device=self.device)
        new_tr = torch.tensor(self._buf_track, dtype=torch.int8, device=self.device)

        if self.tokens is None or self.tokens.shape[0] == 0:
            self.tokens = new_toks
            self.lengths = new_lens
            self.t_start = new_t0
            self.t_end = new_t1
            self.track = new_tr
        else:
            self.tokens = torch.cat([self.tokens, new_toks], dim=0)
            self.lengths = torch.cat([self.lengths, new_lens], dim=0)
            self.t_start = torch.cat([self.t_start, new_t0], dim=0)
            self.t_end = torch.cat([self.t_end, new_t1], dim=0)
            self.track = torch.cat([self.track, new_tr], dim=0)

        self._buf_tokens.clear()
        self._buf_t0.clear()
        self._buf_t1.clear()
        self._buf_track.clear()

        freq_t = torch.tensor(self.freq, dtype=torch.float32, device=self.device)
        self.idf_vec = 1.0 / torch.log(2.0 + freq_t).pow(0.75)
        self.idf_vec[0] = 0.0
        unk_id = self.w2i.get("<UNK>", -1)
        if 0 <= unk_id < self.idf_vec.shape[0]:
            self.idf_vec[unk_id] = 0.0
        self._dirty = False

    def vram_mb(self) -> float:
        self.compile()
        total_bytes = (
            self.tokens.numel() * self.tokens.element_size()
            + self.lengths.numel() * self.lengths.element_size()
            + self.t_start.numel() * self.t_start.element_size()
            + self.t_end.numel() * self.t_end.element_size()
            + self.track.numel() * self.track.element_size()
        )
        return total_bytes / (1024.0 * 1024.0)

    # ------------------------------------------------------------------
    # Primitive 4: Aligned-Window GPU Parallel Substitution
    # ------------------------------------------------------------------
    @torch.no_grad()
    def substitute_frame(
        self,
        *,
        left2: Optional[str] = None,
        left1: Optional[str] = None,
        right1: Optional[str] = None,
        right2: Optional[str] = None,
        track: Optional[int] = TRACK_EXT,
        exclude: Optional[Sequence[str]] = None,
        top_k: int = 10,
        content_only: bool = False,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """Single-pass GPU aligned-window substitution across ALL M contexts x W positions.

        Every context position p is checked in parallel against the surrounding frame
        (left2, left1, _, right1, right2). Bilateral matches (both left1 and right1 match)
        receive a structural sandwich bonus so grammar emerges automatically without weights.
        Returns ([(concept, score), ...], total_frame_support).
        """
        self.compile()
        M, W = self.tokens.shape
        if M == 0:
            return [], 0.0

        toks = self.tokens  # [M, W]
        if track is not None:
            t_mask = self.track == track
            if not bool(t_mask.any()):
                return [], 0.0
            toks = toks[t_mask]
            M = toks.shape[0]

        unk_id = self.w2i.get("<UNK>", -1)

        def _wid(w: Optional[str]) -> int:
            if not w:
                return 0
            key = w.upper() if w.startswith("[") else w.lower()
            wid = self.w2i.get(key, -1)
            return -1 if (wid == unk_id and unk_id > 0) else wid

        l2, l1, r1, r2 = _wid(left2), _wid(left1), _wid(right1), _wid(right2)
        if l2 <= 0 and l1 <= 0 and r1 <= 0 and r2 <= 0:
            return [], 0.0

        # Pad 2 zeros on left & right so all shifts [p-2, p-1, p, p+1, p+2] align cleanly in O(1) ops!
        pad = torch.zeros((M, 2), dtype=toks.dtype, device=self.device)
        padded = torch.cat([pad, toks, pad], dim=1)  # [M, W + 4]

        m_l1 = (padded[:, 1 : W + 1] == l1) if l1 > 0 else torch.zeros((M, W), dtype=torch.bool, device=self.device)
        m_r1 = (padded[:, 3 : W + 3] == r1) if r1 > 0 else torch.zeros((M, W), dtype=torch.bool, device=self.device)
        m_l2 = (padded[:, 0:W] == l2) if l2 > 0 else torch.zeros((M, W), dtype=torch.bool, device=self.device)
        m_r2 = (padded[:, 4 : W + 4] == r2) if r2 > 0 else torch.zeros((M, W), dtype=torch.bool, device=self.device)

        # Bilateral flank gating: when BOTH left1 and right1 are present, strictly prefer bilateral
        # sandwich hits (left1 AND right1) so high-frequency unilateral collocations like "new york"
        # or "very much" cannot drown out true bilateral matches ("a new ___ in space") at 10M scale!
        non_pad_unk = (toks != 0) if unk_id <= 0 else ((toks != 0) & (toks != unk_id))
        use_strict_bi = False
        if l1 > 0 and r1 > 0:
            m_bi = m_l1 & m_r1 & non_pad_unk
            if int(m_bi.sum().item()) >= 2:
                use_strict_bi = True

        if use_strict_bi:
            score = m_bi.float() * 45.0
            if l2 > 0:
                score = score + (m_l2 & m_bi).float() * 180.0
            if r2 > 0:
                score = score + (m_bi & m_r2).float() * 180.0
            if l2 > 0 and r2 > 0:
                score = score + (m_l2 & m_bi & m_r2).float() * 600.0
        else:
            # Contiguous structural hierarchy fallback when bilateral hits are absent/sparse (<2)
            score = m_l1.float() * 1.0 + m_r1.float() * 1.0
            if l2 > 0 and l1 > 0:
                score = score + (m_l2 & m_l1).float() * 14.0
            if r1 > 0 and r2 > 0:
                score = score + (m_r1 & m_r2).float() * 14.0
            if l1 > 0 and r1 > 0:
                m_bi = m_l1 & m_r1
                score = score + m_bi.float() * 45.0
                if l2 > 0:
                    score = score + (m_l2 & m_bi).float() * 180.0
                if r2 > 0:
                    score = score + (m_bi & m_r2).float() * 180.0
                if l2 > 0 and r2 > 0:
                    score = score + (m_l2 & m_bi & m_r2).float() * 600.0

        valid = non_pad_unk & (score > 0)
        if not bool(valid.any()):
            return [], 0.0

        hit_ids = toks[valid].to(torch.int64)
        hit_w = score[valid]
        total_support = float(hit_w.sum().item())

        # Parallel GPU scatter-add over the entire vocabulary via bincount + mild IDF damping!
        agg = torch.bincount(hit_ids, weights=hit_w, minlength=self.vocab_size)
        if self.idf_vec is not None and self.idf_vec.shape[0] == agg.shape[0]:
            agg = agg * self.idf_vec
        agg[0] = 0.0
        if 0 < unk_id < self.vocab_size:
            agg[unk_id] = 0.0
        if exclude:
            for ex in exclude:
                eid = _wid(ex)
                if 0 < eid < self.vocab_size:
                    agg[eid] = 0.0

        k_pull = min(max(top_k * 6, 48), self.vocab_size - 1)
        vals, idxs = torch.topk(agg, k=k_pull)
        out: List[Tuple[str, float]] = []
        for v, idx in zip(vals.tolist(), idxs.tolist()):
            if v <= 0.0:
                break
            w = self.i2w[idx]
            if content_only and (w in _FUNCTION_WORDS or w.startswith("[") or len(w) <= 1):
                continue
            out.append((w, round(v, 3)))
            if len(out) >= top_k:
                break
        return out, total_support

    @torch.no_grad()
    def substitute_in_context(
        self,
        text: str,
        slot_word: str = "___",
        *,
        track: Optional[int] = TRACK_EXT,
        top_k: int = 8,
        content_only: bool = False,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """Fill a masked slot `___` inside a full sentence using aligned GPU frame substitution."""
        raw_parts = text.split(slot_word)
        if len(raw_parts) != 2:
            raise ValueError(f"Expected exactly one '{slot_word}' slot in: {text}")
        left = tokenize(raw_parts[0])
        right = tokenize(raw_parts[1])
        return self.substitute_frame(
            left2=left[-2] if len(left) >= 2 else None,
            left1=left[-1] if len(left) >= 1 else None,
            right1=right[0] if len(right) >= 1 else None,
            right2=right[1] if len(right) >= 2 else None,
            track=track,
            top_k=top_k,
            content_only=content_only,
        )

    @torch.no_grad()
    def find_substitutes(
        self,
        concept: str,
        *,
        track: int = TRACK_EXT,
        top_k: int = 8,
        max_frames: int = 12,
        content_only: bool = True,
    ) -> List[Tuple[str, float]]:
        """Discover concepts structurally substitutable for `concept` purely from shared contexts."""
        self.compile()
        key = concept.upper() if concept.startswith("[") else concept.lower()
        cid = self.w2i.get(key)
        if cid is None or self.tokens.shape[0] == 0:
            return []

        mask = (self.track == track) & (self.tokens == cid).any(dim=1)
        row_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if row_ids.numel() == 0:
            return []

        # Extract local surrounding frames where `concept` occurs
        frames: List[Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]] = []
        rows = self.tokens[row_ids[:max_frames]].tolist()
        for row in rows:
            for p, tid in enumerate(row):
                if tid == cid:
                    l2 = self.i2w[row[p - 2]] if p >= 2 and row[p - 2] != 0 else None
                    l1 = self.i2w[row[p - 1]] if p >= 1 and row[p - 1] != 0 else None
                    r1 = self.i2w[row[p + 1]] if p + 1 < self.W and row[p + 1] != 0 else None
                    r2 = self.i2w[row[p + 2]] if p + 2 < self.W and row[p + 2] != 0 else None
                    frames.append((l2, l1, r1, r2))
                    break

        agg: Dict[str, float] = {}
        for l2, l1, r1, r2 in frames:
            cands, _ = self.substitute_frame(
                left2=l2,
                left1=l1,
                right1=r1,
                right2=r2,
                track=track,
                exclude=[key],
                top_k=top_k * 2,
                content_only=content_only,
            )
            for w, sc in cands:
                agg[w] = agg.get(w, 0.0) + sc

        ranked = sorted(agg.items(), key=lambda kv: -kv[1])[:top_k]
        return [(w, round(s, 3)) for w, s in ranked]

    # ------------------------------------------------------------------
    # Cross-Track Temporal Overlap Propagation (Valence, Truth, Causation, Novelty)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _contexts_matching_any(self, words: Sequence[str], track: int) -> torch.Tensor:
        """Return float32[M] match weight for contexts on `track` containing any of `words`."""
        M = self.tokens.shape[0]
        weights = torch.zeros((M,), dtype=torch.float32, device=self.device)
        on_track = self.track == track
        for w, mult in words:
            wid = self.w2i.get(w)
            if wid is None or wid == 0:
                continue
            has_w = (self.tokens == wid).any(dim=1) & on_track
            weights = weights + has_w.float() * float(mult)
        return weights

    @torch.no_grad()
    def propagate_experience(
        self,
        stimulus: str,
        *,
        t_now: Optional[float] = None,
        record_ext: bool = False,
        top_subs: int = 4,
    ) -> PropagationReport:
        """Given a live EXT stimulus, propagate across overlapping INT, EPI, and FUT tracks via substitution!

        Mechanisms:
          1. Direct + Substituted EXT matching (e.g. brand-new 'tiger' substitutes to 'wolf'/'bear'!)
          2. Exact GPU temporal-interval intersection with INT -> emergent valence & flight/fight
          3. Recency-weighted temporal intersection with EPI -> subjective truth & belief revision
          4. Causal-marker extraction across matched/substituted contexts -> emergent causation
          5. Inverse substitution support -> emergent novelty / rarity signal
        """
        self.compile()
        if t_now is None:
            t_now = self.clock + 1.0
        toks = tokenize(stimulus)
        content = [w for w in toks if w not in _FUNCTION_WORDS and not w.startswith("[")]

        # 1. Discover structural substitutes for each content word in the stimulus's OWN frame!
        subs_map: Dict[str, List[Tuple[str, float]]] = {}
        weighted_concepts: List[Tuple[str, float]] = []
        total_frame_support = 0.0

        for i, w in enumerate(toks):
            if w in _FUNCTION_WORDS or w.startswith("["):
                continue
            is_known = w in self.w2i
            # Direct episodic memory gets priority when a concept is ALREADY known (breaks antonym trap!),
            # whereas unseen/novel concepts rely on structural substitutes (zero-shot predator transfer!).
            weighted_concepts.append((w, 5.0 if is_known else 1.0))
            l2 = toks[i - 2] if i >= 2 else None
            l1 = toks[i - 1] if i >= 1 else None
            r1 = toks[i + 1] if i + 1 < len(toks) else None
            r2 = toks[i + 2] if i + 2 < len(toks) else None
            cands, sup = self.substitute_frame(
                left2=l2,
                left1=l1,
                right1=r1,
                right2=r2,
                track=TRACK_EXT,
                exclude=[w],
                top_k=top_subs,
                content_only=True,
            )
            total_frame_support += sup
            if not cands and is_known:
                cands = self.find_substitutes(w, track=TRACK_EXT, top_k=top_subs)
            if cands:
                subs_map[w] = cands
                # Only propagate substitute concepts when `w` is novel/unseen (or lightly if known)
                sub_scale = 2.5 if not is_known else 0.15
                max_s = max(cands[0][1], 1.0)
                for sw, sc in cands:
                    weighted_concepts.append((sw, sub_scale * (sc / max_s)))

        # Novelty / Rarity from sparsity of concept frequencies + frame support
        unseen_frac = sum(1 for w in content if w not in self.w2i) / max(len(content), 1)
        frame_rarity = 1.0 / (1.0 + math.log1p(total_frame_support))
        novelty = round(min(1.0, 0.55 * frame_rarity + 0.45 * unseen_frac), 4)

        # 2. Score historical EXT contexts matching direct OR substituted concepts
        ext_w = self._contexts_matching_any(weighted_concepts, TRACK_EXT)
        direct_w = self._contexts_matching_any([(w, 1.0) for w in content], TRACK_EXT)
        direct_matches = int((direct_w > 0).sum().item())

        # Focus on the strongest matching EXT contexts (top tier >= 55% of max weight) so unrelated episodes stay quiet!
        max_ext_w = float(ext_w.max().item()) if ext_w.numel() > 0 else 0.0
        if max_ext_w > 0.0:
            active_ext_idx = torch.nonzero(ext_w >= 0.55 * max_ext_w, as_tuple=False).squeeze(-1)
            causal_ext_idx = torch.nonzero(ext_w >= 1.5, as_tuple=False).squeeze(-1)
        else:
            active_ext_idx = torch.empty((0,), dtype=torch.long, device=self.device)
            causal_ext_idx = active_ext_idx

        # 3. GPU Temporal Interval Intersection: EXT[active] x INT / EPI / FUT!
        int_valence: List[Tuple[str, float]] = []
        epi_beliefs: List[Tuple[str, float, float]] = []
        causal_links: List[str] = []
        fut_links: List[str] = []

        if active_ext_idx.numel() > 0:
            a_t0 = self.t_start[active_ext_idx].unsqueeze(1)  # [A, 1]
            a_t1 = self.t_end[active_ext_idx].unsqueeze(1)    # [A, 1]
            a_w = ext_w[active_ext_idx].unsqueeze(1)          # [A, 1]

            # --- Overlapping INT track -> Emergent Valence / Flight-or-Fight ---
            int_idx = torch.nonzero(self.track == TRACK_INT, as_tuple=False).squeeze(-1)
            if int_idx.numel() > 0:
                ov = (a_t0 <= self.t_end[int_idx].unsqueeze(0)) & (a_t1 >= self.t_start[int_idx].unsqueeze(0))
                int_scores = (ov.float() * a_w).sum(dim=0)  # [N_int]
                hit_int = int_scores > 0
                if bool(hit_int.any()):
                    h_rows = self.tokens[int_idx[hit_int]]  # [H, W]
                    h_w = int_scores[hit_int].unsqueeze(1).expand_as(h_rows)
                    valid_i = h_rows != 0
                    agg_i = torch.bincount(
                        h_rows[valid_i].to(torch.int64),
                        weights=h_w[valid_i],
                        minlength=self.vocab_size,
                    )
                    agg_i[0] = 0.0
                    vals, idxs = torch.topk(agg_i, k=min(16, self.vocab_size - 1))
                    for v, cid in zip(vals.tolist(), idxs.tolist()):
                        if v <= 0.0:
                            break
                        w = self.i2w[cid]
                        if w not in _FUNCTION_WORDS and w not in _VALENCE_CARRIERS:
                            int_valence.append((w, round(v, 3)))

            # --- Overlapping / Concept-Linked EPI track -> Subjective Truth & Temporal Revision ---
            epi_idx = torch.nonzero(self.track == TRACK_EPI, as_tuple=False).squeeze(-1)
            if epi_idx.numel() > 0:
                # Match EPI both by temporal overlap with active EXT AND direct concept overlap with stimulus!
                ov_e = (a_t0 <= self.t_end[epi_idx].unsqueeze(0)) & (a_t1 >= self.t_start[epi_idx].unsqueeze(0))
                epi_t_scores = (ov_e.float() * a_w).sum(dim=0)
                epi_c_scores = self._contexts_matching_any([(w, 2.0) for w in content], TRACK_EPI)[epi_idx]
                epi_comb = epi_t_scores + epi_c_scores
                hit_epi = epi_comb > 0
                if bool(hit_epi.any()):
                    # Weight by temporal recency so later belief revisions override earlier ones!
                    h_idx = epi_idx[hit_epi]
                    h_t = self.t_end[h_idx]
                    t_max = float(h_t.max().item())
                    recency = torch.exp(-0.08 * (t_max - h_t).clamp(min=0.0))
                    h_w = epi_comb[hit_epi] * recency
                    per_tok: Dict[str, Tuple[float, float]] = {}  # tok -> (latest_t, recency_weight)
                    for row_i, tw, wv in zip(h_idx.tolist(), h_t.tolist(), h_w.tolist()):
                        for tid in self.tokens[row_i].tolist():
                            if tid == 0:
                                continue
                            tok_s = self.i2w[tid]
                            if tok_s in _FUNCTION_WORDS or tok_s in content:
                                continue
                            prev_t, prev_w = per_tok.get(tok_s, (-1.0, 0.0))
                            per_tok[tok_s] = (max(prev_t, tw), prev_w + wv)
                    epi_beliefs = sorted(
                        [(k, round(v[0], 2), round(v[1], 3)) for k, v in per_tok.items()],
                        key=lambda x: (-x[2], -x[1]),
                    )[:8]

            # --- Overlapping FUT track -> Prospective Expectations ---
            fut_idx = torch.nonzero(self.track == TRACK_FUT, as_tuple=False).squeeze(-1)
            if fut_idx.numel() > 0:
                ov_f = (a_t0 <= self.t_end[fut_idx].unsqueeze(0)) & (a_t1 >= self.t_start[fut_idx].unsqueeze(0))
                fut_scores = (ov_f.float() * a_w).sum(dim=0)
                hit_f = torch.nonzero(fut_scores > 0, as_tuple=False).squeeze(-1)
                for fi in hit_f.tolist()[:5]:
                    fut_links.append(self.decode_row(int(fut_idx[fi].item())))

            # --- Causal Extraction across Matched / Substituted EXT contexts ---
            for row_i in causal_ext_idx.tolist()[:64]:
                raw = self.decode_row(row_i)
                if any(cm in raw.split() for cm in _CAUSAL_MARKERS):
                    if raw not in causal_links:
                        causal_links.append(raw)

        if record_ext:
            self.add_context(stimulus, t_start=t_now, t_end=t_now + 1.0, track=TRACK_EXT)

        return PropagationReport(
            stimulus=stimulus,
            t_now=round(t_now, 2),
            novelty=novelty,
            direct_matches=direct_matches,
            substitutes=subs_map,
            internal_valence=int_valence[:8],
            epistemic_beliefs=epi_beliefs,
            causal_links=causal_links[:6],
            future_expectations=fut_links[:5],
        )

    # ------------------------------------------------------------------
    # Grammar Plausibility Scoring (for Zero-Param BLiMP Evaluation!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score_sentence_plausibility(self, text: str, track: int = TRACK_EXT) -> float:
        """Pure aligned-window structural support score across all token slots in `text`.
        Higher = stronger bilateral substitution support in memory (0 neural weights!)."""
        self.compile()
        toks = tokenize(text)
        if len(toks) < 2 or self.tokens.shape[0] == 0:
            return 0.0

        M, W = self.tokens.shape
        toks_m = self.tokens[self.track == track] if track is not None else self.tokens
        if toks_m.shape[0] == 0:
            return 0.0
        M = toks_m.shape[0]
        pad = torch.zeros((M, 2), dtype=toks_m.dtype, device=self.device)
        padded = torch.cat([pad, toks_m, pad], dim=1)  # [M, W + 4]

        total = 0.0
        n = len(toks)
        for i, w in enumerate(toks):
            cid = self.w2i.get(w, -1)
            if cid <= 0:
                continue
            center = padded[:, 2 : W + 2] == cid
            if not bool(center.any()):
                continue
            l1 = self.w2i.get(toks[i - 1], -1) if i >= 1 else -1
            r1 = self.w2i.get(toks[i + 1], -1) if i + 1 < n else -1
            l2 = self.w2i.get(toks[i - 2], -1) if i >= 2 else -1
            r2 = self.w2i.get(toks[i + 2], -1) if i + 2 < n else -1

            m_l1 = (padded[:, 1 : W + 1] == l1) if l1 > 0 else None
            m_r1 = (padded[:, 3 : W + 3] == r1) if r1 > 0 else None
            m_l2 = (padded[:, 0:W] == l2) if l2 > 0 else None
            m_r2 = (padded[:, 4 : W + 4] == r2) if r2 > 0 else None

            slot_score = 0.0
            if m_l1 is not None:
                c = float((center & m_l1).sum().item())
                slot_score += 1.0 * math.log1p(c)
            if m_r1 is not None:
                c = float((center & m_r1).sum().item())
                slot_score += 1.0 * math.log1p(c)
            if m_l1 is not None and m_r1 is not None:
                c = float((center & m_l1 & m_r1).sum().item())
                slot_score += 3.0 * math.log1p(c)  # Exact 3-gram bilateral sandwich!
            if m_l2 is not None and m_l1 is not None:
                c = float((center & m_l2 & m_l1).sum().item())
                slot_score += 2.0 * math.log1p(c)
            if m_r1 is not None and m_r2 is not None:
                c = float((center & m_r1 & m_r2).sum().item())
                slot_score += 2.0 * math.log1p(c)
            total += slot_score
        return total / max(n, 1)

    # ------------------------------------------------------------------
    # Pure Substitution Generation & Optional Continuous Thinking Loop
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_by_substitution(
        self,
        seed_text: str,
        *,
        n_swaps: int = 2,
        track: int = TRACK_EXT,
        seed: int = 42,
    ) -> Tuple[str, List[Tuple[str, str, float]]]:
        """Generate a novel grammatical sentence purely by structurally aligned GPU slot substitution."""
        toks = tokenize(seed_text)
        if not toks:
            return seed_text, []
        rng = torch.Generator(device="cpu").manual_seed(seed)
        swaps: List[Tuple[str, str, float]] = []
        # Candidate content positions to substitute
        content_pos = [i for i, w in enumerate(toks) if w not in _FUNCTION_WORDS and not w.startswith("[")]
        if not content_pos:
            return seed_text, []

        perm = torch.randperm(len(content_pos), generator=rng).tolist()
        for pi in perm:
            if len(swaps) >= n_swaps:
                break
            pos = content_pos[pi]
            orig = toks[pos]
            l2 = toks[pos - 2] if pos >= 2 else None
            l1 = toks[pos - 1] if pos >= 1 else None
            r1 = toks[pos + 1] if pos + 1 < len(toks) else None
            r2 = toks[pos + 2] if pos + 2 < len(toks) else None
            cands, _ = self.substitute_frame(
                left2=l2,
                left1=l1,
                right1=r1,
                right2=r2,
                track=track,
                exclude=[orig] + toks,
                top_k=5,
                content_only=True,
            )
            if cands:
                # Pick among top-3 structurally supported substitutes for bounded creativity
                pick_k = min(3, len(cands))
                choice_i = int(torch.randint(0, pick_k, (1,), generator=rng).item())
                rep, sc = cands[choice_i]
                toks[pos] = rep
                swaps.append((orig, rep, sc))
        return " ".join(toks), swaps

    @torch.no_grad()
    def think_loop(
        self,
        stimulus: str,
        *,
        reactive_only: bool = False,
        max_ticks: int = 4,
        arousal_stop: float = 0.22,
    ) -> List[ThoughtTick]:
        """Demonstrate BOTH modes on the same 4 primitives:
          - reactive_only=True : 1-shot propagation on external stimulus, then zero compute.
          - reactive_only=False: continuous internal INT/FUT substitution loop that writes its own
            prospective thoughts onto advancing timestamps until arousal/novelty resolves!
        """
        history: List[ThoughtTick] = []
        active = stimulus
        t_cur = self.clock + 1.0
        # Record external stimulus on EXT
        self.add_context(stimulus, t_start=t_cur, t_end=t_cur + 1.0, track=TRACK_EXT)

        n_steps = 1 if reactive_only else max_ticks
        for tick in range(1, n_steps + 1):
            rep = self.propagate_experience(active, t_now=t_cur, record_ext=False)
            top_val = rep.internal_valence[0][0] if rep.internal_valence else "neutral"
            val_mag = rep.internal_valence[0][1] if rep.internal_valence else 0.0
            arousal = round(min(1.0, 0.50 * rep.novelty + 0.50 * (1.0 - math.exp(-0.25 * val_mag))), 3)

            if tick == 1:
                int_text = f"[SELF] feels {top_val} about {active}"
                self.add_context(int_text, t_start=t_cur, t_end=t_cur + 1.0, track=TRACK_INT)
                history.append(ThoughtTick(tick, round(t_cur, 1), "INT", int_text, rep.novelty, arousal, top_val))
            else:
                # Prospective FUT substitution: imagine a variant / countermeasure and write to FUT!
                imagined, swaps = self.generate_by_substitution(active, n_swaps=1, track=TRACK_EXT, seed=100 + tick)
                if not swaps and rep.future_expectations:
                    imagined = rep.future_expectations[0]
                fut_text = f"[EXPECT] if {imagined} then {top_val}"
                self.add_context(fut_text, t_start=t_cur, t_end=t_cur + 1.0, track=TRACK_FUT)
                history.append(ThoughtTick(tick, round(t_cur, 1), "FUT", fut_text, rep.novelty, arousal, top_val))
                active = imagined

            t_cur += 1.5
            # Natural energetic settling: stop thinking once novelty/arousal drops below threshold
            if reactive_only or (tick >= 2 and arousal < arousal_stop):
                break
        return history

    # ------------------------------------------------------------------
    # Associative Question/Stimulus Reply & Instant Disk Checkpointing
    # ------------------------------------------------------------------
    @torch.no_grad()
    def respond_associatively(
        self,
        stimulus: str,
        *,
        seed: int = 42,
        n_swaps: int = 1,
    ) -> Tuple[str, str, List[Tuple[str, str, float]]]:
        """Answer a stimulus/question by retrieving the highest IDF-weighted EXT/EPI memory
        (using direct concepts + structural substitutes) and synthesizing a grounded reply!
        Returns (reply_text, grounded_source_text, swaps).
        """
        self.compile()
        toks = tokenize(stimulus)
        content = [w for w in toks if w not in _FUNCTION_WORDS and not w.startswith("[")]
        if not content or self.num_contexts == 0:
            return stimulus, "", []

        # Weight rare topic words much higher than generic words using inverse-log frequency!
        cues: List[Tuple[str, float]] = []
        for w in content[:6]:
            wid = self.w2i.get(w)
            idf = (1.0 / math.log(2.0 + self.freq[wid])) if (wid is not None and wid > 0) else 1.5
            cues.append((w, 4.0 * idf))
            subs = self.find_substitutes(w, track=TRACK_EXT, top_k=2, max_frames=6)
            for sw, _ in subs:
                swid = self.w2i.get(sw)
                sidf = (1.0 / math.log(2.0 + self.freq[swid])) if (swid is not None and swid > 0) else 1.0
                cues.append((sw, 1.2 * sidf))

        # Search both EXT and EPI tracks, preferring informative statements (len >= 6) over tiny stubs
        scores = self._contexts_matching_any(cues, TRACK_EXT) + 1.35 * self._contexts_matching_any(cues, TRACK_EPI)
        len_bonus = (self.lengths >= 6).float() * (self.lengths <= self.W).float()
        scores = scores * len_bonus

        stim_norm = " ".join(toks)
        k_pull = min(16, int((scores > 0).sum().item()))
        if k_pull == 0:
            gen, sw = self.generate_by_substitution(stimulus, n_swaps=n_swaps, seed=seed)
            return gen, "", sw

        _, idxs = torch.topk(scores, k=k_pull)
        best_src = ""
        for idx in idxs.tolist():
            cand = self.decode_row(idx)
            if cand.strip().lower() == stim_norm:
                continue
            # Prefer declarative statements over echoing another question back
            if cand.startswith(("what ", "who ", "where ", "when ", "why ", "how ", "is ", "are ", "do ", "does ")):
                if not best_src:
                    best_src = cand
                continue
            best_src = cand
            break

        if not best_src:
            best_src = self.decode_row(int(idxs[0].item()))

        reply, swaps = self.generate_by_substitution(best_src, n_swaps=n_swaps, track=TRACK_EXT, seed=seed)
        return reply, best_src, swaps

    def save_state(self, path: str | Path, extra_meta: Optional[Dict] = None) -> float:
        """Persist all contexts, timestamps, tracks, and concept vocab to a compact .pt checkpoint."""
        self.compile()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "W": self.W,
            "clock": self.clock,
            "i2w": self.i2w,
            "first_seen": self.first_seen,
            "freq": self.freq,
            "tokens": self.tokens.cpu(),
            "t_start": self.t_start.cpu(),
            "t_end": self.t_end.cpu(),
            "track": self.track.cpu(),
            "raw_texts": self._raw_texts,
            "extra_meta": extra_meta or {},
        }
        torch.save(payload, p)
        return p.stat().st_size / (1024.0 * 1024.0)

    def load_state(self, path: str | Path) -> Dict:
        """Reload all saved contexts, timestamps, tracks, and concept vocab into GPU VRAM in <1s.
        Automatically right-pads narrower checkpoints (e.g. W=16 -> W=128) so zero memories are lost!"""
        p = Path(path)
        payload = torch.load(p, map_location="cpu", weights_only=False)
        saved_w = int(payload["W"])
        target_w = max(self.W, saved_w)
        self.W = target_w
        self.clock = float(payload["clock"])
        self.i2w = list(payload["i2w"])
        self.w2i = {w: i for i, w in enumerate(self.i2w)}
        self.first_seen = list(payload["first_seen"])
        self.freq = list(payload["freq"])
        toks_cpu = payload["tokens"].to(torch.int32)
        if toks_cpu.shape[1] < target_w:
            pad_cols = torch.zeros((toks_cpu.shape[0], target_w - toks_cpu.shape[1]), dtype=torch.int32)
            toks_cpu = torch.cat([toks_cpu, pad_cols], dim=1)
        t0_cpu = payload["t_start"].to(torch.float32)
        t1_cpu = payload["t_end"].to(torch.float32)
        tr_cpu = payload["track"].to(torch.int8)
        self._buf_tokens = []
        self._buf_t0 = []
        self._buf_t1 = []
        self._buf_track = []
        self._raw_texts = list(payload.get("raw_texts", []))
        self.tokens = toks_cpu.to(self.device)
        self.lengths = (self.tokens != 0).sum(dim=1).to(torch.int16)
        self.t_start = t0_cpu.to(self.device)
        self.t_end = t1_cpu.to(self.device)
        self.track = tr_cpu.to(self.device)
        freq_t = torch.tensor(self.freq, dtype=torch.float32, device=self.device)
        self.idf_vec = 1.0 / torch.log(2.0 + freq_t).pow(0.75)
        self.idf_vec[0] = 0.0
        unk_id = self.w2i.get("<UNK>", -1)
        if 0 <= unk_id < self.idf_vec.shape[0]:
            self.idf_vec[unk_id] = 0.0
        self._dirty = False
        return dict(payload.get("extra_meta", {}))
