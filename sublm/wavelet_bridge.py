# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""sublm/wavelet_bridge.py — Minimal Optional Bridge Connecting Frozen WaveletLM to SubLM.

Provides two ultra-minimal capabilities without mutating WaveletLM weights (zero representational drift):
  1. Coarse-Band LSH Concept Keys (`coarse_lsh_keys`): extracts WaveletLM's coarse phrase/clause
     scales (s=0,1,2) and hashes them via fixed SimHash hyperplanes into discrete SubLM concept IDs
     `[WL_xxxx]` for O(1) structural bucketing & abstract subcontext indexing.
  2. Batched Causal Scoring (`score_logp_batch`): fast fp16 CUDA log-likelihood over WaveletLM for
     minimal hybrid template infilling and long-range grammatical scoring alongside SubLM (L0+L1+L2).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import tiktoken
import torch
import torch.nn.functional as F

DEFAULT_WAVELET_REPO = Path(r"C:\Users\Tippy\OneDrive\Desktop\AI\WaveletLM")
DEFAULT_WAVELET_RUN = DEFAULT_WAVELET_REPO / "logs" / "v2_micro_wikitext-103_2026-12-29_21-28-08"


class MinimalWaveletBridge:
    """Frozen WaveletLM v2 bridge for coarse-band LSH concept keys & hybrid template scoring."""

    def __init__(
        self,
        run_dir: str | Path = DEFAULT_WAVELET_RUN,
        wavelet_repo: str | Path = DEFAULT_WAVELET_REPO,
        device: Optional[str] = None,
        lsh_bits: int = 8,
        coarse_layer: int = 5,
    ):
        self.run_dir = Path(run_dir)
        self.wavelet_repo = Path(wavelet_repo)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.lsh_bits = int(lsh_bits)
        self.coarse_layer = int(coarse_layer)

        if str(self.wavelet_repo) not in sys.path:
            sys.path.insert(0, str(self.wavelet_repo))

        from waveletlm import WaveletLMv2, WaveletLMv2Config

        cfg_raw = json.loads((self.run_dir / "config_v2.json").read_text(encoding="utf-8"))
        dn_layers = cfg_raw.get("deltanet_layers")
        if isinstance(dn_layers, str):
            dn_layers = tuple(int(x.strip()) for x in dn_layers.split(",") if x.strip())
        elif isinstance(dn_layers, list):
            dn_layers = tuple(int(x) for x in dn_layers)

        cfg = WaveletLMv2Config(
            vocab_size=int(cfg_raw["vocab_size"]),
            C=int(cfg_raw["C"]),
            layers=int(cfg_raw["layers"]),
            levels=int(cfg_raw["levels"]),
            low_rank=int(cfg_raw["low_rank"]),
            wavelet_crawl=bool(cfg_raw["wavelet_crawl"]),
            wavelet_crawl_k=int(cfg_raw["wavelet_crawl_k"]),
            lifting_hidden_mult=int(cfg_raw["lifting_hidden_mult"]),
            lifting_dropout=0.0,
            per_scale_mixer_widths=tuple(cfg_raw["per_scale_mixer_widths"]),
            cross_scale_gating=bool(cfg_raw["cross_scale_gating"]),
            decompose_bypass=bool(cfg_raw["decompose_bypass"]),
            per_layer_embedding=bool(cfg_raw["per_layer_embedding"]),
            learned_residual=bool(cfg_raw["learned_residual"]),
            wavelet_decomp_norm=bool(cfg_raw["wavelet_decomp_norm"]),
            wavelet_recon_norm=bool(cfg_raw["wavelet_recon_norm"]),
            tie_embedding_to_lm_head=bool(cfg_raw["tie_embedding_to_lm_head"]),
            fp32_reconstruct=bool(cfg_raw["fp32_reconstruct"]),
            deltanet_enabled=bool(cfg_raw["deltanet_enabled"]),
            deltanet_dim=int(cfg_raw["deltanet_dim"]),
            deltanet_heads=int(cfg_raw["deltanet_heads"]),
            deltanet_layers=dn_layers,
            dropout_embedding=0.0,
            dropout_mixer=0.0,
            dropout_projection=0.0,
            dropout_lm_head=0.0,
            gradient_checkpointing=False,
        )
        self.model = WaveletLMv2(cfg).to(self.device).eval()
        ckpt = torch.load(self.run_dir / "best_model.pt", map_location=self.device, weights_only=True)
        sd = ckpt.get("model_state", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
        self.model.load_state_dict(sd, strict=True)
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.enc = tiktoken.get_encoding("gpt2")
        self.C = int(cfg.C)
        # Deterministic SimHash hyperplanes (never drifts -> SubLM keys remain valid across sessions!)
        gen = torch.Generator(device="cpu").manual_seed(1337)
        self.lsh_planes = torch.randn((self.C, self.lsh_bits), generator=gen, dtype=torch.float32).to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def score_logp_batch(self, texts: Sequence[str], batch_size: int = 32) -> List[float]:
        """Fast batched mean causal log-probability (-NLL) per token on GPU."""
        out: List[float] = []
        eot = self.enc.eot_token
        use_amp = self.device.type == "cuda"
        for s in range(0, len(texts), batch_size):
            batch_txt = texts[s : s + batch_size]
            seqs = []
            for t in batch_txt:
                ids = [eot] + self.enc.encode(t)
                if len(ids) < 2:
                    ids.append(eot)
                seqs.append(ids[:64])
            max_l = max(len(x) for x in seqs)
            inp = torch.full((len(seqs), max_l), eot, dtype=torch.long, device=self.device)
            lens = []
            for i, ids in enumerate(seqs):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                lens.append(len(ids))
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                res = self.model(inp)
                logits = res[0] if isinstance(res, tuple) else res
            logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            tgt = inp[:, 1:].unsqueeze(-1)
            tok_lp = logp.gather(-1, tgt).squeeze(-1)  # [B, max_l-1]
            for i, L in enumerate(lens):
                n_pred = max(L - 1, 1)
                out.append(float(tok_lp[i, :n_pred].mean().item()))
        return out

    @torch.no_grad()
    def encode_coarse_and_lsh(self, texts: Sequence[str], batch_size: int = 32) -> Tuple[torch.Tensor, List[str]]:
        """Extract Layer `coarse_layer` coarse-band (s=0,1,2) mean vectors [N, C] & discrete SimHash keys `[WL_xx]`."""
        vecs: List[torch.Tensor] = []
        eot = self.enc.eot_token
        use_amp = self.device.type == "cuda"
        S = self.model.cfg.levels + 1

        for s in range(0, len(texts), batch_size):
            batch_txt = texts[s : s + batch_size]
            seqs = [([eot] + self.enc.encode(t))[:64] for t in batch_txt]
            max_l = max(len(x) for x in seqs)
            inp = torch.full((len(seqs), max_l), eot, dtype=torch.long, device=self.device)
            lens = [len(x) for x in seqs]
            for i, ids in enumerate(seqs):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                tok_emb = self.model.token_embedding(inp)
                x = tok_emb
                prev_state = None
                coarse_out = None
                for l, blk in enumerate(self.model.layers):
                    if l == self.coarse_layer:
                        h_in = blk.ln1(x)
                        approx, details = blk.lifting(h_in)
                        coeffs = torch.stack([approx] + details[::-1], dim=2)  # [B, T, S, C]
                        if blk.wavelet_decomp_norm:
                            coeffs = torch.stack([blk.decomp_norms[si](coeffs[:, :, si, :]) for si in range(S)], dim=2)
                        coarse_out = coeffs[:, :, :3, :].mean(dim=2).float()  # [B, T, C] (c7, d6, d5)
                        break
                    x, prev_state = blk(x, prev_state=prev_state, tok_emb=tok_emb)
                assert coarse_out is not None
                for i, L in enumerate(lens):
                    vecs.append(coarse_out[i, :L, :].mean(dim=0))

        H = torch.stack(vecs, dim=0)  # [N, C]
        H_c = H - H.mean(dim=0, keepdim=True)
        bits = (H_c @ self.lsh_planes) > 0  # [N, B]
        keys: List[str] = []
        for row in bits.tolist():
            val = 0
            for b in row:
                val = (val << 1) | (1 if b else 0)
            keys.append(f"[WL_{val:02X}]")
        return H, keys
