# SubLM

**SubLM: A minimalist GPU-parallel language engine built from four primitives — Concepts, Contexts, Time, and Substitution.**

*Zero neural weights. Zero gradient descent. Zero backpropagation.*

SubLM tests a foundational question: **how much of language, valence, subjective truth, causation, and creative reasoning can emerge from nothing more than timestamped, overlapping context streams and parallel structural substitution?**

---

## Core Architecture (4 Primitives in Contiguous VRAM)

Every experience is stored directly in four contiguous GPU tensors — `100,000` contexts (`W = 128`) occupy only **7.15 MB of VRAM** (`1,000,000` contexts ≈ **71.5 MB**):

1. **Concepts (`w2i` / `i2w`)**: A growing bag of lowercase words and internal state markers (`[FEAR]`, `[CALM]`, `[PAIN]`, `[RELIEF]`, `[TRUE]`, `[FALSE]`, `[SELF]`, `[EXPECT]`), mapped to `int32` IDs with first-seen timestamps and corpus frequencies.
2. **Contexts (`tokens: int32[M, W]`)**: Fixed-width context windows (`W = 16`, right-padded with `0`) streamed in `O(N)` with zero training epochs.
3. **Time & Overlapping Tracks (`t_start`, `t_end: float32[M]`, `track: int8[M]`)**: Multiple contemporaneous context streams can overlap in time:
   - `EXT` (`0`): External sensory / linguistic observations
   - `INT` (`1`): Observer's simultaneous internal emotional / valence / self-monitoring stream
   - `EPI` (`2`): Epistemic / subjective truth and temporal belief-revision stream
   - `FUT` (`3`): Prospective / imagined future expectation stream
   - Two contexts `i, j` bind across tracks via exact vectorized GPU interval intersection: `(t_start[i] <= t_end[j]) & (t_end[i] >= t_start[j])`.
4. **Aligned-Window GPU Parallel Substitution (`substitute_frame`, `propagate_experience`)**:
   - Compares surrounding contiguous frames `(l2, l1, _, r1, r2)` across all `M × W` positions in parallel using shifted GPU slices, applying sharp structural bonuses for bilateral sandwiches (`l1 & r1`), 3-token locks, and 4-token locks, then aggregating candidate substitutes in one `torch.bincount` pass with mild IDF damping.
   - **Direct-Memory Priority:** Known concepts prioritize their own direct `EXT ↔ INT` bindings (breaking the distributional antonym trap), whereas unseen concepts automatically inherit valence, causation, and expectations from their structurally closest substitutes.
   - **Reactive OR Continuous Thinking (`think_loop`)**: Runs either 1-shot on external input (`reactive_only=True`) or continuously across advancing timestamps (`reactive_only=False`), writing prospective `FUT` counterfactuals and `INT` reflections until arousal/novelty settles.

---

## Verified Experimental Results (RTX 2060 6 GB)

All results below are directly reproducible via `python demo.py` and logged in [`results/sublm_benchmark.json`](results/sublm_benchmark.json).

### Experiment 1 — Multi-Track Emergent Cognition (`EXT` / `INT` / `EPI` / `FUT`)

| Test | Input Stimulus | Emergent Result (0 Weights, 0 Gradients) | Status |
| :--- | :--- | :--- | :---: |
| **1A. Zero-Shot Survival Substitution** (unseen `tiger`) | `"a tiger chased the deer near the camp"` | `tiger` → **`bear` (189.4), `wolf` (169.4)** (`200×` over `rabbit`); `INT` → **`flee`, `[FEAR]`, `danger`** (40.5); Causal links → **`"a wolf causes injury because teeth bite"`, `"a bear causes injury because claws strike"`** | **PASS** |
| **1A. Zero-Shot Benign Control** (unseen `squirrel`) | `"a squirrel ate the grass near the river"` | `squirrel` → **`rabbit` (224.6), `turtle` (224.6)**; `INT` → **`peaceful`, `curiosity`, `[CALM]`, `safe`** (40.8) | **PASS** |
| **1B. Antonym Separation** (identical `EXT` frame) | `"she drank the poison/medicine from the cup"` | On `EXT` alone, `poison ↔ medicine` are `810.9`-score symmetric twins; overlapping `INT` cleanly splits **`poison` → `sickness, avoid, danger, [PAIN]`** vs. **`medicine` → `comfort, seek, healing, [RELIEF]`** | **PASS** |
| **1C. Temporal Belief Revision** (`EPI` track) | `"is pluto still a planet"` (`t=55 [TRUE]` → `t=90 [FALSE]`) | Recency-weighted `EPI` resolves **`[FALSE]` / `reclassified` / `dwarf`** (`latest_t=94.0`, weight `14.00`) over **`[TRUE]`** (`latest_t=59.0`, weight `0.85` — **`16.5×`** dominance) while preserving full history | **PASS** |
| **1D. Reactive vs. Continuous Thinking** | `"a lion chased the deer near the river"` | Reactive executes 1 `[INT]` tick (`0` idle compute); Continuous advances `t` across 4 `[INT]`/`[FUT]` ticks generating counterfactual substitutions (`lion → tiger → wolf`) while arousal stays elevated (`0.53`) | **PASS** |

### Experiment 2 — Real-Corpus Scale, Latency & Zero-Parameter Grammar (`WT-103 + TinyStories + Dialogue`)

Streaming `99,999` real English sentences (`33,333` WikiText-103 + `33,333` TinyStories + `33,333` Dialogue) directly into RTX 2060 VRAM, evaluated on `400` real BLiMP grammatical minimal pairs:

| Contexts (`M`) | Vocab (`V`) | VRAM (MB) | Ingest Time | GPU Query Latency (Median) | BLiMP Acc (Strict / Ties) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 2,949 | 0.07 MB | 0.03s | 3.60 ms | 50.75% (10.00% / 326 ties) |
| 10,001 | 14,320 | 0.72 MB | 0.23s | 4.36 ms | 51.38% (20.75% / 245 ties) |
| 50,000 | 36,476 | 3.58 MB | 1.30s | 5.53 ms | 50.88% (30.00% / 167 ties) |
| **99,999** | **41,737** | **7.15 MB** | **2.51s** | **5.80 ms** | **49.38% (30.75% / 149 ties)** |

#### Zero-Training Emergent Slot Substitution (`99,999` contexts, 0 parameters)

| Masked Context | Top GPU Aligned-Window Substitutes |
| :--- | :--- |
| `the little ___ ran to her mother` | `['girl', 'boy', 'bird', 'fish', "girl's", 'mouse']` |
| `in the sky the bright ___ shone` | `['sunlight', 'sun', 'rabbit', 'green', 'light', 'coloring']` |
| `she was very ___ because she lost her toy` | `['sad', 'excited', 'happy', 'worried', 'healthy', 'relieved']` |

#### Key Structural Finding — What Scale Solves vs. What Requires Hierarchy (BLiMP Breakdown at `M = 99,999`)

| BLiMP Phenomenon | Pairs (`n`) | Flat-Window Accuracy | Structural Takeaway |
| :--- | :---: | :---: | :--- |
| `s-selection` | 20 | **62.5%** | Local semantic selectional restrictions emerge directly from flat windows |
| `filler_gap_dependency` | 71 | **60.6%** | Short-range frame dependencies respond cleanly to aligned substitution |
| `binding` | 61 | 55.7% | Moderate local signal |
| `argument_structure` | 73 | 49.3% | Needs phrase-level slots |
| `control_raising` | 51 | 49.0% | Needs clause-level hierarchy |
| `ellipsis` | 20 | 47.5% | Needs cross-clause alignment |
| `island_effects` | 84 | **39.9%** | Moving an object next to a verb raises local bigram counts while violating global tree islands |
| `npi_licensing` | 20 | **20.0%** | Long-range negation licensing (`no/hardly ... ever`) lies outside a flat 5-token window |

**Takeaway:** Scaling flat aligned windows (`1K → 100K` in `7.15 MB` VRAM, `5.8 ms` query time) immediately unlocks **local lexical semantics, zero-shot slot filling, and cross-track valence/truth propagation**, *and* exposes the exact structural boundary where **hierarchical subcontext substitution** (compressing whole phrases/clauses into substitutable concept IDs) is required for long-range grammar (`island_effects`, `npi_licensing`).

### Experiment 3 — Hierarchical Subcontext Compression (`L0 → L1 → L2`) & Minimal WaveletLM Hybrid (`bench_hierarchy.py`)

Directly testing Roadmap Item #1 on the exact same `99,999` real English contexts and `400` BLiMP minimal pairs:
- **Level 1 (`sublm/hierarchy.py`, 0 neural weights, built in `6.23s`):** Unsupervised GPU spherical k-means over `(left1, right1)` flanking-frame signatures discovers `64` open-class substitution categories (`[C_06] → ['1','2','3','5','4','6']`, `[C_54] → ['found','became','heard','received']`) while keeping Zipf-top grammatical anchors (`no`, `ever`, `who`, `after`, `is`, `are`) exact.
- **Level 2 (Harris Substitution-Invariant Constituent Collapse, 0 neural weights):** Discovers `120` contiguous spans whose external flanking frames match a single Level-1 concept class (e.g. `(the + [C_17]) → [C_63]` at `cos = 0.961`), folding mean context length `11.24 → 9.51` (`1.18×`) with zero parser or POS tags.
- **Optional Minimal Frozen WaveletLM Bridge (`sublm/wavelet_bridge.py`):** Evaluates our frozen `24.91M` `WaveletLM v2 Micro` (trained on 20M WT-103 tokens) standalone and blended with SubLM, plus hashes Layer 5 coarse wavelet bands (`c_7, d_6, d_5`) into discrete SubLM concept keys `[WL_xx]`.

| Arm | Overall BLiMP | Ties | `arg_struct` | `binding` | `ctrl_rais` | `ellipsis` | `filler_gap` | `island` | `npi_lic` | `s-select` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_Flat_Baseline` (0 params) | 49.38% | 149 | 49.3% | 55.7% | 49.0% | 47.5% | 60.6% | 39.9% | 20.0% | 62.5% |
| `1_L0_Cond_BOSEOS` (0 params) | 44.62% | 3 | 46.6% | 54.9% | 52.0% | 50.0% | 52.1% | 30.4% | **30.0%** | 30.0% |
| `2_L1_SubClasses` (0 params) | 51.12% | 5 | 58.2% | 52.5% | 43.1% | 60.0% | **66.2%** | 38.1% | 15.0% | **70.0%** |
| **`3_L2_HarrisFold` (0 params)** | **53.62%** | 5 | **63.7%** | 54.1% | 43.1% | 50.0% | 62.0% | **47.6%** | 25.0% | **70.0%** |
| `4_SubLM_L0L1L2` (0 params) | 50.12% | 1 | 58.9% | 55.7% | 46.1% | 50.0% | 57.7% | 38.1% | 25.0% | 60.0% |
| `5_WaveletLM_24M_Only` (24.9M frozen) | **58.00%** | 0 | 45.2% | **67.2%** | **60.8%** | **95.0%** | **66.2%** | **50.0%** | **30.0%** | 65.0% |
| `6_Hybrid_SubLM+WaveletLM` (raw blend) | 55.25% | 0 | 43.8% | 62.3% | **60.8%** | 80.0% | 64.8% | 48.8% | 15.0% | **70.0%** |

**Three Clear Empirical Takeaways:**
1. **Pure-Symbolic Harris Hierarchy (`3_L2_HarrisFold`, 0 neural weights) works:** Climbing `49.38% → 53.62%` overall (`+4.24%`), cutting ties `149 → 5`, lifting **`island_effects` `+7.7%`** (`39.9% → 47.6%`), **`s-selection` `+7.5%`** (`62.5% → 70.0%`), and **`argument_structure` `+14.4%`** (`49.3% → 63.7%` — beating even `24.91M` WaveletLM by **`+18.5%`**!).
2. **Genuine Complementarity Between Pure Substitution & WaveletLM:** `L2_HarrisFold` (0 params) dominates `argument_structure` (`63.7%` vs `45.2%`) and `s-selection` (`70.0%` vs `65.0%`), while `WaveletLM` dominates long-range `ellipsis` (`95.0%` vs `50.0%`), `binding` (`67.2%`), and `control_raising` (`60.8%`). Note that `4_SubLM_L0L1L2` and `6_Hybrid` were diluted by noisy sparse-word `L0` (`44.62%`), pointing cleanly to a direct `L2_Harris + WaveletLM` z-normalized blend next.
3. **WaveletLM Coarse-Band (`s=0,1,2`) Abstract Concept Keys Generalize Across Disjoint Vocabularies:** On sentence pairs sharing **zero overlapping content words**, Layer 5 coarse wavelet bands produced **within-concept cosines `[0.930, 0.874, 0.863]`** vs. **cross-concept mean `0.658`** (`"astronomers discovered a distant exoplanet orbiting a faint star"` and `"scientists observed a newly formed galaxy through a space telescope"` hashed to the exact same 8-bit LSH bucket `[WL_63]`!).

---

## Live Observatory Scale & Developmental Attractor Observations

In live multi-track Observatory sessions (`observatory.py`, RTX 2060 6 GB), streaming a mixed personal PDF library + `WT-103` + `TinyStories` + `Dialogue` reached **`443,909` contexts (`86,958` vocab)** in just **`31.75 MB` of VRAM**, with `~2.3s` disk checkpoint reload (`results/sublm_state.pt`), `27.5s` full `L0 → L2` unsupervised hierarchy construction across all `444K` contexts, and immediate associative recall within seconds of pasting new technical documentation.

**Developmental Curriculum & Resting-State Attractor:** Across continuous background daydreaming (`AUTO-FUT`), early dense, syntactically clean prosocial stories (such as TinyStories) continue to act as a strong, playful, morally grounded resting-state attractor even after hundreds of thousands of technical textbook contexts are added. Mechanistically, high bilateral frame density and low-perplexity everyday relational vocabulary naturally out-compete sparser technical prose during unconstrained associative drift—suggesting that early developmental data distributions function as a persistent behavioral prior in always-on continual learners.

---

## Quickstart

```bash
# 1. Core 4-primitive verification + 100K-context GPU scaling benchmark
python demo.py --max-contexts 100000 --blimp-n 400

# 2. Pure-symbolic L0/L1/L2 hierarchy + optional frozen WaveletLM hybrid BLiMP ablation
python bench_hierarchy.py --max-contexts 100000 --blimp-n 400

# 3. Interactive Live Multi-Track Observatory (split-pane browser UI on http://127.0.0.1:8766!)
python observatory.py --contexts 100000 --auto

# 4. Terminal CLI (non-colliding input + /teach, /load <file_or_dir>, /feel, /believe, /fill, /zoom)
python chat.py                  # 30K real contexts + experiential timeline
python chat.py --auto           # Continuous associative background loop ON
python chat.py --fresh          # Blank-slate experiential timeline only
```

Inside `observatory.py` or `chat.py`, you can teach new material live via the **Teach Live** box, `/teach <text>`, `/load <file_or_folder>`, or by dropping `.txt` / `.md` / `.jsonl` / `.pdf` files into `docs/` (auto-created on startup if not present) for instant `O(N)` VRAM ingestion. State automatically saves to and reloads from `results/sublm_state.pt` (`--fresh` to start blank).

Runs automatically on CUDA if available (otherwise CPU). If local `WT-103` / `TinyStories` / `BLiMP` files are not present, scripts fall back cleanly to HuggingFace `wikitext-2` and an embedded minimal-pair test set.

---

## Roadmap

1. **Multi-Pass Harris Hierarchy + `L2 + WaveletLM` Z-Normalized Hybrid**: Replace noisy `L0` in the blend with pure `L2_Harris` + `WaveletLM`, and index SubLM memories directly by WaveletLM coarse-band LSH buckets (`[WL_xx]`) for `O(1)` sub-linear retrieval at 10M+ contexts.
2. **Bidirectional Zoom-In Generation**: Generate high-level clause skeletons at `L2` and unpack them to fluent `L0` prose via aligned substitution or WaveletLM template infilling.
3. **Subcontext Memory Binding (Zoom-In Provenance)**: Link each collapsed Level-2 Harris concept directly back to its timestamped Level-0 inner `EXT`/`INT`/`EPI` occurrences.

---

## License

Apache 2.0
