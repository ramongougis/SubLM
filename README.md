# SubLM

**SubLM: A minimalist GPU-parallel language engine built from four primitives — Concepts, Contexts, Time, and Substitution.**

*Zero neural weights. Zero gradient descent. Zero backpropagation.*

SubLM tests a foundational question: **how much of language, valence, subjective truth, causation, and creative reasoning can emerge from nothing more than timestamped, overlapping context streams and parallel structural substitution?**

---

## Core Architecture (4 Primitives in Contiguous VRAM)

Every experience is stored directly in four contiguous GPU tensors — `100,000` contexts (`W = 16`) occupy only **7.15 MB of VRAM** (`1,000,000` contexts ≈ **71.5 MB**):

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

---

## Quickstart

```bash
python demo.py --max-contexts 100000 --blimp-n 400
```

Runs automatically on CUDA if available (otherwise CPU). If local `WT-103` / `TinyStories` / `BLiMP` files are not present, `demo.py` falls back cleanly to HuggingFace `wikitext-2` and an embedded minimal-pair test set.

---

## Roadmap

1. **Hierarchical Subcontext Compression**: Collapse recurring multi-word subcontexts (phrases/clauses) into single higher-order concept IDs so aligned substitution operates across phrase trees (`island_effects` & `npi_licensing`).
2. **Class-Projected Substitution Scoring**: Substitute rare words (e.g., proper nouns) to their distributional class before scoring structural templates, eliminating sparse-name ties.
3. **Interactive Continuous Observatory**: Optional always-on CLI / live stream mode writing `EXT` / `INT` / `EPI` / `FUT` contexts continuously over time.

---

## License

Apache 2.0
