# Direction 5 (`S=2048` + Lossless Absorbed Folding): Three-Door DSC 8B vs Standard Llama-3.1-8B-Instruct (4-bit)

**Hardware**: NVIDIA GeForce GTX 1080 Ti (11,264 MiB GDDR5X, `0.84` WDDM memory cap) + AMD Ryzen 9 9950X3D  
**Precision**: `W4A16` (4-bit `group_size=64` affine packed weights, FP16 compute, FP32 trainable adapters)  
**Source Artifacts**:
- [dir5_results.json (`S=2048`)](/mnt/e/antiPlay/special/results/dir5_s2048/dir5_results.json)
- [dir5_results.json (`S=128`)](/mnt/e/antiPlay/special/results/dir5/dir5_results.json)
- [three_door_dsc_engine.py](/mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/three_door_dsc_engine.py)
- [run_dir5_three_door_llama31_8b.py](/mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir5_three_door_llama31_8b.py)

---

## 1. Key Engineering Upgrades Over `S=128`

1. **Lossless Absorbed RMSNorm Folding (`QuantLinearW4Affine.set_absorbed_col_scale`)**:  
   Replaced offline FP32 weight multiplication + 4-bit double re-quantization with direct lossless MLX `W4A16` repack plus an FP32 per-channel input scale buffer (`x * gamma` inside `QuantLinearW4Affine.forward`). Result: zero RMSNorm layers, zero double-quantization drift, and **near-exact PPL parity** with Standard 4-bit Llama-3.1-8B-Instruct (`Wiki PPL = 4.6062` vs `4.6085`; `Clean PPL = 18.3176` vs `18.3117`).
2. **Expanded $C_2$ Memory (`S = 128 -> 2048`) + Anti-Duplicate Krein Novelty (`c2_dedup=True`)**:  
   Suppressed redundant filler clones against `c2_ku` cosine similarity (`thresh=0.80, penalty=25.0`), lifting Unseen-Code NIAH across 4K–128K from `73.3% (11/15)` to **`100.0% (15/15)`**.
3. **GQA-Native `_door3_readout` + Per-Layer Activation Checkpointing (`Stage 4`)**:  
   Avoided 4× `repeat_kv` tensor expansion in $C_2$ readout and checkpointed each transformer tail layer with `use_reentrant=False`, cutting Stage 4 backward Peak VRAM from an OOM at `9233.4 MB` down to **`5968.8 MB`** (lower even than `S=128`'s `6758.1 MB`!).

---

## 2. Three-Way Comparison: Standard 4-bit vs `S=128` vs `S=2048` Lossless

| Metric | Standard Llama-3.1-8B (4-bit) | Three-Door DSC `S=128` | Three-Door DSC `S=2048` (Lossless) |
| :--- | :---: | :---: | :---: |
| **Trainable Parameters** | N/A | `12.52 MB` (`3.28M`) | **`10.52 MB`** (`2.76M`, `< 15 MB`) |
| **SVD `M_write` Avg Rank / Energy** | N/A | `82.7/128` (`85.3%`) | `82.7/128` (`85.3%`) |
| **Wiki Probe PPL** | `4.6085` | N/A (not logged in `dir5`) | **`4.6062`** (`-0.05%` vs Std) |
| **Clean Corpus PPL (Pre -> Post)** | `18.3117` | `20.2203 -> 20.2203` (`+10.4%`) | **`18.3176 -> 18.3176`** (`+0.03%`) |
| **LongTail Prose PPL (>256 tok)** | N/A | N/A | `2166.95 -> 1170.90` (`-46%`) |
| **200x Spike PPL / Door 1 Triggers** | `2735.226` / `0` | `2404.886` / `4` | **`1544.959`** / `4` (`-43.5%` vs Std) |
| **Step 0 Phantom Lock 4K NIAH** | `100.0%` | `0.0%` (locked) | **`0.0%`** (exact Phantom Lock) |
| **Stage 4 Peak Training VRAM** | N/A | `6758.1 MB` (`1927.2s`) | **`5968.8 MB`** (`2307.8s`) |
| **Unseen-Code NIAH 4K–128K** | `4K: 100%`, `>=16K: OOM` | `11/15 (73.3%)` | **`15/15 (100.0%)`** |
| **128K Peak VRAM on 1080 Ti** | `70,482.9 MB` (**OOM**) | **`5137.0 MB`** | **`5959.7 MB`** (`5.82 GiB`, flat $O(1)$) |
| **8K Prefill / Decode TPS** | `88.6 / 0.56 tok/s` | `277.6 / 0.92 tok/s` | **`246.7 / 0.91 tok/s`** (`2.78x` Prefill) |
| **128K Prefill / Decode TPS** | **OOM** (`0 / 0`) | `279.0 / 1.01 tok/s` | **`244.4 / 0.94 tok/s`** |

---

## 3. Unseen-Code NIAH 4K–128K Detailed Grid (`S=2048`)

| Context Length | Depth 10% | Depth 50% | Depth 90% | Accuracy | Avg Elapsed |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **4,096** | `904182` -> `904182` (`True`) | `917365` -> `917365` (`True`) | `928471` -> `928471` (`True`) | **100%** (3/3) | `19.7s` |
| **16,384** | `935619` -> `935619` (`True`) | `941287` -> `941287` (`True`) | `956034` -> `956034` (`True`) | **100%** (3/3) | `70.8s` |
| **32,768** | `962841` -> `962841` (`True`) | `974509` -> `974509` (`True`) | `981376` -> `981376` (`True`) | **100%** (3/3) | `137.5s` |
| **65,536** | `990215` -> `990215` (`True`) | `993482` -> `993482` (`True`) | `998104` -> `998104` (`True`) | **100%** (3/3) | `271.7s` |
| **131,072** | `912547` -> `912547` (`True`) | `946820` -> `946820` (`True`) | `987312` -> `987312` (`True`) | **100%** (3/3) | `538.5s` |
| **Overall** | **5/5 (100%)** | **5/5 (100%)** | **5/5 (100%)** | **15/15 (100%)** | — |

---

## 4. GTX 1080 Ti Context Scaling KPI Sweep (`512` to `131,072`)

| Context Length | Standard VRAM (MB) | Standard Pre / Dec (tok/s) | DSC `S=128` VRAM (MB) | DSC `S=128` Pre / Dec | DSC `S=2048` VRAM (MB) | DSC `S=2048` Pre / Dec |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | `4874.4` | `270.6 / 1.05` | `4938.2` | `278.8 / 1.00` | `5006.4` | `276.1 / 0.94` |
| **2,048** | `5246.2` | `209.6 / 0.89` | `5133.0` | `281.1 / 1.00` | `5718.2` | `255.1 / 0.93` |
| **4,096** | `5758.2` | `141.8 / 0.75` | `5133.0` | `276.4 / 0.94` | `5940.8` | `249.1 / 0.93` |
| **8,192** | `6959.4` | `88.6 / 0.56` | `5133.6` | `277.6 / 0.92` | `5950.2` | `246.7 / 0.91` |
| **16,384** | **OOM** (`13,138.9`) | `0.0 / 0.00` | `5133.6` | `276.4 / 0.96` | `5958.8` | `246.5 / 0.98` |
| **32,768** | **OOM** (`21,330.9`) | `0.0 / 0.00` | `5136.2` | `279.0 / 0.92` | `5958.9` | `244.7 / 0.94` |
| **65,536** | **OOM** (`37,714.9`) | `0.0 / 0.00` | `5136.5` | `279.1 / 0.94` | `5959.2` | `245.0 / 0.95` |
| **131,072** | **OOM** (`70,482.9`) | `0.0 / 0.00` | `5137.0` | `279.0 / 1.01` | `5959.7` | `244.4 / 0.94` |

Notice how `S=2048` stabilizes VRAM completely from `16,384` to `131,072` (`5958.8 MB -> 5959.7 MB`, just **`+0.9 MB`** across `8×` context growth!) and maintains `244.4 tok/s` prefill at 128K (`2.76×` faster than Standard at 8K), while holding exact PPL parity and `100%` NIAH recall.
